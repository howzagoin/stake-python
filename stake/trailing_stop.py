"""Client-side emulated trailing stop manager for Stake Wall St equities.

Stake does not provide native trailing stop orders on its API. This module
tracks each symbol's high-water mark and desired stop price locally, and
only ratchets an existing Stake ``StopSellRequest`` UP (never down) when
the new stop exceeds the current stop by at least ``min_step_pct``.

Defaults to ``dry_run=True`` so callers must explicitly opt in before
sending live cancel/replace orders to Stake.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Union

from pydantic import BaseModel, Field

from stake.order import CancelOrderRequest, Order, OrderTypeEnum
from stake.trade import StopSellRequest

logger = logging.getLogger(__name__)

__all__ = [
    "TrailingStopConfig",
    "TrailingStopResult",
    "TrailingStopState",
    "TrailingStopManager",
]


class TrailingStopConfig(BaseModel):
    symbol: str
    quantity: float = Field(gt=0)
    trail_pct: float = Field(gt=0, lt=100)
    min_step_pct: float = Field(default=0.5, ge=0, lt=50)
    initial_stop: Optional[float] = Field(default=None, gt=0)
    comments: Optional[str] = None


class TrailingStopState(BaseModel):
    symbol: str
    high_water_mark: float
    current_stop: float
    active_order_id: Optional[str] = None
    updated_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class TrailingStopResult(BaseModel):
    symbol: str
    action: str  # "none" | "place" | "raise" | "would_place" | "would_raise" | "error"
    current_price: float
    high_water_mark: float
    previous_stop: Optional[float] = None
    new_stop: float
    order_id: Optional[str] = None
    dry_run: bool = True
    unprotected: bool = False
    error: Optional[str] = None


def _load_states(path: Optional[Path]) -> Dict[str, TrailingStopState]:
    if not path or not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, TrailingStopState] = {}
    if isinstance(raw, dict):
        for sym, rec in raw.items():
            if isinstance(rec, dict):
                out[sym.upper()] = TrailingStopState(**rec)
    return out


def _save_states(path: Optional[Path], states: Dict[str, TrailingStopState]) -> None:
    if not path:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {sym: st.model_dump() for sym, st in sorted(states.items())}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _compute_stop_price(high_water_mark: float, trail_pct: float) -> float:
    return round(high_water_mark * (1.0 - trail_pct / 100.0), 2)


class TrailingStopManager:
    """Manage client-side trailing stop-loss orders on top of Stake Stop orders."""

    def __init__(self, client, state_path: Optional[Union[str, Path]] = None):
        self._client = client
        self._state_path = Path(state_path) if state_path else None
        self._states: Dict[str, TrailingStopState] = _load_states(self._state_path)

    @property
    def states(self) -> Dict[str, TrailingStopState]:
        return dict(self._states)

    def _find_existing_sell_stop(
        self, orders: List[Order], symbol: str
    ) -> Optional[Order]:
        sym_u = symbol.upper()
        matches = [
            o
            for o in orders
            if str(getattr(o, "symbol", "") or "").upper() == sym_u
            and str(getattr(o, "side", "")).upper().endswith("SELL")
            and getattr(o, "order_type", None) == OrderTypeEnum.STOP
        ]
        if not matches:
            return None
        matches.sort(key=lambda o: float(getattr(o, "stop_price", 0.0)), reverse=True)
        return matches[0]

    async def evaluate(
        self,
        config: TrailingStopConfig,
        current_price: float,
        dry_run: bool = True,
        existing_orders: Optional[List[Order]] = None,
    ) -> TrailingStopResult:
        """Evaluate one symbol's price against its high-water mark and update stop if raised.

        Always defaults to ``dry_run=True`` so callers must opt in explicitly for live orders.
        """
        sym = config.symbol.upper()
        px = float(current_price)
        if px <= 0:
            raise ValueError("current_price must be positive")

        if existing_orders is None:
            existing_orders = await self._client.orders.list()
        live_stop = self._find_existing_sell_stop(existing_orders, sym)

        state = self._states.get(sym)
        prev_hwm = state.high_water_mark if state else 0.0
        new_hwm = max(prev_hwm, px)

        # Anchor current_stop from live broker stop if present, else saved state, else initial_stop
        if live_stop is not None:
            current_stop = float(live_stop.stop_price)
            active_order_id = str(live_stop.order_id)
        elif state is not None:
            current_stop = float(state.current_stop)
            active_order_id = state.active_order_id
        else:
            current_stop = float(config.initial_stop) if config.initial_stop else None
            active_order_id = None

        desired_stop = _compute_stop_price(new_hwm, config.trail_pct)
        if current_stop is not None:
            desired_stop = max(desired_stop, current_stop)
            # Never trigger a stop at or above current market price
            if desired_stop >= px:
                desired_stop = current_stop

        # Case 1: No stop exists yet -> place initial stop
        if live_stop is None and state is None:
            target = _compute_stop_price(new_hwm, config.trail_pct)
            if config.initial_stop:
                target = max(target, round(float(config.initial_stop), 2))
            if target >= px:
                return TrailingStopResult(
                    symbol=sym,
                    action="error",
                    current_price=px,
                    high_water_mark=new_hwm,
                    previous_stop=None,
                    new_stop=target,
                    dry_run=dry_run,
                    error="computed stop price is >= current_price",
                )
            if dry_run:
                return TrailingStopResult(
                    symbol=sym,
                    action="would_place",
                    current_price=px,
                    high_water_mark=new_hwm,
                    previous_stop=None,
                    new_stop=target,
                    dry_run=True,
                )
            req = StopSellRequest(
                symbol=sym,
                quantity=config.quantity,
                stop_price=target,
                comments=config.comments,
            )
            resp = await self._client.trades.sell(req, check_success=False)
            order_id = str(getattr(resp, "id", "") or getattr(resp, "dw_order_id", ""))
            self._states[sym] = TrailingStopState(
                symbol=sym,
                high_water_mark=new_hwm,
                current_stop=target,
                active_order_id=order_id or None,
            )
            _save_states(self._state_path, self._states)
            return TrailingStopResult(
                symbol=sym,
                action="place",
                current_price=px,
                high_water_mark=new_hwm,
                previous_stop=None,
                new_stop=target,
                order_id=order_id or None,
                dry_run=False,
            )

        # Case 2: Stop already exists -> ratchet up only if above min_step_pct threshold
        base_stop = current_stop if current_stop is not None else 0.0
        min_raise = base_stop * (1.0 + config.min_step_pct / 100.0)
        should_raise = desired_stop > 0 and desired_stop < px and desired_stop >= min_raise

        if not should_raise:
            if not dry_run and state is not None and new_hwm > state.high_water_mark:
                self._states[sym] = TrailingStopState(
                    symbol=sym,
                    high_water_mark=new_hwm,
                    current_stop=base_stop,
                    active_order_id=active_order_id,
                )
                _save_states(self._state_path, self._states)
            return TrailingStopResult(
                symbol=sym,
                action="none",
                current_price=px,
                high_water_mark=new_hwm,
                previous_stop=base_stop,
                new_stop=base_stop,
                order_id=active_order_id,
                dry_run=dry_run,
            )

        if dry_run:
            return TrailingStopResult(
                symbol=sym,
                action="would_raise",
                current_price=px,
                high_water_mark=new_hwm,
                previous_stop=base_stop,
                new_stop=desired_stop,
                order_id=active_order_id,
                dry_run=True,
            )

        # Live replace: cancel old stop first (Stake locks shares), then submit new StopSellRequest
        cancelled_live = False
        if live_stop is not None:
            ok = await self._client.orders.cancel(
                CancelOrderRequest(order_id=str(live_stop.order_id))
            )
            if not ok:
                return TrailingStopResult(
                    symbol=sym,
                    action="error",
                    current_price=px,
                    high_water_mark=new_hwm,
                    previous_stop=base_stop,
                    new_stop=desired_stop,
                    order_id=active_order_id,
                    dry_run=False,
                    error="failed to cancel existing stop order",
                )
            cancelled_live = True

        req = StopSellRequest(
            symbol=sym,
            quantity=config.quantity,
            stop_price=desired_stop,
            comments=config.comments,
        )
        try:
            resp = await self._client.trades.sell(req, check_success=False)
        except Exception as exc:
            logger.error(
                "CRITICAL: Cancelled stop for %s but failed to place new stop @ %.2f: %s",
                sym,
                desired_stop,
                exc,
            )
            if cancelled_live:
                self._states[sym] = TrailingStopState(
                    symbol=sym,
                    high_water_mark=new_hwm,
                    current_stop=0.0,
                    active_order_id=None,
                )
                _save_states(self._state_path, self._states)
            return TrailingStopResult(
                symbol=sym,
                action="error",
                current_price=px,
                high_water_mark=new_hwm,
                previous_stop=base_stop,
                new_stop=desired_stop,
                dry_run=False,
                unprotected=cancelled_live,
                error=str(exc),
            )

        new_order_id = str(getattr(resp, "id", "") or getattr(resp, "dw_order_id", ""))
        self._states[sym] = TrailingStopState(
            symbol=sym,
            high_water_mark=new_hwm,
            current_stop=desired_stop,
            active_order_id=new_order_id or None,
        )
        _save_states(self._state_path, self._states)
        return TrailingStopResult(
            symbol=sym,
            action="raise",
            current_price=px,
            high_water_mark=new_hwm,
            previous_stop=base_stop,
            new_stop=desired_stop,
            order_id=new_order_id or None,
            dry_run=False,
        )
