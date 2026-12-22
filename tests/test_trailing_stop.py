import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from stake.order import OrderTypeEnum
from stake.trailing_stop import TrailingStopConfig, TrailingStopManager


def _make_fake_order(symbol, order_id, stop_price):
    return SimpleNamespace(
        symbol=symbol,
        order_id=order_id,
        stop_price=stop_price,
        side="SELL",
        order_type=OrderTypeEnum.STOP,
    )


def _make_fake_client(orders=None, fail_sell=False):
    client = SimpleNamespace()
    client.orders = SimpleNamespace()
    client.orders.list = AsyncMock(return_value=list(orders or []))
    client.orders.cancel = AsyncMock(return_value=True)
    client.trades = SimpleNamespace()
    if fail_sell:
        client.trades.sell = AsyncMock(side_effect=RuntimeError("network drop"))
    else:
        client.trades.sell = AsyncMock(
            return_value=SimpleNamespace(id="ord-new", dw_order_id="dw-new")
        )
    return client


class TestTrailingStop(unittest.IsolatedAsyncioTestCase):
    async def test_dry_run_places_nothing(self):
        client = _make_fake_client()
        mgr = TrailingStopManager(client)
        cfg = TrailingStopConfig(symbol="AMD", quantity=5.9968, trail_pct=10.0)
        res = await mgr.evaluate(cfg, current_price=500.0, dry_run=True)
        self.assertEqual(res.action, "would_place")
        self.assertEqual(res.new_stop, 450.0)
        self.assertTrue(res.dry_run)
        client.trades.sell.assert_not_awaited()
        client.orders.cancel.assert_not_awaited()

    async def test_live_place_then_ratchet_up_never_down(self):
        client = _make_fake_client()
        mgr = TrailingStopManager(client)
        cfg = TrailingStopConfig(
            symbol="PAA", quantity=110.4, trail_pct=8.0, min_step_pct=0.5
        )

        # Initial live place @ 24.00 -> stop 22.08
        r1 = await mgr.evaluate(cfg, current_price=24.00, dry_run=False)
        self.assertEqual(r1.action, "place")
        self.assertEqual(r1.new_stop, 22.08)
        self.assertEqual(r1.order_id, "ord-new")

        # Pullback to 23.00 -> must NOT lower stop
        client.orders.list = AsyncMock(
            return_value=[_make_fake_order("PAA", "ord-new", 22.08)]
        )
        r2 = await mgr.evaluate(cfg, current_price=23.00, dry_run=False)
        self.assertEqual(r2.action, "none")
        self.assertEqual(r2.new_stop, 22.08)
        client.orders.cancel.assert_not_awaited()

        # New high 26.00 -> desired 23.92 -> cancel old & place new
        r3 = await mgr.evaluate(cfg, current_price=26.00, dry_run=False)
        self.assertEqual(r3.action, "raise")
        self.assertEqual(r3.previous_stop, 22.08)
        self.assertEqual(r3.new_stop, 23.92)
        client.orders.cancel.assert_awaited_once()
        self.assertEqual(client.trades.sell.await_count, 2)

    async def test_min_step_prevents_churn(self):
        client = _make_fake_client(
            orders=[_make_fake_order("WULF", "ord-1", 9.55)]
        )
        mgr = TrailingStopManager(client)
        cfg = TrailingStopConfig(
            symbol="WULF", quantity=357.0, trail_pct=8.0, min_step_pct=1.0
        )
        # 10.40 * 0.92 = 9.57 (+0.2% < 1.0% min_step) -> no churn
        res = await mgr.evaluate(cfg, current_price=10.40, dry_run=False)
        self.assertEqual(res.action, "none")
        client.orders.cancel.assert_not_awaited()
        client.trades.sell.assert_not_awaited()

    async def test_failed_replacement_flags_unprotected(self):
        client = _make_fake_client(
            orders=[_make_fake_order("AMD", "ord-1", 450.0)],
            fail_sell=True,
        )
        mgr = TrailingStopManager(client)
        cfg = TrailingStopConfig(symbol="AMD", quantity=5.9968, trail_pct=10.0)
        res = await mgr.evaluate(cfg, current_price=550.0, dry_run=False)
        self.assertEqual(res.action, "error")
        self.assertTrue(res.unprotected)
        self.assertIn("network drop", res.error)
        self.assertIsNone(mgr.states["AMD"].active_order_id)


if __name__ == "__main__":
    unittest.main()
