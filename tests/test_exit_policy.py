"""Shared exit-policy parity tests for PAPER streaming and replay."""

from decimal import Decimal

from app.paper.exit_policy import tighten_dynamic_stop, widen_target


def test_widen_target_never_moves_the_structural_target_closer() -> None:
    """A reward/risk target may extend a trade but never shorten its objective."""
    assert widen_target(
        is_long=True,
        entry_reference=Decimal("100"),
        stop=Decimal("98"),
        structural_target=Decimal("103"),
        target_reward_risk=Decimal("2"),
    ) == Decimal("104")
    assert widen_target(
        is_long=False,
        entry_reference=Decimal("100"),
        stop=Decimal("102"),
        structural_target=Decimal("97"),
        target_reward_risk=Decimal("2"),
    ) == Decimal("96")


def test_dynamic_stop_matches_break_even_and_trailing_for_both_directions() -> None:
    """Break-even and trailing tighten symmetrically and never widen the stop."""
    common = {
        "tick_size": Decimal("0.25"),
        "break_even_trigger_ticks": Decimal("8"),
        "break_even_lock_ticks": Decimal("2"),
        "trail_activation_ticks": Decimal("16"),
        "trail_distance_ticks": Decimal("10"),
    }
    assert tighten_dynamic_stop(
        is_long=True,
        entry=Decimal("100"),
        current_stop=Decimal("95"),
        maximum_favorable_points=Decimal("4"),
        **common,
    ) == Decimal("101.50")
    assert tighten_dynamic_stop(
        is_long=False,
        entry=Decimal("100"),
        current_stop=Decimal("105"),
        maximum_favorable_points=Decimal("4"),
        **common,
    ) == Decimal("98.50")


def test_dynamic_stop_stays_put_before_activation() -> None:
    """An exit rule cannot change risk before its configured trigger."""
    assert tighten_dynamic_stop(
        is_long=True,
        entry=Decimal("100"),
        current_stop=Decimal("95"),
        maximum_favorable_points=Decimal("1"),
        tick_size=Decimal("0.25"),
        break_even_trigger_ticks=Decimal("8"),
        break_even_lock_ticks=Decimal("2"),
        trail_activation_ticks=Decimal("16"),
        trail_distance_ticks=Decimal("10"),
    ) == Decimal("95")
