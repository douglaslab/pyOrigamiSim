import pytest

from model_sandbox.langevin_surrogate.w4_compare import (
    paired_aggregate,
    paired_rows,
)


def test_pairing_and_bootstrap_retain_small_and_adverse_effects() -> None:
    b_rows = [
        {"design_id": "a", "seed": "42", "error": "1.0"},
        {"design_id": "b", "seed": "42", "error": "2.0"},
        {"design_id": "c", "seed": "42", "error": "3.0"},
    ]
    c_rows = [
        {"design_id": "c", "seed": "42", "error": "3.3"},
        {"design_id": "a", "seed": "42", "error": "0.9"},
        {"design_id": "b", "seed": "42", "error": "2.1"},
    ]

    paired = paired_rows(
        b_rows,
        c_rows,
        key_fields=("design_id", "seed"),
        metrics=("error",),
        label="synthetic",
    )
    aggregate = paired_aggregate(
        paired,
        family="direct",
        metrics=("error",),
        bootstrap_samples=1_000,
        bootstrap_seed=7,
    )[0]

    assert [row["design_id"] for row in paired] == ["a", "b", "c"]
    assert aggregate["b_estimate"] == 2.0
    assert aggregate["c_estimate"] == pytest.approx(2.1)
    assert aggregate["c_minus_b_estimate"] == pytest.approx(0.1)
    assert aggregate["c_minus_b_minimum"] == pytest.approx(-0.1)
    assert aggregate["c_minus_b_maximum"] == pytest.approx(0.3)
    assert aggregate["c_minus_b_ci95_low"] <= aggregate["c_minus_b_estimate"]
    assert aggregate["c_minus_b_ci95_high"] >= aggregate["c_minus_b_estimate"]


def test_pairing_rejects_different_design_sets() -> None:
    with pytest.raises(ValueError, match="identities differ"):
        paired_rows(
            [{"design_id": "a", "value": "1"}],
            [{"design_id": "b", "value": "1"}],
            key_fields=("design_id",),
            metrics=("value",),
            label="synthetic",
        )
