from __future__ import annotations

from model_sandbox.langevin_surrogate.reference_finetune import (
    auxiliary_epoch_records,
)


def records(count: int) -> list[dict[str, object]]:
    return [{"design": f"design_{index}"} for index in range(count)]


def test_auxiliary_epoch_records_cycles_through_every_design() -> None:
    source = records(10)
    observed = {
        str(record["design"])
        for epoch in range(1, 4)
        for record in auxiliary_epoch_records(
            source,
            examples_per_epoch=4,
            epoch=epoch,
            seed=17,
        )
    }
    assert observed == {str(record["design"]) for record in source}


def test_auxiliary_epoch_records_zero_means_all() -> None:
    source = records(7)
    observed = auxiliary_epoch_records(
        source,
        examples_per_epoch=0,
        epoch=2,
        seed=17,
    )
    assert {str(record["design"]) for record in observed} == {
        str(record["design"]) for record in source
    }
