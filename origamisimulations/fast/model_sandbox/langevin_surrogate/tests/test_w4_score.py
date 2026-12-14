from types import SimpleNamespace

import numpy as np
import pytest

from model_sandbox.langevin_surrogate.w4_score import (
    GEOMETRY_EFFECT_FIELDS,
    attempt_outcome,
    endpoint_row,
    geometry_effects,
)


def topology() -> SimpleNamespace:
    return SimpleNamespace(
        configuration=SimpleNamespace(
            box=np.asarray([20.0, 20.0, 20.0, 0.0, 0.0, 0.0])
        ),
        bonds=SimpleNamespace(
            N=2,
            group=np.asarray([[0, 1], [1, 2]], dtype=np.int64),
        ),
        angles=SimpleNamespace(
            N=1,
            group=np.asarray([[0, 1, 2]], dtype=np.int64),
            types=["axis-angle-near"],
            typeid=np.asarray([0], dtype=np.int64),
        ),
    )


def test_endpoint_row_keeps_inference_simulation_and_geometry_separate() -> None:
    target = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    row = endpoint_row(
        metadata={"design_id": "example"},
        condition="surrogate_stop",
        step=500_000,
        frame=topology(),
        positions=target,
        target=target,
        base_mask=np.asarray([True, False, True]),
        inference_seconds=0.25,
        langevin_seconds=12.0,
        simulation_wall_seconds=14.0,
        work_saved_fraction=0.75,
        positions_by_step={500_000: target},
    )

    assert row["target_rmsd_nm"] == 0.0
    assert row["step_fraction_of_2m"] == 0.25
    assert row["work_saved_fraction"] == 0.75
    assert row["inference_seconds_median_preloaded_graph"] == 0.25
    assert row["langevin_seconds"] == 12.0
    assert row["simulation_wall_seconds"] == 14.0
    assert row["total_phase2_wall_seconds"] == 14.25
    assert row["bond_length_abs_error_nm_p99"] == 0.0
    assert row["angle_abs_error_deg_p99"] == 0.0


def test_geometry_effects_retain_small_and_adverse_deltas() -> None:
    direct = {field: 1.0 for field in GEOMETRY_EFFECT_FIELDS}
    surrogate = {field: 1.05 for field in GEOMETRY_EFFECT_FIELDS}
    native_stop = {field: 1.10 for field in GEOMETRY_EFFECT_FIELDS}
    native_fixed = {field: 0.95 for field in GEOMETRY_EFFECT_FIELDS}
    row: dict[str, object] = {}

    geometry_effects(
        row,
        surrogate=surrogate,
        direct=direct,
        native_stop=native_stop,
        native_fixed=native_fixed,
    )

    for field in GEOMETRY_EFFECT_FIELDS:
        assert row[f"surrogate_stop_minus_direct_{field}"] == pytest.approx(0.05)
        assert row[f"surrogate_stop_minus_native_stop_{field}"] == pytest.approx(
            -0.05
        )
        assert row[
            f"surrogate_stop_minus_native_fixed_2m_{field}"
        ] == pytest.approx(0.10)


def test_attempt_outcome_preserves_failed_neighborlist_attempt(tmp_path) -> None:
    run_root = tmp_path / "design"
    logs = run_root / "stop" / "2_logs"
    logs.mkdir(parents=True)
    (logs / "run_status.json").write_text(
        '{"actual_timestep": 0, "status": "failed", '
        '"stage": "langevin", "reason": "process exited"}\n',
        encoding="utf-8",
    )
    (logs / "nlist_provenance.json").write_text(
        '{"last_event": "run-error", "final_timestep": 3160}\n',
        encoding="utf-8",
    )
    (run_root / "stop.stderr.log").write_text(
        "RuntimeError: Error updating neighborlist\n",
        encoding="utf-8",
    )

    outcome = attempt_outcome(
        {
            "completed": False,
            "elapsed_seconds": 12.5,
            "simulation_exit_code": 1,
        },
        run_root,
    )

    assert outcome["completed_fraction"] == 0
    assert outcome["failure_fraction"] == 1
    assert outcome["neighborlist_failure_fraction"] == 1
    assert outcome["pre_first_checkpoint_failure_fraction"] == 1
    assert outcome["actual_timestep"] == 3160
    assert outcome["attempt_wall_seconds"] == 12.5
    assert outcome["failure_kind"] == "neighborlist_update_error"
    assert outcome["run_status_sha256"]
    assert outcome["nlist_provenance_sha256"]
    assert outcome["stderr_sha256"]
