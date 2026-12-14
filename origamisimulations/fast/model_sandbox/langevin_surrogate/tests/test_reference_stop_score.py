from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from model_sandbox.langevin_surrogate.reference_stop_score import (
    trajectory_topology_audit,
)


def topology():
    return SimpleNamespace(
        particles=SimpleNamespace(
            N=3,
            types=["base", "phosphate"],
            typeid=np.asarray([0, 1, 0], dtype=np.uint32),
        ),
        bonds=SimpleNamespace(
            N=2,
            types=["backbone"],
            typeid=np.asarray([0, 0], dtype=np.uint32),
            group=np.asarray([[0, 1], [1, 2]], dtype=np.uint32),
        ),
        angles=SimpleNamespace(
            N=1,
            types=["axis-angle-near"],
            typeid=np.asarray([0], dtype=np.uint32),
            group=np.asarray([[0, 1, 2]], dtype=np.uint32),
        ),
        dihedrals=SimpleNamespace(
            N=1,
            types=["a", "b"],
            typeid=np.asarray([0], dtype=np.uint32),
            group=np.asarray([[0, 1, 2, 0]], dtype=np.uint32),
        ),
    )


def test_trajectory_topology_audit_records_dihedral_type_remap() -> None:
    reference = topology()
    candidate = deepcopy(reference)
    candidate.dihedrals.typeid[0] = 1
    assert trajectory_topology_audit(reference, candidate) == {
        "dihedral_typeid_mismatch_count": 1,
        "dihedral_typeid_first_mismatch_index": 0,
        "dihedral_typeid_first_reference_value": 0,
        "dihedral_typeid_first_trajectory_value": 1,
    }


def test_trajectory_topology_audit_rejects_connectivity_change() -> None:
    reference = topology()
    candidate = deepcopy(reference)
    candidate.dihedrals.group[0, 3] = 2
    with pytest.raises(ValueError, match="dihedral connectivity"):
        trajectory_topology_audit(reference, candidate)


def test_trajectory_topology_audit_rejects_scored_angle_change() -> None:
    reference = topology()
    candidate = deepcopy(reference)
    candidate.angles.typeid[0] = 1
    with pytest.raises(ValueError, match="angle entries"):
        trajectory_topology_audit(reference, candidate)
