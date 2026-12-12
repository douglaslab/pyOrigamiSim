"""Regression tests for topology-derived rigid-body protocol routing."""

from __future__ import annotations

import ast
import types
from pathlib import Path

import pytest


SIMULATOR_ROOT = Path(__file__).resolve().parents[1]


def load_method(name, relative_path='origamimodels/origami.py'):
    source_path = SIMULATOR_ROOT / relative_path
    tree = ast.parse(source_path.read_text(encoding='utf-8'))
    method = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == name)
    module = ast.Module(body=[method], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {}
    exec(compile(module, str(source_path), 'exec'), namespace)
    return namespace[name]


RESOLVE_RIGID_BODY_PROTOCOL = load_method('resolve_rigid_body_protocol')
COUNT_INTERBODY_CONNECTIONS = load_method('count_interbody_connections')
GET_MIN_MAX_INTERBODY_DISTANCES = load_method(
    'get_min_max_interbody_distances',
    'origamisimulations/rb/utils/geometry.py')


def origami_with_body_count(count):
    return types.SimpleNamespace(
        rigid_bodies=[object() for _ in range(count)],
        num_rigid_bodies=count,
    )


def origami_with_connection(connection_type, same_body):
    first_body = object()
    second_body = first_body if same_body else object()
    connection = types.SimpleNamespace(
        type=connection_type,
        current_nucleotide=types.SimpleNamespace(rigid_body=first_body),
        next_nucleotide=types.SimpleNamespace(rigid_body=second_body),
    )
    nucleotide = types.SimpleNamespace(
        forward_connection=connection,
        next_nucleotide=None,
    )
    return types.SimpleNamespace(
        null_nucleotides_list=[types.SimpleNamespace(
            next_nucleotide=nucleotide)],
    )


def test_interbody_count_matches_soft_connections_between_distinct_bodies():
    assert COUNT_INTERBODY_CONNECTIONS(
        origami_with_connection('soft', same_body=False)) == 1


@pytest.mark.parametrize(
    ('connection_type', 'same_body'),
    (('rigid', False), ('cross', False), ('soft', True)),
)
def test_interbody_count_excludes_nonsoft_and_intrabody_connections(
        connection_type, same_body):
    assert COUNT_INTERBODY_CONNECTIONS(
        origami_with_connection(connection_type, same_body)) == 0


def test_auto_skips_a_single_detected_rigid_body():
    assert RESOLVE_RIGID_BODY_PROTOCOL(origami_with_body_count(1), 'auto') == (
        'skip', 'single-rigid-body-fast-path')


def test_auto_routes_thirty_detected_struts_directly_to_minimize():
    assert RESOLVE_RIGID_BODY_PROTOCOL(origami_with_body_count(30), 'auto') == (
        'minimize', 'multi-rigid-body-detected')


def test_auto_routes_disconnected_multibody_topology_to_minimize():
    assert RESOLVE_RIGID_BODY_PROTOCOL(origami_with_body_count(4), 'auto') == (
        'minimize', 'multi-rigid-body-detected')


@pytest.mark.parametrize('bond_distances', ({}, {'interbody': {}}))
def test_empty_interbody_distances_do_not_abort_rb_minimization(
        bond_distances):
    simulation = types.SimpleNamespace(bond_distances=bond_distances)

    assert GET_MIN_MAX_INTERBODY_DISTANCES(simulation) is False
    assert simulation.min_interbody_distance is None
    assert simulation.max_interbody_distance is None


def test_interbody_distance_bounds_are_reported_when_available():
    simulation = types.SimpleNamespace(bond_distances={
        'interbody': {(1, 2): 4.5, (2, 3): 8.25},
    })

    assert GET_MIN_MAX_INTERBODY_DISTANCES(simulation) is True
    assert simulation.min_interbody_distance == 4.5
    assert simulation.max_interbody_distance == 8.25


def test_explicit_skip_remains_explicit():
    assert RESOLVE_RIGID_BODY_PROTOCOL(origami_with_body_count(4), 'skip') == (
        'skip', 'requested')


@pytest.mark.parametrize('protocol', ('single', 'multi', 'minimize'))
def test_explicit_multibody_protocols_remain_explicit(protocol):
    assert RESOLVE_RIGID_BODY_PROTOCOL(
        origami_with_body_count(2), protocol) == (
        protocol, 'requested-explicit-protocol')


@pytest.mark.parametrize('protocol', ('single', 'multi', 'minimize'))
def test_explicit_protocols_are_not_rewritten_for_one_body(protocol):
    assert RESOLVE_RIGID_BODY_PROTOCOL(
        origami_with_body_count(1), protocol) == (
        protocol, 'requested-explicit-protocol')


def test_inconsistent_ingestion_counts_fail_closed():
    origami = origami_with_body_count(2)
    origami.num_rigid_bodies = 1
    with pytest.raises(RuntimeError, match='topology count mismatch'):
        RESOLVE_RIGID_BODY_PROTOCOL(origami, 'auto')
