import json
import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

SIMULATOR_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIMULATOR_ROOT))

from origamimodels.models import Nucleotide, NucleotideGroup
from origamimodels.origami import Origami, UnsupportedInsertionError
from origamisimulations.input_validation import (
    CadnanoInputError,
    UnsupportedCadnanoDesignError,
    describe_same_helix_links,
    find_same_helix_links,
    validate_cadnano_input,
)
from origamisimulations.simulations import RigidBodySimulation


UNUSED = [-1, -1, -1, -1]


def tiny_v2():
    scaf = [UNUSED.copy() for _ in range(32)]
    stap = [UNUSED.copy() for _ in range(32)]
    scaf[0] = [-1, -1, 0, 1]
    scaf[1] = [0, 0, -1, -1]
    stap[0] = [0, 1, -1, -1]
    stap[1] = [-1, -1, 0, 0]
    return {
        'name': 'tiny',
        'vstrands': [{
            'num': 0,
            'row': 0,
            'col': 0,
            'scaf': scaf,
            'stap': stap,
            'loop': [0] * 32,
            'skip': [0] * 32,
        }],
    }


def write_json(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')
    return path


def test_valid_v2_reports_duplex_extent(tmp_path):
    profile = validate_cadnano_input(write_json(tmp_path / 'tiny.json', tiny_v2()))
    assert profile == {
        'format': 'v2',
        'virtual_helices': 1,
        'helix_width_slots': 32,
        'duplex_slots': 2,
    }


def test_nonreciprocal_pointer_is_rejected_before_simulation(tmp_path):
    design = tiny_v2()
    design['vstrands'][0]['scaf'][1] = [0, 7, -1, -1]
    with pytest.raises(CadnanoInputError, match='NONRECIPROCAL_POINTER'):
        validate_cadnano_input(write_json(tmp_path / 'bad.json', design))


def test_no_duplex_and_empty_design_are_explicitly_unsupported(tmp_path):
    design = tiny_v2()
    design['vstrands'][0]['stap'] = [UNUSED.copy() for _ in range(32)]
    with pytest.raises(UnsupportedCadnanoDesignError, match='NO_DUPLEX'):
        validate_cadnano_input(write_json(tmp_path / 'single.json', design))

    with pytest.raises(UnsupportedCadnanoDesignError, match='EMPTY_DESIGN'):
        validate_cadnano_input(write_json(
            tmp_path / 'empty.json', {'name': 'empty', 'vstrands': []}))

    metadata_only = tiny_v2()
    metadata_only['vstrands'][0]['scaf'] = [UNUSED.copy() for _ in range(32)]
    metadata_only['vstrands'][0]['stap'] = [UNUSED.copy() for _ in range(32)]
    with pytest.raises(UnsupportedCadnanoDesignError, match='EMPTY_DESIGN'):
        validate_cadnano_input(write_json(
            tmp_path / 'metadata-only.json', metadata_only))


def test_python_literal_is_not_silently_accepted_as_json(tmp_path):
    path = tmp_path / 'literal.json'
    path.write_text("{'name': 'not-json', 'vstrands': []}", encoding='utf-8')
    with pytest.raises(CadnanoInputError, match='INVALID_JSON'):
        validate_cadnano_input(path)


def test_c25_and_v3_are_content_detected(tmp_path):
    c25 = {
        'vstrands': [{
            'num': 0, 'row': 0, 'col': 0,
            'fwd_ss': [], 'rev_ss': [],
        }],
    }
    v3 = {'format': '3.1', 'parts': [{'vh_list': []}]}
    assert validate_cadnano_input(
        write_json(tmp_path / 'renamed-c25.json', c25))['format'] == 'c25'
    assert validate_cadnano_input(
        write_json(tmp_path / 'v3.json', v3))['format'] == 'v3'


def test_terminal_insert_uses_inclusive_cadnano_index_domain():
    origami = Origami()
    origami.max_idx = 3
    null = Nucleotide()
    nucleotide = Nucleotide()
    group = NucleotideGroup()
    nucleotide.vh = 0
    nucleotide.idx = 3
    nucleotide.direction = 1
    nucleotide.insert = 1
    nucleotide.nucleotide_group = group
    group.type = 'dsDNA'
    nucleotide.coordinates['phosphate'] = np.zeros(3)
    nucleotide.coordinates['base'] = np.zeros(3)
    nucleotide.oligo = SimpleNamespace()
    nucleotide.color_rgb = (0.0, 0.0, 0.0)
    null.next_nucleotide = nucleotide
    nucleotide.prev_nucleotide = null
    origami.null_nucleotides_list = [null]

    origami.incorporate_inserts()

    assert len(origami.insert_shift_vector[0]) == 4
    assert origami.insert_shift_vector[0][3] == 0.0


def test_extreme_unpaired_insertion_is_omitted_and_reported():
    origami = Origami()
    nucleotide = Nucleotide()
    nucleotide.vh = 6
    nucleotide.idx = 128
    nucleotide.direction = 1
    nucleotide.insert = 163
    origami.nucleotide_map[(6, 128, 1)] = nucleotide

    report = origami.apply_extreme_insertion_policy(
        threshold=150, policy='omit-unpaired')

    assert nucleotide.insert == 0
    assert report['detected_sites'] == 1
    assert report['omitted_sites'] == 1
    assert report['omitted_nucleotides'] == 163
    assert report['events'][0]['classification'] == 'unpaired_ssdna'


def test_extreme_paired_insertion_is_retained():
    origami = Origami()
    forward = Nucleotide()
    reverse = Nucleotide()
    for nucleotide, direction in ((forward, 1), (reverse, -1)):
        nucleotide.vh = 52
        nucleotide.idx = 228
        nucleotide.direction = direction
        nucleotide.insert = 168
        origami.nucleotide_map[(52, 228, direction)] = nucleotide

    report = origami.apply_extreme_insertion_policy(
        threshold=150, policy='omit-unpaired')

    assert forward.insert == reverse.insert == 168
    assert report['omitted_sites'] == 0
    assert report['retained_paired_sites'] == 1
    assert report['events'][0]['classification'] == 'paired_duplex'


def test_unpaired_insert_does_not_shift_downstream_lattice_slots():
    origami = Origami()
    origami.max_idx = 4
    null = Nucleotide()
    inserted_at = Nucleotide()
    downstream = Nucleotide()
    group = NucleotideGroup()
    group.type = 'ssDNA'
    inserted_at.vh = downstream.vh = 7
    inserted_at.idx = 3
    downstream.idx = 4
    inserted_at.direction = downstream.direction = 1
    inserted_at.insert = 5
    downstream.insert = 0
    inserted_at.nucleotide_group = group
    inserted_at.coordinates['phosphate'] = np.zeros(3)
    inserted_at.coordinates['base'] = np.zeros(3)
    downstream.coordinates['phosphate'] = np.zeros(3)
    downstream.coordinates['base'] = np.zeros(3)
    inserted_at.oligo = SimpleNamespace()
    inserted_at.color_rgb = (0.0, 0.0, 0.0)
    null.next_nucleotide = inserted_at
    inserted_at.prev_nucleotide = null
    inserted_at.next_nucleotide = downstream
    downstream.prev_nucleotide = inserted_at
    origami.null_nucleotides_list = [null]

    origami.incorporate_inserts()
    origami.shift_nucleotides()

    assert 7 not in origami.insert_shift_vector
    assert downstream.shift_z == 0.0


def _paired_insert_layout(n_insert, **settings):
    origami = Origami()
    for name, value in settings.items():
        setattr(origami, name, value)
    origami.max_idx = 4
    inserted_null = Nucleotide()
    inserted_at = Nucleotide()
    inserted_downstream = Nucleotide()
    control_null = Nucleotide()
    control = Nucleotide()
    paired_group = NucleotideGroup()
    paired_group.type = 'dsDNA'
    control_group = NucleotideGroup()
    control_group.type = 'dsDNA'

    inserted_at.vh = inserted_downstream.vh = 7
    inserted_at.idx = 3
    inserted_downstream.idx = 4
    inserted_at.direction = inserted_downstream.direction = 1
    inserted_at.insert = n_insert
    inserted_downstream.insert = 0
    inserted_at.nucleotide_group = paired_group
    inserted_downstream.nucleotide_group = paired_group
    control.vh = 8
    control.idx = 4
    control.direction = 1
    control.insert = 0
    control.nucleotide_group = control_group

    for nucleotide in (inserted_at, inserted_downstream, control):
        nucleotide.coordinates['phosphate'] = np.zeros(3)
        nucleotide.coordinates['base'] = np.zeros(3)
        nucleotide.oligo = SimpleNamespace()
        nucleotide.color_rgb = (0.0, 0.0, 0.0)

    inserted_null.next_nucleotide = inserted_at
    inserted_at.prev_nucleotide = inserted_null
    inserted_at.next_nucleotide = inserted_downstream
    inserted_downstream.prev_nucleotide = inserted_at
    control_null.next_nucleotide = control
    control.prev_nucleotide = control_null
    origami.null_nucleotides_list = [inserted_null, control_null]

    origami.incorporate_inserts()
    origami.shift_nucleotides()
    _paired_insert_layout.report = origami.insertion_layout_report

    return inserted_at, inserted_downstream, control


def test_short_paired_insert_stays_inside_its_column_gap():
    for n_insert in (1, 2):
        inserted_at, inserted_downstream, control = _paired_insert_layout(
            n_insert)
        z = []
        nucleotide = inserted_at.next_nucleotide
        while nucleotide is not inserted_downstream:
            assert np.all(nucleotide.coordinates['base'][:2] == 0.0)
            z.append(nucleotide.coordinates['base'][2])
            nucleotide = nucleotide.next_nucleotide
        assert np.allclose(z, 0.34*np.arange(1, n_insert + 1)/(n_insert + 1))
        assert inserted_downstream.shift_z == 0.0
        assert control.shift_z == 0.0
    assert z == [0.34/3, 0.34/3 + 0.34/3]


def test_long_insert_is_laid_out_as_a_loop_off_the_helix():
    inserted_at, inserted_downstream, control = _paired_insert_layout(11)

    points = [inserted_at.coordinates['base'].copy()]
    nucleotide = inserted_at.next_nucleotide
    while nucleotide is not inserted_downstream:
        points.append(nucleotide.coordinates['base'].copy())
        nucleotide = nucleotide.next_nucleotide
    points = np.array(points)
    assert len(points) == 12
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    assert np.all(steps > 0.4) and np.all(steps < 0.55)
    # The loop closes back on the insertion site and stays within its gap in z
    assert np.linalg.norm(points[-1][:2] - points[0][:2]) < 0.55
    assert np.all(points[1:, 2] > 0.0) and np.all(points[1:, 2] < 0.34)
    assert np.max(np.linalg.norm(points[:, :2], axis=1)) > 1.5
    assert inserted_downstream.shift_z == 0.0
    assert control.shift_z == 0.0


def test_long_insert_report_names_the_site():
    _paired_insert_layout(11)
    report = _paired_insert_layout.report
    assert report['long_sites'] == 1 and report['longest_nt'] == 11
    assert report['events'] == [{
        'virtual_helix': 7, 'base_index': 3, 'insertion_length': 11,
        'strand_count': 1, 'classification': 'paired_duplex',
        'layout': 'loop'}]
    _paired_insert_layout(2)
    assert _paired_insert_layout.report['long_sites'] == 0
    assert _paired_insert_layout.report['insertion_sites'] == 1


def test_error_layout_stops_and_names_the_site():
    with pytest.raises(UnsupportedInsertionError) as caught:
        _paired_insert_layout(11, insert_long_layout='error')
    assert 'helix 7 index 3 (11 nt, paired)' in str(caught.value)
    # Insertions that fit the gap are unaffected by the policy
    _paired_insert_layout(2, insert_long_layout='error')


def test_gap_maximum_is_adjustable():
    inserted_at, inserted_downstream, _ = _paired_insert_layout(
        3, insert_gap_max=3)
    nucleotide = inserted_at.next_nucleotide
    while nucleotide is not inserted_downstream:
        assert np.all(nucleotide.coordinates['base'][:2] == 0.0)
        nucleotide = nucleotide.next_nucleotide
    assert _paired_insert_layout.report['long_sites'] == 0


def test_axis_layout_lengthens_the_helix_for_a_paired_insert():
    inserted_at, inserted_downstream, control = _paired_insert_layout(
        11, insert_long_layout='axis')
    nucleotide = inserted_at.next_nucleotide
    while nucleotide is not inserted_downstream:
        assert np.all(nucleotide.coordinates['base'][:2] == 0.0)
        nucleotide = nucleotide.next_nucleotide
    assert inserted_downstream.shift_z == pytest.approx(12*0.17 - 0.34)
    assert control.shift_z == 0.0
    assert _paired_insert_layout.report['events'][0]['layout'] == 'axis'


def test_unknown_layout_is_rejected():
    with pytest.raises(ValueError):
        _paired_insert_layout(11, insert_long_layout='spiral')


def test_no_far_contacts_return_a_stable_numeric_metric_schema():
    simulation = SimpleNamespace(
        bond_distances={'interbody': {}},
        interbody_near_map={},
    )
    passed, metrics = RigidBodySimulation.check_far_bond_convergence(simulation)
    assert passed is True
    assert metrics['n_far'] == 0
    assert metrics['strain_max'] == 0.0
    assert metrics['frac_strained_gt_20pct'] == 0.0


def test_same_helix_links_are_listed_longest_first(tmp_path):
    design = tiny_v2()
    assert find_same_helix_links(
        write_json(tmp_path / 'plain.json', design)) == []
    stap = design['vstrands'][0]['stap']
    stap[20] = [0, 30, -1, -1]
    stap[30] = [-1, -1, 0, 20]
    stap[5] = [0, 8, -1, -1]
    stap[8] = [-1, -1, 0, 5]
    links = find_same_helix_links(write_json(tmp_path / 'wrap.json', design))
    assert [(link['from_index'], link['to_index'], link['span_slots'])
            for link in links] == [(30, 20, 10), (8, 5, 3)]
    assert links[0]['strand'] == 'staple'
    assert describe_same_helix_links(links, limit=1) == (
        'staple helix 0 index 30 to 20, 1 more')


def test_same_helix_links_ignore_unreadable_and_other_formats(tmp_path):
    bad = tmp_path / 'bad.json'
    bad.write_text('{not json', encoding='utf-8')
    assert find_same_helix_links(bad) == []
    assert find_same_helix_links(write_json(
        tmp_path / 'v3.json', {'format': '3.0', 'parts': [{}]})) == []
