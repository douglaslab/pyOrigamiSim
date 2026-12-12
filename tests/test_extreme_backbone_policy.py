"""Targeted tests for unresolved extreme-backbone handling."""

from types import SimpleNamespace

from origamimodels.sim_prep import apply_extreme_backbone_policy


class FakeConnection:
    def __init__(self, current, nxt, distance_nm, far=True):
        self.current_nucleotide = current
        self.next_nucleotide = nxt
        self.distance_nm = distance_nm
        self.far = far

    def is_far_dsDNA_connection(self):
        return self.far

    def determine_p_p_distance(self):
        return self.distance_nm


def make_origami(distance_nm=150.0):
    current = SimpleNamespace(
        key=(15, 424, 1, 0),
        UC3B_sim_particle_ids={'base': 10, 'phosphate': 11},
        forward_connection=None,
    )
    nxt = SimpleNamespace(
        key=(15, 5, 1, 0),
        UC3B_sim_particle_ids={'base': 20, 'phosphate': 21},
        forward_connection=None,
        next_nucleotide=None,
    )
    current.forward_connection = FakeConnection(current, nxt, distance_nm)
    current.next_nucleotide = nxt
    null = SimpleNamespace(next_nucleotide=current)
    simulation = SimpleNamespace(
        harmonic_bonds={
            (10, 20): 'b-b-far',
            (11, 21): 'p-p-rigid-far',
            (30, 31): 'b-b-far',
            (40, 41): 'b-b-near',
            (50, 51): 'p-p-soft-far',
            (52, 53): 'p-p-soft-near',
        },
        harmonic_angles={
            (9, 10, 20): 'axis-angle-far',
            (10, 20, 21): 'b-b-p-angle-far',
            (29, 30, 31): 'axis-angle-far',
        },
        harmonic_dihedrals={
            (11, 10, 20, 21): 'backbone-dihedral-far',
            (32, 30, 31, 33): 'backbone-dihedral-far',
        },
    )
    return SimpleNamespace(
        UC3B_simulation=simulation,
        null_nucleotides_list=[null],
    )


def test_attempt_reports_without_changing_topology():
    origami = make_origami()
    before = (
        dict(origami.UC3B_simulation.harmonic_bonds),
        dict(origami.UC3B_simulation.harmonic_angles),
        dict(origami.UC3B_simulation.harmonic_dihedrals),
    )
    report = apply_extreme_backbone_policy(
        origami, cutoff_nm=100.0, policy='attempt')
    after = (
        origami.UC3B_simulation.harmonic_bonds,
        origami.UC3B_simulation.harmonic_angles,
        origami.UC3B_simulation.harmonic_dihedrals,
    )
    assert before == after
    assert report['detected_connection_count'] == 1
    assert report['omitted_topology_counts'] == {
        'bonds': 0, 'angles': 0, 'dihedrals': 0}
    assert report['omitted_unpaired_soft_connector_bonds'] == 0


def test_omit_removes_extreme_edge_terms_and_long_soft_connectors():
    origami = make_origami()
    report = apply_extreme_backbone_policy(
        origami, cutoff_nm=100.0, policy='omit')
    simulation = origami.UC3B_simulation

    assert report['detected_connection_count'] == 1
    assert report['minimum_detected_distance_nm'] == 150.0
    assert report['maximum_detected_distance_nm'] == 150.0
    assert report['omitted_topology_counts'] == {
        'bonds': 3, 'angles': 2, 'dihedrals': 1}
    assert report['omitted_unpaired_soft_connector_bonds'] == 1
    assert simulation.harmonic_bonds == {
        (30, 31): 'b-b-far',
        (40, 41): 'b-b-near',
        (52, 53): 'p-p-soft-near',
    }
    assert simulation.harmonic_angles == {
        (29, 30, 31): 'axis-angle-far'}
    assert simulation.harmonic_dihedrals == {
        (32, 30, 31, 33): 'backbone-dihedral-far'}


def test_connection_below_cutoff_is_unchanged():
    origami = make_origami(distance_nm=99.9)
    report = apply_extreme_backbone_policy(
        origami, cutoff_nm=100.0, policy='omit')
    assert report['detected_connection_count'] == 0
    assert report['omitted_unpaired_soft_connector_bonds'] == 0
    assert len(origami.UC3B_simulation.harmonic_bonds) == 6
