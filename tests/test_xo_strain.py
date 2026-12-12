"""Tests for the topology-aware crossover-strain rule.

The rule assigns a per-junction equilibrium dihedral angle from design topology,
so its failure modes are silent-wrong-physics rather than crashes: a
non-deterministic chain walk, an asymmetric bin boundary, a junction that
quietly keeps the shared angle, or an unbounded HOOMD type inventory. Each of
those is pinned here.
"""

import math
import sys
import types
import unittest
from pathlib import Path
from unittest import mock


SIMULATOR_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIMULATOR_ROOT))

# sim_prep imports simulations, which imports hoomd. The strain helpers
# themselves are pure, so load the module by source with a stub in place when
# HOOMD is unavailable (this suite is meant to run on CPU without a GPU build).
try:
    from origamimodels import sim_prep
except ImportError:                                            # pragma: no cover
    stub = types.ModuleType('origamisimulations.simulations')
    stub.RigidBodySimulation = object
    stub.UC3BodySimulation = object
    sys.modules.setdefault('origamisimulations.simulations', stub)
    from origamimodels import sim_prep


class FakeSim:
    """Minimal stand-in for UC3BodySimulation's strain-rule attributes."""

    def __init__(self, **kwargs):
        self.xo_strain_phi_scale = kwargs.get('phi_scale', 1.5)
        self.xo_strain_r0_scale = kwargs.get('r0_scale')
        self.xo_strain_reference_bpt = kwargs.get('reference_bpt', 10.5)
        self.xo_strain_lattice_bpt = kwargs.get('lattice_bpt', 32.0 / 3.0)
        self.xo_strain_bin_deg = kwargs.get('bin_deg', 10.0)
        self.xo_strain_max_types = kwargs.get('max_types', 64)
        self.xo_strain_max_site_span = kwargs.get('max_site_span', 1)
        self.xo_strain_allow_unmapped = kwargs.get('allow_unmapped', False)
        self.xo_strain_type_values = {}
        self.xo_strain_type_counts = {}
        self.xo_strain_bond_type_values = {}
        self.xo_strain_bond_type_counts = {}
        self.xo_strain_mapped = 0
        self.xo_strain_unmapped = 0
        self.xo_strain_unmapped_beads = []
        self.xo_strain_spanless = 0
        self.xo_strain_spanless_edges = []


class QuantizationTests(unittest.TestCase):
    def test_half_bin_is_symmetric_in_sign(self):
        # Python's round() is ties-to-even, which sent +5 deg to bin 0 but
        # +15 deg to bin 20 (and -5 to 0 but -15 to -20). The bin a junction
        # lands in must not depend on the parity of the neighbouring bin.
        q = sim_prep._quantize_half_up
        self.assertEqual(q(5.0, 10.0), 10.0)
        self.assertEqual(q(-5.0, 10.0), -10.0)
        self.assertEqual(q(15.0, 10.0), 20.0)
        self.assertEqual(q(-15.0, 10.0), -20.0)

    def test_rounds_toward_the_nearest_bin(self):
        q = sim_prep._quantize_half_up
        self.assertEqual(q(4.9, 10.0), 0.0)
        self.assertEqual(q(-4.9, 10.0), 0.0)
        self.assertEqual(q(11.0, 10.0), 10.0)
        self.assertEqual(q(0.0, 10.0), 0.0)

    def test_type_name_encodes_sign_and_tenths(self):
        sim = FakeSim()
        self.assertEqual(sim_prep._xo_type_for_strain(sim, 12.0),
                         'b-b-cross-dihedral-strain-p0100')
        self.assertEqual(sim_prep._xo_type_for_strain(sim, -23.0),
                         'b-b-cross-dihedral-strain-m0200')

    def test_stored_value_is_the_quantized_strain_in_radians(self):
        sim = FakeSim()
        name = sim_prep._xo_type_for_strain(sim, 21.0)
        self.assertAlmostEqual(sim.xo_strain_type_values[name],
                               math.radians(20.0))

    def test_repeated_strains_reuse_one_type_and_count_up(self):
        sim = FakeSim()
        for _ in range(3):
            sim_prep._xo_type_for_strain(sim, 12.0)
        self.assertEqual(len(sim.xo_strain_type_values), 1)
        self.assertEqual(sum(sim.xo_strain_type_counts.values()), 3)

    def test_type_inventory_is_capped(self):
        # HOOMD allocates a fixed-width coefficient table per dihedral type, so
        # an unbounded inventory faults at init rather than running slowly.
        sim = FakeSim(max_types=4, bin_deg=1.0)
        with self.assertRaises(sim_prep.XOStrainTopologyError) as ctx:
            for strain in range(100):
                sim_prep._xo_type_for_strain(sim, float(strain))
        self.assertIn('more than 4 dihedral types', str(ctx.exception))

    def test_bond_type_stores_quantized_strain_in_degrees(self):
        sim = FakeSim(r0_scale=0.001)
        name = sim_prep._xo_bond_type_for_strain(sim, -23.0)
        self.assertEqual(name, 'b-b-cross-strain-m0200')
        self.assertEqual(sim.xo_strain_bond_type_values[name], -20.0)

    def test_repeated_bond_strains_reuse_one_type_and_count_up(self):
        sim = FakeSim(r0_scale=0.001)
        for _ in range(3):
            sim_prep._xo_bond_type_for_strain(sim, 12.0)
        self.assertEqual(len(sim.xo_strain_bond_type_values), 1)
        self.assertEqual(sum(sim.xo_strain_bond_type_counts.values()), 3)


class ChainDecompositionTests(unittest.TestCase):
    def test_open_path_is_walked_end_to_end(self):
        adjacency = {1: {2}, 2: {1, 3}, 3: {2, 4}, 4: {3}}
        self.assertEqual(sim_prep._xo_strain_chains(adjacency), [[1, 2, 3, 4]])

    def test_decomposition_is_deterministic(self):
        # Neighbours live in sets, so an unsorted walk could pick either
        # direction from a cycle's entry point and silently reverse spans.
        adjacency = {1: {2, 4}, 2: {1, 3}, 3: {2, 4}, 4: {3, 1}}
        first = sim_prep._xo_strain_chains(adjacency)
        for _ in range(25):
            self.assertEqual(sim_prep._xo_strain_chains(adjacency), first)
        self.assertEqual(first, [[1, 2, 3, 4]])

    def test_disjoint_paths_are_separate_chains(self):
        adjacency = {1: {2}, 2: {1}, 7: {8}, 8: {7}}
        self.assertEqual(sim_prep._xo_strain_chains(adjacency), [[1, 2], [7, 8]])

    def test_branch_is_an_error_not_an_arbitrary_choice(self):
        adjacency = {1: {2}, 2: {1, 3, 4}, 3: {2}, 4: {2}}
        with self.assertRaises(sim_prep.XOStrainTopologyError) as ctx:
            sim_prep._xo_strain_chains(adjacency)
        self.assertIn('axis bead 2 has 3 axis neighbours', str(ctx.exception))


class EdgeIdentityTests(unittest.TestCase):
    def test_edge_key_preserves_nucleotide_direction(self):
        scaffold = (
            types.SimpleNamespace(key=(4, 12, 1)),
            types.SimpleNamespace(key=(5, 12, -1)),
        )
        staple = (
            types.SimpleNamespace(key=(4, 12, -1)),
            types.SimpleNamespace(key=(5, 12, 1)),
        )
        self.assertNotEqual(
            sim_prep._xo_strain_edge_key(*scaffold),
            sim_prep._xo_strain_edge_key(*staple),
        )

    def test_edge_key_is_independent_of_traversal_order(self):
        left = types.SimpleNamespace(key=(4, 12, 1))
        right = types.SimpleNamespace(key=(5, 12, -1))
        self.assertEqual(
            sim_prep._xo_strain_edge_key(left, right),
            sim_prep._xo_strain_edge_key(right, left),
        )


class AxisGraphInventoryTests(unittest.TestCase):
    @staticmethod
    def nucleotide(key, bead, oligo, is_dsdna):
        return types.SimpleNamespace(
            key=key,
            vh=key[0],
            idx=key[1],
            oligo=oligo,
            nucleotide_group=types.SimpleNamespace(
                is_dsDNA=lambda: is_dsdna
            ),
            UC3B_sim_particle_ids={'base': bead},
            next_nucleotide=None,
        )

    def test_non_duplex_crossover_is_retained_as_a_spanless_edge(self):
        oligo = object()
        current = self.nucleotide((0, 4, 1), 10, oligo, False)
        nxt = self.nucleotide((1, 4, -1), 20, oligo, True)
        connection = types.SimpleNamespace(
            next_nucleotide=nxt,
            is_near_dsDNA_connection=lambda: False,
            is_far_dsDNA_connection=lambda: False,
            is_crossover=lambda: True,
        )
        current.forward_connection = connection
        null = types.SimpleNamespace(next_nucleotide=current)
        origami = types.SimpleNamespace(
            null_nucleotides_list=[null],
            scaffolds=[],
        )

        adjacency, locus, endpoints, edges = (
            sim_prep._xo_strain_axis_graph(origami)
        )
        edge_key = sim_prep._xo_strain_edge_key(current, nxt)
        self.assertEqual(adjacency, {})
        self.assertEqual(locus, {10: (0, 4), 20: (1, 4)})
        self.assertEqual(endpoints, {})
        self.assertIn(edge_key, edges)
        self.assertFalse(edges[edge_key]['phase_eligible'])


class AxisRunTests(unittest.TestCase):
    def test_virtual_helix_transition_splits_raw_index_domains(self):
        chain = [10, 11, 20, 21]
        bead_locus = {
            10: (4, 7), 11: (4, 8),
            20: (19, 7), 21: (19, 8),
        }
        self.assertEqual(
            sim_prep._xo_strain_axis_runs(chain, bead_locus),
            [[10, 11], [20, 21]],
        )

    def test_each_run_is_oriented_toward_increasing_raw_index(self):
        chain = [10, 11, 12, 20, 21]
        bead_locus = {
            10: (4, 9), 11: (4, 8), 12: (4, 7),
            20: (19, 3), 21: (19, 4),
        }
        self.assertEqual(
            sim_prep._xo_strain_axis_runs(chain, bead_locus),
            [[12, 11, 10], [20, 21]],
        )

    def test_raw_index_seam_splits_a_circular_same_helix_walk(self):
        chain = [10, 11, 12, 13, 14]
        bead_locus = {
            10: (4, 139), 11: (4, 140), 12: (4, 141),
            13: (4, 16), 14: (4, 17),
        }
        self.assertEqual(
            sim_prep._xo_strain_axis_runs(chain, bead_locus),
            [[10, 11, 12], [13, 14]],
        )


class SiteCollapseTests(unittest.TestCase):
    @staticmethod
    def endpoint(edge, family='staple', helix_pair=(0, 1)):
        return {
            'edge_key': (edge,),
            'family': family,
            'helix_pair': helix_pair,
            'partner_bead': -1,
        }

    @staticmethod
    def loci(chain):
        return {bead: (0, position)
                for position, bead in enumerate(chain)}

    def test_adjacent_marks_collapse_to_one_double_crossover_site(self):
        chain = [10, 11, 12, 13, 14, 15]
        endpoints = {
            10: [self.endpoint('a')],
            11: [self.endpoint('b')],
            14: [self.endpoint('c')],
        }
        sites = sim_prep._xo_strain_sites(
            chain, self.loci(chain), endpoints, 1)
        self.assertEqual(
            [site['positions'] for site in sites],
            [(0, 1), (4,)],
        )

    def test_distant_marks_stay_separate_sites(self):
        chain = [10, 11, 12, 13, 14, 15]
        endpoints = {
            10: [self.endpoint('a')],
            13: [self.endpoint('b')],
        }
        sites = sim_prep._xo_strain_sites(
            chain, self.loci(chain), endpoints, 1)
        self.assertEqual(
            [site['positions'] for site in sites],
            [(0,), (3,)],
        )

    def test_grouping_does_not_grow_transitively(self):
        # Comparing against the first mark of the open site stops a long run of
        # crossovers from merging into one giant site.
        chain = [10, 11, 12, 13]
        endpoints = {
            bead: [self.endpoint(str(bead))]
            for bead in chain
        }
        sites = sim_prep._xo_strain_sites(
            chain, self.loci(chain), endpoints, 1)
        self.assertEqual(
            [site['positions'] for site in sites],
            [(0, 1), (2, 3)],
        )

    def test_adjacent_scaffold_and_staple_doubles_are_separate_sites(self):
        chain = [10, 11, 12, 13]
        endpoints = {
            10: [self.endpoint('stap-a', 'staple')],
            11: [self.endpoint('stap-b', 'staple')],
            12: [self.endpoint('scaf-a', 'scaffold')],
            13: [self.endpoint('scaf-b', 'scaffold')],
        }
        sites = sim_prep._xo_strain_sites(
            chain, self.loci(chain), endpoints, 1)
        self.assertEqual(
            [(site['signature'][0], site['positions']) for site in sites],
            [('staple', (0, 1)), ('scaffold', (2, 3))],
        )

    def test_adjacent_crossovers_to_different_partner_helices_stay_separate(self):
        chain = [10, 11]
        endpoints = {
            10: [self.endpoint('a', helix_pair=(0, 1))],
            11: [self.endpoint('b', helix_pair=(0, 2))],
        }
        sites = sim_prep._xo_strain_sites(
            chain, self.loci(chain), endpoints, 1)
        self.assertEqual(
            [site['positions'] for site in sites],
            [(0,), (1,)],
        )

    def test_over_wide_group_is_rejected(self):
        # A double-crossover motif has two marks. Merging three would silently
        # change which spans the strain is measured over.
        chain = [10, 11, 12, 13]
        endpoints = {
            10: [self.endpoint('a')],
            11: [self.endpoint('b')],
            12: [self.endpoint('c')],
        }
        with self.assertRaises(sim_prep.XOStrainTopologyError) as ctx:
            sim_prep._xo_strain_sites(
                chain, self.loci(chain), endpoints, 2)
        self.assertIn('at most 2', str(ctx.exception))


class EdgeStrainTests(unittest.TestCase):
    @staticmethod
    def endpoint(edge, family, helix_pair):
        return {
            'edge_key': edge,
            'family': family,
            'helix_pair': helix_pair,
            'partner_bead': -1,
        }

    def test_family_sites_recombine_for_adjacent_span_physics(self):
        run = list(range(1, 9))
        adjacency = {
            bead: set(
                neighbor for neighbor in (bead - 1, bead + 1)
                if neighbor in run
            )
            for bead in run
        }
        locus = {bead: (0, bead - 1) for bead in run}
        edge_keys = {
            name: ((0, number, 1), (1, number, -1))
            for number, name in enumerate('abcde')
        }
        endpoints = {
            1: [self.endpoint(edge_keys['a'], 'staple', (0, 1))],
            2: [self.endpoint(edge_keys['b'], 'staple', (0, 1))],
            4: [self.endpoint(edge_keys['c'], 'scaffold', (0, 2))],
            5: [self.endpoint(edge_keys['d'], 'scaffold', (0, 2))],
            8: [self.endpoint(edge_keys['e'], 'staple', (0, 3))],
        }
        edges = {
            edge: {'key': edge, 'family': 'staple',
                   'helix_pair': (0, 1), 'beads': (index, 100 + index)}
            for index, edge in enumerate(edge_keys.values(), 1)
        }
        origami = types.SimpleNamespace(UC3B_simulation=FakeSim())
        with mock.patch.object(
                sim_prep, '_xo_strain_axis_graph',
                return_value=(adjacency, locus, endpoints, edges)):
            strain = sim_prep._xo_strain_by_edge(origami)

        per_bp = 360.0 / 10.5 - 360.0 / (32.0 / 3.0)
        self.assertAlmostEqual(strain[edge_keys['a']], 3 * per_bp)
        self.assertAlmostEqual(strain[edge_keys['b']], 3 * per_bp)
        self.assertAlmostEqual(strain[edge_keys['c']], 3.5 * per_bp)
        self.assertAlmostEqual(strain[edge_keys['d']], 3.5 * per_bp)
        self.assertAlmostEqual(strain[edge_keys['e']], 4 * per_bp)

    def test_recognized_edge_without_an_adjacent_span_is_explicit_zero(self):
        edge = ((0, 0, 1), (1, 0, -1))
        graph = (
            {1: {2}, 2: {1}},
            {1: (0, 0), 2: (0, 1)},
            {1: [self.endpoint(edge, 'staple', (0, 1))]},
            {edge: {'key': edge, 'family': 'staple',
                    'helix_pair': (0, 1), 'beads': (1, 99)}},
        )
        sim = FakeSim()
        origami = types.SimpleNamespace(UC3B_simulation=sim)
        with mock.patch.object(
                sim_prep, '_xo_strain_axis_graph', return_value=graph):
            self.assertEqual(sim_prep._xo_strain_by_edge(origami),
                             {edge: 0.0})
        self.assertEqual(sim.xo_strain_spanless, 1)
        self.assertEqual(sim.xo_strain_spanless_edges, [(1, 99)])


class StrainFormulaTests(unittest.TestCase):
    """strain = n_eff*360/reference_bpt - n_raw*360/lattice_bpt."""

    @staticmethod
    def strain(n_eff, n_raw, reference_bpt=10.5, lattice_bpt=32.0 / 3.0):
        return n_eff * 360.0 / reference_bpt - n_raw * 360.0 / lattice_bpt

    def test_unskipped_span_carries_the_lattice_reference_mismatch(self):
        # 10.5 vs 32/3 bp/turn differ by ~0.536 deg per base pair.
        self.assertAlmostEqual(self.strain(21, 21), 21 * (360 / 10.5 - 360 / (32 / 3)),
                               places=9)
        self.assertGreater(self.strain(21, 21), 0.0)

    def test_a_skip_shortens_n_eff_but_not_n_raw(self):
        # A skip removes a bead: one fewer graph step across the same slots.
        # That must push the strain negative relative to the unskipped span.
        self.assertLess(self.strain(20, 21), self.strain(21, 21))
        self.assertAlmostEqual(self.strain(21, 21) - self.strain(20, 21),
                               360.0 / 10.5, places=9)

    def test_matched_references_make_an_unskipped_span_strain_free(self):
        self.assertAlmostEqual(
            self.strain(21, 21, reference_bpt=10.5, lattice_bpt=10.5), 0.0,
            places=9)


class DisabledRuleTests(unittest.TestCase):
    def test_scale_none_generates_no_types(self):
        sim = FakeSim(phi_scale=None, r0_scale=None)
        origami = types.SimpleNamespace(UC3B_simulation=sim,
                                        null_nucleotides_list=[])
        self.assertEqual(sim_prep._xo_strain_by_edge(origami), {})
        self.assertEqual(sim.xo_strain_type_values, {})

    def test_r0_scale_alone_enables_the_classifier(self):
        sim = FakeSim(phi_scale=None, r0_scale=0.0)
        origami = types.SimpleNamespace(UC3B_simulation=sim,
                                        null_nucleotides_list=[])
        self.assertEqual(sim_prep._xo_strain_by_edge(origami), {})
        self.assertEqual(sim.xo_strain_bond_type_values, {})

    def test_non_positive_configuration_is_rejected(self):
        origami = types.SimpleNamespace(UC3B_simulation=FakeSim(bin_deg=0.0),
                                        null_nucleotides_list=[])
        with self.assertRaises(ValueError):
            sim_prep._xo_strain_by_edge(origami)
        origami = types.SimpleNamespace(UC3B_simulation=FakeSim(reference_bpt=0.0),
                                        null_nucleotides_list=[])
        with self.assertRaises(ValueError):
            sim_prep._xo_strain_by_edge(origami)


class UnmappedPolicyTests(unittest.TestCase):
    def test_unmapped_crossovers_are_fatal_by_default(self):
        # Falling back to the shared angle for some junctions produces a model
        # that is a design-dependent blend of two force fields.
        sim = FakeSim()
        sim.xo_strain_unmapped = 2
        sim.xo_strain_unmapped_beads = [(4, 5), (9, 10)]
        with self.assertRaises(sim_prep.XOStrainTopologyError) as ctx:
            sim_prep._report_xo_strain(sim)
        self.assertIn('mixed', str(ctx.exception))

    def test_unmapped_can_be_allowed_explicitly(self):
        sim = FakeSim(allow_unmapped=True)
        sim.xo_strain_unmapped = 2
        sim_prep._report_xo_strain(sim)          # must not raise

    def test_disabled_rule_reports_nothing(self):
        sim_prep._report_xo_strain(
            FakeSim(phi_scale=None, r0_scale=None))


if __name__ == '__main__':
    unittest.main()
