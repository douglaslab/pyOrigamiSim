"""Fixed-width PDB fields must survive structures above 9999 residues."""

import io
import sys
import unittest
from pathlib import Path


SIMULATOR_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIMULATOR_ROOT))

from fileio.origamipdb import (  # noqa: E402
    OrigamiAtom,
    OrigamiPDB,
    hy36decode,
    hy36encode,
)


class Hybrid36EncodeTests(unittest.TestCase):
    def test_decimal_range_is_unchanged(self):
        # Everything that already fit must encode exactly as before, so
        # existing outputs for small designs are byte-identical.
        self.assertEqual(hy36encode(4, 1), "   1")
        self.assertEqual(hy36encode(4, 9999), "9999")
        self.assertEqual(hy36encode(5, 1), "    1")
        self.assertEqual(hy36encode(5, 99999), "99999")

    def test_first_overflow_value_switches_to_base36(self):
        # The exact boundary that corrupted kube_s5_126hb: resSeq 10000
        # previously rendered as five characters and shifted every later field.
        self.assertEqual(hy36encode(4, 10000), "A000")
        self.assertEqual(hy36encode(4, 10001), "A001")
        self.assertEqual(hy36encode(5, 100000), "A0000")

    def test_encoded_width_is_always_the_field_width(self):
        for value in (0, 9999, 10000, 100000, 1000000):
            with self.subTest(value=value):
                self.assertEqual(len(hy36encode(4, value % 1000000)), 4)

    def test_upper_case_range_exhausts_before_lower_case(self):
        # 10000 + 26 * 36**3 - 1 is the last upper-case code point.
        last_upper = 10000 + 26 * 36**3 - 1
        self.assertEqual(hy36encode(4, last_upper), "ZZZZ")
        self.assertEqual(hy36encode(4, last_upper + 1), "a000")

    def test_out_of_range_raises_rather_than_corrupting_columns(self):
        # Silently emitting an over-wide field is what this fix exists to stop.
        with self.assertRaises(ValueError):
            hy36encode(4, 10000 + 2 * 26 * 36**3)

    def test_round_trip(self):
        for width, values in (
                (4, (1, 9999, 10000, 10001, 100000, 1000000)),
                (5, (1, 99999, 100000, 100001, 1000000, 10000000))):
            for value in values:
                with self.subTest(width=width, value=value):
                    self.assertEqual(
                        hy36decode(width, hy36encode(width, value)), value)


class AtomRecordColumnTests(unittest.TestCase):
    """A written record must keep coordinates in columns 31-54."""

    def _record(self, serial, res_seq):
        # Exercise the actual export_uc3b_pdb path: OrigamiPDB.write_atoms()
        # dispatches to OrigamiAtom.write(). The original regression test
        # manually duplicated the dataframe formatter and therefore missed
        # that this production object writer still used raw decimal fields.
        atom = OrigamiAtom()
        atom.serial = serial
        atom.name = "P"
        atom.resName = "DA"
        atom.chainID = "D"
        atom.resSeq = res_seq
        atom.x = -129.062
        atom.y = 61.610
        atom.z = -26.973
        pdb = OrigamiPDB()
        pdb.atoms = [atom]
        output = io.StringIO()
        pdb.write_atoms(output)
        return output.getvalue().rstrip("\n")

    def test_columns_hold_for_residue_below_and_above_the_boundary(self):
        for res_seq in (9999, 10000, 15106):
            with self.subTest(res_seq=res_seq):
                line = self._record(22655, res_seq)
                # Column 27 (index 26) is iCode and must stay blank; it is the
                # column resSeq overflowed into.
                self.assertEqual(line[26], " ")
                self.assertAlmostEqual(float(line[30:38]), -129.062, places=3)
                self.assertAlmostEqual(float(line[38:46]), 61.610, places=3)
                self.assertAlmostEqual(float(line[46:54]), -26.973, places=3)

    def test_production_writer_round_trips_hybrid_fields(self):
        line = self._record(100000, 10000)
        atom = OrigamiAtom()
        atom.read(line)
        self.assertEqual(atom.serial, 100000)
        self.assertEqual(atom.resSeq, 10000)


class ChainLabelCapacityTests(unittest.TestCase):
    """PDB visualization labels must not limit valid simulation topology."""

    def test_labels_cover_the_legacy_two_character_range(self):
        pdb = OrigamiPDB()
        capacity = len(pdb.chain_ids) ** 2
        self.assertEqual(pdb.chainnum_to_ID(0), '00')
        self.assertEqual(pdb.chainnum_to_ID(capacity - 1), 'ZZ')

    def test_labels_roll_over_after_the_pdb_field_is_exhausted(self):
        pdb = OrigamiPDB()
        capacity = len(pdb.chain_ids) ** 2
        self.assertEqual(
            pdb.chainnum_to_ID(capacity), pdb.chainnum_to_ID(0))
        self.assertEqual(
            pdb.chainnum_to_ID(capacity + 17), pdb.chainnum_to_ID(17))

    def test_negative_chain_number_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'non-negative'):
            OrigamiPDB().chainnum_to_ID(-1)


if __name__ == "__main__":
    unittest.main()
