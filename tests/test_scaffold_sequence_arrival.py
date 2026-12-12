"""Prove a supplied scaffold sequence reaches nucleotide objects.

Runs inside the HOOMD-blue 7.2.2 container, which supplies HOOMD and cadnano:

    python -m unittest discover -s tests -p "test_scaffold*.py"
"""
import os
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

DESIGN = os.path.join(REPO, "examples", "kube_s9_16hb.json")


def _loaded_origami(tmpdir):
    """Build an Origami through the same calls origamisim.py makes.

    Mirrors origamisim.py's setup block: readFile, then get_oligos through
    create_connections, which is the point at which null_nucleotides_list and
    pair_nucleotide are populated.
    """
    import cadnano
    from cadnano.document import Document
    from origamimodels.origami import Origami

    app = cadnano.app()
    doc = app.document = Document()
    doc.readFile(DESIGN)

    origami = Origami()
    origami.part = doc.activePart()
    origami.set_output_directory(DESIGN, tmpdir)
    origami.get_oligos()
    origami.set_circularize(True)
    origami.get_scaffolds()
    origami.circularize_scaffolds()
    origami.read_oligos()
    origami.create_nucleotide_groups()
    origami.count_skips_inserts()
    origami.incorporate_skips()
    origami.incorporate_inserts()
    origami.create_connections()
    return origami


class ScaffoldSequenceArrivalTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.mkdtemp(prefix="seqarrival-")

    def test_default_behaviour_is_unchanged_placeholder(self):
        origami = _loaded_origami(self._tmp)
        origami.set_nucleotide_sequences()
        report = origami.sequence_arrival_report()
        self.assertTrue(report["placeholder_only"])
        self.assertLessEqual(report["distinct_bases_assigned"], 2)
        self.assertEqual(report["scaffold_length_supplied"], 0)
        self.assertEqual(report["scaffold_nucleotides_assigned"], 0)

    def test_supplied_sequence_reaches_nucleotide_objects(self):
        origami = _loaded_origami(self._tmp)
        seq = "ACGT" * 2000
        origami.set_nucleotide_sequences(scaffold_sequence=seq)
        report = origami.sequence_arrival_report()
        self.assertFalse(report["placeholder_only"])
        self.assertEqual(report["scaffold_length_supplied"], len(seq))
        self.assertGreater(report["scaffold_nucleotides_assigned"], 0)
        # The gate: all four bases present on real objects, which cannot happen
        # if the sequence was parsed but never applied.
        self.assertEqual(report["distinct_bases_assigned"], 4)

    def test_bases_are_readable_off_the_nucleotides_themselves(self):
        """Independent of the report, walk the objects and confirm G and C exist."""
        origami = _loaded_origami(self._tmp)
        origami.set_nucleotide_sequences(scaffold_sequence="ACGT" * 2000)
        seen = set()
        for previous in origami.null_nucleotides_list:
            while previous.next_nucleotide:
                current = previous.next_nucleotide
                seen.add(current.name)
                previous = current
        # The placeholder path can only ever produce DA and DT.
        self.assertIn("DG", seen)
        self.assertIn("DC", seen)

    def test_non_acgt_sequence_is_rejected(self):
        origami = _loaded_origami(self._tmp)
        with self.assertRaises(ValueError):
            origami.set_nucleotide_sequences(scaffold_sequence="ACGTN")

    def test_report_before_assignment_raises(self):
        origami = _loaded_origami(self._tmp)
        with self.assertRaises(RuntimeError):
            origami.sequence_arrival_report()


if __name__ == "__main__":
    unittest.main()
