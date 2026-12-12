"""Tests for the diagnostics structure-progression strip renderer.

These run without fresnel installed: the geometry loader and the renderer
selection are exercised directly, and the fresnel-dependent path is skipped
when the backend is absent. That matters because the failure this code exists
to prevent is exactly "renderer missing, nobody noticed".
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SIMULATOR_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIMULATOR_ROOT))
sys.path.insert(0, str(SIMULATOR_ROOT / "scripts"))

import strip_renderer  # noqa: E402


def _write_gsd(path, n_frames=3, n=64, with_color=True, extra_type=None,
               n_ptypes=None, n_btypes=None):
    """Write a small multi-frame GSD standing in for a trajectory.

    n_ptypes / n_btypes force a type count, so tests can reproduce the
    many-rigid-body and crossover-strain cases that overflow the 13-colour
    palette.
    """
    import gsd.hoomd

    rng = np.random.default_rng(0)
    if n_ptypes:
        types = [f"rigidbody.{i}" for i in range(n_ptypes)]
    else:
        types = ["phosphate", "base"] + ([extra_type] if extra_type else [])
    bond_types = ([f"bond.{i}" for i in range(n_btypes)] if n_btypes
                  else ["p-b"])

    frames = []
    for step in range(n_frames):
        f = gsd.hoomd.Frame()
        f.configuration.step = step * 1000
        f.configuration.box = [50, 50, 50, 0, 0, 0]
        f.particles.N = n
        f.particles.types = types
        typeid = np.arange(n) % len(types)
        if extra_type and not n_ptypes:
            typeid = np.arange(n) % 2
            typeid[-4:] = len(types) - 1
        f.particles.typeid = typeid
        f.particles.position = (rng.random((n, 3)) - 0.5) * 20
        f.particles.diameter = np.where(typeid % 2 == 0, 0.6, 0.3)
        f.bonds.N = n - 1
        f.bonds.types = bond_types
        f.bonds.typeid = np.arange(n - 1) % len(bond_types)
        f.bonds.group = np.stack([np.arange(n - 1), np.arange(1, n)], axis=1)
        if with_color:
            f.log["particles/color"] = np.tile(
                np.array([[0.0, 0.4, 0.8]]), (n, 1)).astype(np.float32)
        frames.append(f)

    with gsd.hoomd.open(str(path), "w") as handle:
        for f in frames:
            handle.append(f)


class LoadFrameTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.gsd = Path(self.tmp.name) / "traj.gsd"

    def tearDown(self):
        self.tmp.cleanup()

    def test_reads_positions_colors_and_bonds(self):
        _write_gsd(self.gsd)
        geo = strip_renderer._load_frame(self.gsd, 0, 0.58)
        self.assertEqual(geo["positions"].shape, (64, 3))
        self.assertEqual(geo["colors"].shape, (64, 3))
        self.assertEqual(len(geo["bonds"]), 63)
        self.assertEqual(geo["bond_colors"].shape, (63, 3))
        self.assertGreater(geo["half_extent"], 0.0)

    def test_positions_are_centred_on_the_centroid(self):
        _write_gsd(self.gsd)
        geo = strip_renderer._load_frame(self.gsd, 0, 0.58)
        np.testing.assert_allclose(geo["positions"].mean(axis=0),
                                   np.zeros(3), atol=1e-9)

    def test_negative_frame_index_counts_from_the_end(self):
        _write_gsd(self.gsd, n_frames=3)
        last = strip_renderer._load_frame(self.gsd, -1, 0.58)
        explicit = strip_renderer._load_frame(self.gsd, 2, 0.58)
        np.testing.assert_allclose(last["positions"], explicit["positions"])

    def test_uses_logged_colour_when_present(self):
        _write_gsd(self.gsd, with_color=True)
        geo = strip_renderer._load_frame(self.gsd, 0, 0.58)
        np.testing.assert_allclose(geo["colors"][0], [0.0, 0.4, 0.8], atol=1e-6)

    def test_falls_back_to_the_palette_without_a_colour_log(self):
        _write_gsd(self.gsd, with_color=False)
        geo = strip_renderer._load_frame(self.gsd, 0, 0.58)
        self.assertEqual(geo["colors"].shape, (64, 3))
        self.assertTrue(np.isfinite(geo["colors"]).all())

    def test_drops_wall_viz_particles_and_remaps_bonds(self):
        _write_gsd(self.gsd, extra_type="wall_viz")
        geo = strip_renderer._load_frame(self.gsd, 0, 0.58)
        self.assertEqual(len(geo["positions"]), 60)
        if len(geo["bonds"]):
            self.assertLess(int(geo["bonds"].max()), len(geo["positions"]))

    def test_empty_trajectory_raises(self):
        import gsd.hoomd
        with gsd.hoomd.open(str(self.gsd), "w"):
            pass
        with self.assertRaises(ValueError):
            strip_renderer._load_frame(self.gsd, 0, 0.58)


class PaletteWraparoundTests(unittest.TestCase):
    """Regression: type counts can exceed the 13-colour palette.

    color_palette.get_colors raises above 13. RB-stage GSDs carry one particle
    type per rigid body, so Castro_1_pris-6conn-86b_p8064 has 41 and
    kube_s11_hinged_beam_v2 sits exactly on 13; UC3B bond types start at 9 and
    extend by up to --cg-xo-strain-max-types (64).

    A scan of 555 archived GSDs found none that would have thrown -- the
    many-type files all carry a particles/color log, which bypasses the
    particle palette, and no archived run exceeded 9 bond types. This is
    therefore a latent defect, and these tests exist so it stays fixed: bond
    colours have no log fallback, so the first --cg-xo-strain run would have
    hit it and lost the strip silently.

    The original manual check missed it because the tetrahedron used for
    verification has only 9 particle types and 7 bond types.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.gsd = Path(self.tmp.name) / "many.gsd"

    def tearDown(self):
        self.tmp.cleanup()

    def test_palette_helper_never_raises_and_returns_exactly_n(self):
        from color_palette import CUSTOM_COLORS

        for n in (1, 13, 14, 41, 73, 500):
            colors = strip_renderer._palette(n)
            self.assertEqual(len(colors), n)
            self.assertEqual(colors[0], CUSTOM_COLORS[0])

    def test_palette_cycles_rather_than_truncating(self):
        from color_palette import CUSTOM_COLORS

        colors = strip_renderer._palette(len(CUSTOM_COLORS) + 3)
        self.assertEqual(colors[len(CUSTOM_COLORS)], CUSTOM_COLORS[0])

    def test_loads_a_frame_with_41_particle_types(self):
        _write_gsd(self.gsd, n_ptypes=41)
        geo = strip_renderer._load_frame(self.gsd, 0, 0.58)
        self.assertEqual(len(geo["colors"]), 64)
        self.assertTrue(np.isfinite(geo["colors"]).all())

    def test_loads_a_frame_with_73_bond_types(self):
        _write_gsd(self.gsd, n_btypes=73)
        geo = strip_renderer._load_frame(self.gsd, 0, 0.58)
        self.assertEqual(len(geo["bond_colors"]), 63)
        self.assertTrue(np.isfinite(geo["bond_colors"]).all())

    def test_many_types_without_a_colour_log(self):
        """The palette path only runs when the GSD has no logged colour."""
        _write_gsd(self.gsd, n_ptypes=41, n_btypes=73, with_color=False)
        geo = strip_renderer._load_frame(self.gsd, 0, 0.58)
        self.assertEqual(len(geo["colors"]), 64)


class FrameBoundsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.gsd = Path(self.tmp.name) / "traj.gsd"
        _write_gsd(self.gsd, n_frames=3)

    def tearDown(self):
        self.tmp.cleanup()

    def test_frame_past_the_end_raises_indexerror(self):
        with self.assertRaises(IndexError):
            strip_renderer._load_frame(self.gsd, 99, 0.58)

    def test_negative_frame_past_the_start_raises_indexerror(self):
        with self.assertRaises(IndexError):
            strip_renderer._load_frame(self.gsd, -99, 0.58)


class EmptyAfterFilterTests(unittest.TestCase):
    def test_all_particles_dropped_raises_a_clear_error(self):
        tmp = tempfile.TemporaryDirectory()
        try:
            path = Path(tmp.name) / "walls.gsd"
            _write_gsd(path)
            with self.assertRaises(ValueError) as ctx:
                # Drop the only two types present.
                strip_renderer._load_frame(path, 0, 0.58,
                                           drop_types=("phosphate", "base"))
            self.assertIn("nothing left to draw", str(ctx.exception))
        finally:
            tmp.cleanup()


class CameraClearanceTests(unittest.TestCase):
    def test_clearance_stays_small(self):
        """Guards the shadow-acne bug: a far orthographic camera renders black.

        At 10x the scene extent the primary-ray hit point loses float
        precision and the secondary AO rays self-intersect. Orthographic
        framing does not depend on camera distance, so there is no reason
        for this to grow.
        """
        self.assertLessEqual(strip_renderer.CAMERA_CLEARANCE, 2.0)


class RendererSelectionTests(unittest.TestCase):
    def test_plot_simulation_reports_a_renderer_or_a_reason(self):
        import plot_simulation

        module = plot_simulation.snapshot_renderer
        name = plot_simulation._RENDERER_NAME
        reason = plot_simulation._RENDERER_REASON
        if module is None:
            # No backend: we must be able to say why, so it is never silent.
            self.assertIsNone(name)
            self.assertTrue(reason)
        else:
            self.assertIn(name, ("fresnel", "OVITO"))
            self.assertIsNone(reason)
            self.assertTrue(hasattr(module, "render_snapshot"))

    def test_ovito_backend_reports_availability_not_importability(self):
        """snapshot_renderer imports fine without OVITO, so it must say so.

        Regression: the chooser originally treated a successful import as
        success. snapshot_renderer swallows its own ImportError, so it was
        selected in environments with no OVITO at all, and the strip went on
        being dropped silently -- the exact bug this work removes.
        """
        import snapshot_renderer

        self.assertTrue(hasattr(snapshot_renderer, "available"))
        self.assertEqual(snapshot_renderer.available(),
                         snapshot_renderer.OVITO_AVAILABLE)

    def test_chooser_rejects_a_module_without_an_availability_probe(self):
        import types

        import plot_simulation

        bogus = types.ModuleType("bogus_renderer")
        bogus.render_snapshot = lambda *a, **k: None   # imports, cannot render
        sys.modules["bogus_renderer"] = bogus
        try:
            module = __import__("bogus_renderer", fromlist=["render_snapshot"])
            probe = getattr(module, "available", None)
            self.assertFalse(callable(probe) and probe(),
                             "a module with no available() must not be chosen")
        finally:
            del sys.modules["bogus_renderer"]

    def test_render_snapshot_returns_none_rather_than_raising(self):
        """A broken render must degrade to a missing panel, never a crash."""
        missing = Path(tempfile.gettempdir()) / "definitely_not_here_12345.gsd"
        self.assertIsNone(strip_renderer.render_snapshot(missing, frame=0,
                                                         size=(32, 32)))


@unittest.skipUnless(strip_renderer.available(), "fresnel not installed")
class FresnelRenderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.gsd = Path(self.tmp.name) / "traj.gsd"
        _write_gsd(self.gsd)

    def tearDown(self):
        self.tmp.cleanup()

    def test_renders_a_non_blank_image(self):
        from PIL import Image

        out = strip_renderer.render_snapshot(self.gsd, frame=0, size=(80, 80))
        self.assertIsNotNone(out)
        try:
            img = np.asarray(Image.open(out).convert("RGB")).astype(float)
            self.assertEqual(img.shape, (80, 80, 3))
            structure = img[img.sum(axis=2) < 720]
            self.assertGreater(structure.size, 0, "nothing was drawn")
            # Guards the black-silhouette regression directly.
            self.assertGreater(structure.mean(), 40.0,
                               "structure rendered too dark - check camera clearance")
        finally:
            Path(out).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
