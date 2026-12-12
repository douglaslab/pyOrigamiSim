#!/usr/bin/env python3
"""Render particle snapshots from GSD files using fresnel.

Drop-in replacement for ``snapshot_renderer.render_snapshot``. Produces the
"ao" style: fully lit spheres with ray-traced ambient occlusion and no
outlines, which reads as depth at thumbnail size without the high-frequency
specular speckle that survives downsampling badly.

Why fresnel rather than OVITO:

* it is BSD-3 and about 50 MB, where OVITO is ABI-bound to PySide6 and costs
  roughly 893 MB (its ``qt_compat`` imports ``shiboken6`` unconditionally, so
  the PyQt6 already in the image cannot substitute);
* it comes from the Glotzer group, the same lab as HOOMD-blue, so its Sphere
  and Cylinder primitives map one-to-one onto a GSD frame;
* it reads trajectories through the ``gsd`` package already pinned in
  requirements.txt rather than its own importer, so it cannot be wrong about
  a GSD schema version.

Ambient occlusion costs about 0.8 s for a whole seven-frame strip at 100 px
on CPU, so no GPU is required for the diagnostics figure.
"""

import logging
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

try:
    from .color_palette import CUSTOM_COLORS, get_colors
except ImportError:  # when run as a script
    from color_palette import CUSTOM_COLORS, get_colors


def _palette(n):
    """Return n colors, cycling the shared palette rather than raising past it.

    color_palette.get_colors raises ValueError above len(CUSTOM_COLORS) (13),
    and both type counts here can exceed that:

    * RB-stage GSDs carry one particle type per rigid body -- sim_prep builds
      particle_types as rigid_body_types + [phosphate, base, dummy] -- so
      Castro_1_pris-6conn-86b_p8064 has 41 and kube_s11_hinged_beam_v2 sits
      exactly on the boundary at 13.
    * UC3B bond types start at 9 and extend by xo_strain_bond_type_values,
      which --cg-xo-strain-max-types allows up to 64.

    A scan of 555 archived GSDs found none that would have thrown: the
    high-particle-type files all carry a particles/color log, which bypasses
    the particle palette, and no archived run exceeded 9 bond types. So this
    is a latent defect rather than an observed breakage. It would fire on the
    first --cg-xo-strain run (bond colours have no log fallback and always use
    the palette) or on any many-type GSD written without the colour log, and
    render_snapshot would swallow the ValueError and silently drop the strip
    -- reintroducing the exact failure this module exists to remove.
    """
    n = max(int(n), 1)
    base = get_colors(min(n, len(CUSTOM_COLORS)))
    return [base[i % len(base)] for i in range(n)]

logger = logging.getLogger(__name__)

try:
    import fresnel
    FRESNEL_AVAILABLE = True
    UNAVAILABLE_REASON = None
except ImportError as exc:  # pragma: no cover - depends on environment
    FRESNEL_AVAILABLE = False
    UNAVAILABLE_REASON = str(exc)

# Camera clearance in multiples of the scene half-extent. Keep this SMALL.
# Orthographic framing does not depend on camera distance, and backing the
# camera off costs real accuracy: at 10x the extent the primary-ray hit point
# loses float precision, the secondary ambient-occlusion rays self-intersect,
# and the frame renders as a black silhouette. Measured on a tetrahedron RB
# trajectory, mean structure brightness (0-255) at 10x vs 1x extent:
#     frame:   0     2     5     7     9    12    14
#     10x:   125.6 102.7  98.0  99.1  17.5  99.9 100.1
#      1x:   145.4 127.7 117.4 122.6 122.5 122.7 123.1
CAMERA_CLEARANCE = 1.0

# Padding around the fitted structure, matching the previous renderer's
# `vp.fov * 1.2`.
FIT_PADDING = 1.2

PATHTRACE_SAMPLES = 64
LIGHT_SAMPLES = 16


def available() -> bool:
    """True when fresnel can be imported in this interpreter."""
    return FRESNEL_AVAILABLE


def _load_frame(gsd_file, frame, particle_radius, drop_types=("wall_viz",)):
    """Read one GSD frame into positions, colors and bonds."""
    import gsd.hoomd

    with gsd.hoomd.open(str(gsd_file), "r") as traj:
        n_frames = len(traj)
        if n_frames == 0:
            raise ValueError(f"empty trajectory: {gsd_file}")
        resolved = n_frames + frame if frame < 0 else frame
        if not 0 <= resolved < n_frames:
            raise IndexError(
                f"frame {frame} out of range for {n_frames}-frame "
                f"trajectory {gsd_file}")
        f = traj[resolved]

        pos = np.asarray(f.particles.position, dtype=np.float64)
        typeid = np.asarray(f.particles.typeid)
        types = list(f.particles.types)

        colors = None
        if f.log and "particles/color" in f.log:
            logged = np.asarray(f.log["particles/color"], dtype=np.float64)
            if logged.ndim == 2 and logged.shape[1] >= 3:
                colors = logged[:, :3]
        if colors is None:
            palette = np.array(_palette(len(types)))
            colors = palette[typeid % len(palette)]

        images = np.asarray(f.particles.image)
        if images.shape == pos.shape and np.count_nonzero(images):
            lx, ly, lz, xy, xz, yz = map(float, f.configuration.box)
            a = np.array([lx, 0.0, 0.0])
            b = np.array([xy * ly, ly, 0.0])
            c = np.array([xz * lz, yz * lz, lz])
            pos = pos + images[:, :1] * a + images[:, 1:2] * b + images[:, 2:] * c

        bonds = np.zeros((0, 2), dtype=np.int64)
        bond_colors = np.zeros((0, 3))
        if f.bonds is not None and f.bonds.N:
            bonds = np.asarray(f.bonds.group, dtype=np.int64)
            palette = np.array(_palette(len(f.bonds.types)))
            bond_colors = palette[np.asarray(f.bonds.typeid) % len(palette)]

    keep = np.ones(len(pos), dtype=bool)
    for name in drop_types:
        if name in types:
            keep &= typeid != types.index(name)
    if not keep.all():
        remap = -np.ones(len(pos), dtype=np.int64)
        remap[keep] = np.arange(int(keep.sum()))
        pos, colors = pos[keep], colors[keep]
        if len(bonds):
            ok = keep[bonds[:, 0]] & keep[bonds[:, 1]]
            bonds, bond_colors = remap[bonds[ok]], bond_colors[ok]

    if len(pos) == 0:
        raise ValueError(
            f"nothing left to draw in {gsd_file} frame {frame} after dropping "
            f"{', '.join(drop_types)}")

    centered = pos - pos.mean(axis=0)
    half = float(np.abs(centered[:, :2]).max() + particle_radius) * FIT_PADDING
    return {
        "positions": centered,
        "colors": np.clip(colors, 0.0, 1.0),
        "bonds": bonds,
        "bond_colors": np.clip(bond_colors, 0.0, 1.0),
        "half_extent": max(half, 1e-6),
    }


def render_snapshot(gsd_file: Path,
                    frame: int = -1,
                    size: Tuple[int, int] = (128, 128),
                    particle_radius: float = 0.58,
                    bond_radius: float = 0.5,
                    background_color: Tuple[float, float, float] = (1.0, 1.0, 1.0),
                    alpha: bool = True) -> Optional[Path]:
    """Render one GSD frame to a temporary PNG.

    Returns the path to the image, or None if fresnel is unavailable or the
    render fails.

    This accepts the arguments plot_simulation passes, so the two backends are
    interchangeable for that caller. It is NOT a full superset of
    snapshot_renderer.render_snapshot: that one also takes camera_dir,
    camera_pos, show_box and zoom_to_fit, which have no meaning here (the
    camera is fixed orthographic and always fits), and this one adds
    bond_radius. Do not pass the OVITO-only arguments through the chooser.
    """
    if not FRESNEL_AVAILABLE:
        logger.error("fresnel not available (%s); cannot render snapshot",
                     UNAVAILABLE_REASON)
        return None

    try:
        geo = _load_frame(gsd_file, frame, particle_radius)
        pos = geo["positions"]
        half = geo["half_extent"]

        scene = fresnel.Scene()
        scene.background_color = background_color
        scene.background_alpha = 0.0 if alpha else 1.0
        scene.lights = fresnel.light.lightbox()

        material = fresnel.material.Material(primitive_color_mix=1.0,
                                             roughness=0.55, specular=0.35,
                                             solid=0.0)

        spheres = fresnel.geometry.Sphere(scene, N=len(pos), radius=particle_radius)
        spheres.position[:] = pos
        spheres.color[:] = fresnel.color.linear(geo["colors"])
        spheres.material = material

        bonds = geo["bonds"]
        if len(bonds):
            cylinders = fresnel.geometry.Cylinder(scene, N=len(bonds),
                                                  radius=bond_radius)
            cylinders.points[:, 0, :] = pos[bonds[:, 0]]
            cylinders.points[:, 1, :] = pos[bonds[:, 1]]
            linear = fresnel.color.linear(geo["bond_colors"])
            cylinders.color[:, 0, :] = linear
            cylinders.color[:, 1, :] = linear
            cylinders.material = material

        scene.camera = fresnel.camera.Orthographic(
            position=(0.0, 0.0, float(pos[:, 2].max()) + CAMERA_CLEARANCE * half),
            look_at=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0), height=2.0 * half)

        image = fresnel.pathtrace(scene, w=size[0], h=size[1],
                                  samples=PATHTRACE_SAMPLES,
                                  light_samples=LIGHT_SAMPLES)

        import PIL.Image
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            output_path = Path(tmp.name)
        try:
            PIL.Image.fromarray(image[:], mode="RGBA").save(output_path)
        except Exception:
            # The caller only unlinks paths it receives, so a failed save
            # would otherwise strand a zero-byte file per frame.
            output_path.unlink(missing_ok=True)
            raise
        return output_path

    except Exception as exc:
        logger.error("Failed to render snapshot from %s: %s", gsd_file, exc)
        return None
