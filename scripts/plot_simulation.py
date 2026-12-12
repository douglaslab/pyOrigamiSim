#!/usr/bin/env python3
"""
Plot simulation diagnostics from pyOrigamiSim output.

Reads tab-delimited .log files, _custom.csv files, and optionally
per-particle energy data from GSD trajectories.

Usage:
    python scripts/plot_simulation.py <output_dir>
    python scripts/plot_simulation.py <output_dir> --no-energy
"""

import argparse
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from pathlib import Path
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)

def _import_renderer():
    """Pick a snapshot renderer: fresnel first, OVITO second, else none.

    Returns (module, name, reason_unavailable). fresnel is preferred because
    it is BSD-3 and ~50 MB against OVITO's ~893 MB, and because it reads GSD
    through the pinned ``gsd`` package rather than its own importer.
    """
    reasons = []
    for modname, label in (("strip_renderer", "fresnel"),
                           ("snapshot_renderer", "OVITO")):
        for candidate in (f"scripts.{modname}", modname):
            try:
                module = __import__(candidate, fromlist=["render_snapshot"])
            except ImportError as exc:
                reasons.append(f"{candidate}: {exc}")
                continue
            # Importability is not availability. snapshot_renderer imports
            # cleanly with OVITO absent, so a chooser that only tries to
            # import would select it and then render nothing at all. Require
            # an explicit available() and treat its absence as unavailable.
            probe = getattr(module, "available", None)
            try:
                ok = callable(probe) and probe()
            except Exception as exc:
                # A probe that touches a device could raise. Losing the strip
                # is acceptable; making plot_simulation unimportable is not.
                reasons.append(f"{candidate}: available() raised {exc!r}")
                break
            if ok:
                return module, label, None
            reasons.append(f"{candidate}: imported but backend unavailable")
            break
    return None, None, "; ".join(reasons)


snapshot_renderer, _RENDERER_NAME, _RENDERER_REASON = _import_renderer()

if snapshot_renderer is None:
    # This used to be silent. A missing renderer dropped the structure
    # progression strip from every figure with no warning, which is how
    # 26,316 archived diagnostics figures ended up without it.
    logger.warning(
        "No snapshot renderer available - the structure progression strip "
        "will be omitted. Install fresnel (conda-forge) to restore it. "
        "Tried: %s", _RENDERER_REASON)

try:
    from scripts.color_palette import get_colors, HEX_COLORS
except ImportError:
    try:
        from color_palette import get_colors, HEX_COLORS
    except ImportError:
        # Fallback if color_palette not found
        HEX_COLORS = ['#0066cc', '#b8056c', '#03b6a2', '#f74308', '#f7931e',
                       '#aaaa00', '#57bb00', '#007200', '#1700de', '#7300de',
                       '#333333', '#888888', '#cc0000']

        def get_colors(n):
            return [tuple(int(c.lstrip('#')[i:i+2], 16) / 255.0 for i in (0, 2, 4))
                    for c in HEX_COLORS[:n]]


def read_log_file(log_file):
    """Read HOOMD tab-delimited log file and return data as dict of numpy arrays."""
    if not os.path.exists(log_file):
        return None

    data = {}
    with open(log_file, 'r') as f:
        header = f.readline().strip().split('\t')
        # Deduplicate column names (HOOMD logs can have duplicate 'timestep')
        seen = {}
        unique_header = []
        for col in header:
            if col in seen:
                seen[col] += 1
                unique_header.append(f'{col}_{seen[col]}')
            else:
                seen[col] = 0
                unique_header.append(col)
        for col in unique_header:
            data[col] = []

        for line in f:
            values = line.strip().split('\t')
            if len(values) != len(unique_header):
                continue
            for col, val in zip(unique_header, values):
                try:
                    data[col].append(float(val))
                except ValueError:
                    data[col].append(val)

    for key in data:
        try:
            data[key] = np.array(data[key])
        except Exception:
            pass

    return data


def read_csv_file(csv_file):
    """Read custom CSV log file and return data as dict of numpy arrays."""
    if not os.path.exists(csv_file):
        return None

    data = {}
    with open(csv_file, 'r') as f:
        header = f.readline().strip().split(',')
        for col in header:
            data[col] = []

        for line in f:
            values = line.strip().split(',')
            if len(values) != len(header):
                continue
            for col, val in zip(header, values):
                try:
                    data[col].append(float(val))
                except ValueError:
                    data[col].append(val)

    for key in data:
        try:
            data[key] = np.array(data[key])
        except Exception:
            pass

    return data


def read_gsd_energy(gsd_file):
    """Read per-particle net_energy from GSD trajectory, grouped by type.

    Returns dict of {type_name: [total_energy_per_frame]} or None if not available.
    """
    try:
        import gsd.hoomd
    except ImportError:
        return None

    if not os.path.exists(gsd_file):
        return None

    try:
        traj = gsd.hoomd.open(str(gsd_file), 'r')
    except Exception:
        return None

    if len(traj) == 0:
        return None

    # Check first frame for net_energy data
    frame0 = traj[0]
    if not hasattr(frame0, 'log') or frame0.log is None:
        return None
    log_keys = list(frame0.log.keys()) if frame0.log else []
    if 'particles/net_energy' not in log_keys:
        return None

    type_names = list(frame0.particles.types)
    energy_by_type = {name: [] for name in type_names}
    timesteps = []

    for frame in traj:
        try:
            net_energy = frame.log['particles/net_energy']
            typeids = frame.particles.typeid
            timesteps.append(frame.configuration.step)

            for ti, name in enumerate(type_names):
                mask = typeids == ti
                if np.any(mask):
                    energy_by_type[name].append(float(np.sum(net_energy[mask])))
                else:
                    energy_by_type[name].append(0.0)
        except Exception:
            break

    # Convert to arrays
    for name in energy_by_type:
        energy_by_type[name] = np.array(energy_by_type[name])

    return {'timesteps': np.array(timesteps), 'energy_by_type': energy_by_type}


def _render_trajectory_thumbnails(gsd_file, n_thumbs=7, size=100):
    """Render evenly-spaced thumbnail snapshots from a GSD trajectory.

    Returns list of (frame_index, timestep, rgba_array) or empty list on failure.
    """
    if snapshot_renderer is None:
        return []

    try:
        import gsd.hoomd
        traj = gsd.hoomd.open(str(gsd_file), 'r')
    except Exception:
        return []

    n_frames = len(traj)
    if n_frames == 0:
        return []

    # Pick evenly-spaced frame indices (always include first and last)
    if n_frames <= n_thumbs:
        indices = list(range(n_frames))
    else:
        indices = [int(round(i)) for i in np.linspace(0, n_frames - 1, n_thumbs)]
        indices = sorted(set(indices))

    results = []
    for idx in indices:
        step = traj[idx].configuration.step
        try:
            img_path = snapshot_renderer.render_snapshot(
                Path(gsd_file), frame=idx,
                size=(size, size), particle_radius=0.58,
                background_color=(1.0, 1.0, 1.0), alpha=True)
            if img_path is None:
                continue
            from PIL import Image
            img = Image.open(img_path)
            if img.mode != 'RGBA':
                img = img.convert('RGBA')
            rgba = np.array(img)
            img_path.unlink()
            results.append((idx, step, rgba))
        except Exception as e:
            logger.debug(f"Thumbnail render failed for frame {idx}: {e}")
            continue

    return results


def _add_thumbnails_to_axis(ax, thumbnails, timesteps):
    """Place thumbnail images evenly across the top of an axis.

    Args:
        ax: matplotlib axis (the thumbnail strip panel)
        thumbnails: list of (frame_idx, timestep, rgba_array)
        timesteps: full timestep array from the data (for axis limits)
    """
    if not thumbnails:
        ax.text(0.5, 0.5, 'No snapshot renders available',
                ha='center', va='center', transform=ax.transAxes, fontsize=8, alpha=0.5)
        ax.set_yticks([])
        return

    # Use axes fraction for x so thumbnails are always evenly spaced
    n = len(thumbnails)
    x_fracs = np.linspace(0.06, 0.94, n)

    for (frame_idx, step, rgba), xf in zip(thumbnails, x_fracs):
        imagebox = OffsetImage(rgba, zoom=0.7)
        ab = AnnotationBbox(imagebox, (xf, 0.55),
                            xycoords='axes fraction',
                            frameon=True,
                            bboxprops=dict(edgecolor='#cccccc', linewidth=0.5),
                            pad=0.1)
        ax.add_artist(ab)

        # Label with timestep below thumbnail
        ax.annotate(f't={int(step)}', (xf, 0.02),
                    xycoords='axes fraction',
                    ha='center', va='bottom', fontsize=6, alpha=0.6)

    ax.set_yticks([])
    ax.set_title('Structure Progression', fontsize=10)


def _plot_phase_timeline(ax, timesteps, phases):
    """Plot colored phase bands on the timeline."""
    if not phases:
        ax.set_ylabel('Phase')
        ax.set_yticks([])
        return

    unique_phases = []
    for p in phases:
        if p not in unique_phases:
            unique_phases.append(p)

    # Assign colors
    n_phases = len(unique_phases)
    if n_phases <= len(HEX_COLORS):
        phase_colors = {p: HEX_COLORS[i] for i, p in enumerate(unique_phases)}
    else:
        cmap = plt.cm.get_cmap('tab20', n_phases)
        phase_colors = {p: cmap(i) for i, p in enumerate(unique_phases)}

    # Draw colored bands
    prev_phase = phases[0]
    start_idx = 0
    for i in range(1, len(phases)):
        if phases[i] != prev_phase or i == len(phases) - 1:
            end_idx = i if phases[i] != prev_phase else i + 1
            ax.axvspan(timesteps[start_idx], timesteps[min(end_idx, len(timesteps) - 1)],
                       alpha=0.3, color=phase_colors[prev_phase])
            start_idx = i
            prev_phase = phases[i]

    # Legend
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=phase_colors[p], alpha=0.3, label=p) for p in unique_phases]
    ax.legend(handles=handles, loc='upper right', fontsize=7, ncol=min(4, n_phases))
    ax.set_ylabel('Phase')
    ax.set_yticks([])
    ax.set_title('Simulation Phases', fontsize=10)


class SimulationPlotter:
    """Plot simulation diagnostics from pyOrigamiSim output files."""

    def __init__(self, output_dir, plot_energy=True):
        self.output_dir = Path(output_dir)
        self.plot_energy = plot_energy

    def discover_files(self, stage):
        """Discover log/csv/gsd files for a given stage (RB or UC3B).

        Searches both the new subdirectory layout and legacy flat layout.
        """
        files = {}

        # Search directories: new layout subdirs + root for legacy
        analysis_dirs = [self.output_dir / '6_analysis', self.output_dir]
        log_dirs = [self.output_dir / '2_logs', self.output_dir]
        gsd_dirs = [self.output_dir / '4_gsd', self.output_dir]

        for search_dir in analysis_dirs:
            if not search_dir.is_dir():
                continue
            for f in search_dir.glob(f'*_{stage}_custom.csv'):
                files.setdefault('csv', f)

        for search_dir in log_dirs:
            if not search_dir.is_dir():
                continue
            for f in search_dir.glob(f'*_{stage}.log'):
                files.setdefault('log', f)

        # GSD: prefer phase-numbered files, fall back to legacy
        phase_pattern = {'RB': '*_phase_0.gsd', 'UC3B': '*_phase_1.gsd'}
        legacy_phase_pattern = {'RB': '*_phase_0_RB.gsd', 'UC3B': '*_phase_1_CG.gsd'}
        legacy_pattern = f'*_{stage}.gsd'

        for search_dir in gsd_dirs:
            if not search_dir.is_dir():
                continue
            if stage in phase_pattern:
                for f in search_dir.glob(phase_pattern[stage]):
                    files.setdefault('gsd', f)
            if stage in legacy_phase_pattern:
                for f in search_dir.glob(legacy_phase_pattern[stage]):
                    files.setdefault('gsd', f)
            for f in search_dir.glob(legacy_pattern):
                files.setdefault('gsd', f)

        return files

    def plot_stage(self, stage, save_path=None):
        """Generate a multi-panel plot for one simulation stage."""
        files = self.discover_files(stage)

        csv_data = read_csv_file(str(files['csv'])) if 'csv' in files else None
        log_data = read_log_file(str(files['log'])) if 'log' in files else None
        gsd_energy = None
        if self.plot_energy and 'gsd' in files:
            gsd_energy = read_gsd_energy(str(files['gsd']))

        if csv_data is None and log_data is None:
            print(f"  No data found for stage {stage}, skipping.")
            return

        # Determine timestep array (prefer CSV, fall back to log)
        if csv_data and 'timestep' in csv_data and len(csv_data['timestep']) > 0:
            ts = csv_data['timestep']
        elif log_data and 'timestep' in log_data and len(log_data['timestep']) > 0:
            ts = log_data['timestep']
        else:
            print(f"  No timestep column found for stage {stage}, skipping.")
            return

        if len(ts) == 0:
            print(f"  Empty data for stage {stage}, skipping.")
            return

        # Render trajectory thumbnails (do this early, before building panels)
        thumbnails = []
        if snapshot_renderer is not None and 'gsd' in files:
            thumbnails = _render_trajectory_thumbnails(str(files['gsd']))

        # Helper: check CSV column has data
        def csv_has(col):
            return csv_data and col in csv_data and len(csv_data[col]) > 0

        def log_has(col):
            return log_data and col in log_data and len(log_data[col]) > 0

        # Build panel list
        panels = []

        # 0. Thumbnail strip (structure progression)
        if thumbnails:
            panels.append(('thumbnails', 1.8))

        # 1. Phase timeline
        if csv_has('phase'):
            panels.append(('phase', 0.8))

        # 2. RMSD convergence
        if csv_has('rmsd'):
            panels.append(('rmsd', 1.5))

        # 3. Spring constants (k)
        k_cols = [c for c in (csv_data or {}) if c.endswith('_k') and csv_has(c)]
        if k_cols:
            panels.append(('spring_k', 1.5))

        # 4. Equilibrium distances (r0)
        r0_cols = [c for c in (csv_data or {}) if c.endswith('_r0') and csv_has(c)]
        if r0_cols:
            panels.append(('spring_r0', 1.5))

        # 5. Sphere radius + box size
        has_sphere = csv_has('sphere_radius')
        has_box = log_has('lx')
        if has_sphere or has_box:
            panels.append(('sphere_box', 1.5))

        # 6. Force parameters
        force_cols = [c for c in (csv_data or {}) if c in ('gauss_epsilon', 'lj_epsilon') and csv_has(c)]
        if force_cols:
            panels.append(('force_params', 1.5))

        # 7. Min interbody distance
        if csv_has('min_interbody_distance'):
            panels.append(('min_dist', 1.5))

        # 8. Energy by particle type
        if gsd_energy is not None:
            panels.append(('energy_by_type', 2.5))

        if not panels:
            print(f"  No plottable data for stage {stage}.")
            return

        heights = [h for _, h in panels]
        fig, axes = plt.subplots(len(panels), 1, figsize=(16, sum(heights)),
                                 sharex=True,
                                 gridspec_kw={'height_ratios': heights})
        if len(panels) == 1:
            axes = [axes]

        fig.suptitle(f'{stage} Simulation — {self.output_dir.name}', fontsize=13, y=0.995)

        for ax, (panel_type, _) in zip(axes, panels):
            if panel_type == 'thumbnails':
                _add_thumbnails_to_axis(ax, thumbnails, ts)

            elif panel_type == 'phase':
                phases = list(csv_data['phase'])
                _plot_phase_timeline(ax, ts, phases)

            elif panel_type == 'rmsd':
                rmsd = csv_data['rmsd']
                ax.plot(ts, rmsd, color='#0066cc', linewidth=1.2)
                ax.set_ylabel('RMSD')
                ax.set_yscale('log')
                ax.set_title('RMSD Convergence', fontsize=10)
                ax.grid(True, alpha=0.3, which='both')

            elif panel_type == 'spring_k':
                colors = get_colors(len(k_cols))
                for i, col in enumerate(k_cols):
                    ax.plot(ts, csv_data[col], color=colors[i], linewidth=1.2, label=col)
                ax.set_ylabel('k')
                ax.set_title('Spring Constants (k)', fontsize=10)
                ax.legend(fontsize=7, loc='upper right')
                ax.grid(True, alpha=0.3)

            elif panel_type == 'spring_r0':
                colors = get_colors(len(r0_cols))
                for i, col in enumerate(r0_cols):
                    ax.plot(ts, csv_data[col], color=colors[i], linewidth=1.2, label=col)
                ax.set_ylabel('r0')
                ax.set_title('Equilibrium Distances (r0)', fontsize=10)
                ax.legend(fontsize=7, loc='upper right')
                ax.grid(True, alpha=0.3)

            elif panel_type == 'sphere_box':
                lines_plotted = []
                if has_sphere:
                    ln, = ax.plot(ts, csv_data['sphere_radius'],
                                  color='#0066cc', linewidth=1.2, label='sphere_radius')
                    lines_plotted.append(ln)
                if has_box:
                    # Box may have different timestep array
                    log_ts = log_data['timestep']
                    ln, = ax.plot(log_ts, log_data['lx'],
                                  color='#f74308', linewidth=1.2, label='box lx')
                    lines_plotted.append(ln)
                ax.set_ylabel('Size')
                ax.set_title('Sphere Radius / Box Size', fontsize=10)
                if lines_plotted:
                    ax.legend(fontsize=7, loc='upper right')
                ax.grid(True, alpha=0.3)

            elif panel_type == 'force_params':
                colors_fp = get_colors(len(force_cols))
                for i, col in enumerate(force_cols):
                    ax.plot(ts, csv_data[col], color=colors_fp[i], linewidth=1.2, label=col)
                ax.set_ylabel('Epsilon')
                ax.set_title('Force Parameters', fontsize=10)
                ax.legend(fontsize=7, loc='upper right')
                ax.grid(True, alpha=0.3)

            elif panel_type == 'min_dist':
                ax.plot(ts, csv_data['min_interbody_distance'],
                        color='#007200', linewidth=1.2)
                ax.set_ylabel('Distance')
                ax.set_title('Min Interbody Distance', fontsize=10)
                ax.grid(True, alpha=0.3)

            elif panel_type == 'energy_by_type':
                e_ts = gsd_energy['timesteps']
                ebt = gsd_energy['energy_by_type']
                type_names = list(ebt.keys())
                colors_e = get_colors(min(len(type_names), len(HEX_COLORS)))
                for i, name in enumerate(type_names):
                    color = colors_e[i] if i < len(colors_e) else '#333333'
                    ax.plot(e_ts, ebt[name], color=color, linewidth=1.0,
                            label=name, alpha=0.8)
                ax.set_ylabel('Total Energy')
                ax.set_title('Energy by Particle Type (from GSD)', fontsize=10)
                ax.legend(fontsize=7, loc='upper right', ncol=3)
                ax.grid(True, alpha=0.3)

        axes[-1].set_xlabel('Timestep')

        plt.tight_layout()

        if save_path is None:
            analysis_dir = self.output_dir / '6_analysis'
            if analysis_dir.is_dir():
                save_path = analysis_dir / f'{stage}_diagnostics.png'
            else:
                save_path = self.output_dir / f'{stage}_diagnostics.png'
        fig.savefig(str(save_path), dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved {save_path}")

    def plot_all(self):
        """Auto-discover and plot all stages."""
        plotted = False
        for stage in ('RB', 'UC3B'):
            files = self.discover_files(stage)
            if files:
                print(f"Plotting {stage} stage...")
                self.plot_stage(stage)
                plotted = True

        if not plotted:
            print(f"No simulation data found in {self.output_dir}")
            sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description='Plot pyOrigamiSim simulation diagnostics')
    parser.add_argument('output_dir', type=Path,
                        help='Simulation output directory')
    parser.add_argument('--no-energy', action='store_true',
                        help='Skip per-particle energy plots from GSD')
    parser.add_argument('--stage', choices=['RB', 'UC3B'],
                        help='Plot only this stage')

    args = parser.parse_args()

    if not args.output_dir.is_dir():
        print(f"Error: {args.output_dir} is not a directory")
        sys.exit(1)

    plotter = SimulationPlotter(args.output_dir, plot_energy=not args.no_energy)

    if args.stage:
        plotter.plot_stage(args.stage)
    else:
        plotter.plot_all()


if __name__ == '__main__':
    main()
