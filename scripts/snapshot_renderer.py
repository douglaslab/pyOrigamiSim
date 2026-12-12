#!/usr/bin/env python3
"""Utility for rendering particle snapshots from GSD files using OVITO."""

import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Dict
import logging
import tempfile
from PIL import Image
try:
    from .color_palette import get_colors
except ImportError:
    # When run as a script
    from color_palette import get_colors

try:
    from ovito.io import import_file
    from ovito.modifiers import *
    from ovito.data import *
    from ovito.pipeline import *
    from ovito.vis import *
    from ovito.qt_compat import QtCore
    OVITO_AVAILABLE = True
except ImportError:
    OVITO_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("OVITO not available. Snapshot rendering will be disabled.")

logger = logging.getLogger(__name__)


def available() -> bool:
    """True when OVITO can actually be used.

    This module imports cleanly whether or not OVITO is installed -- the
    ImportError is caught above so callers can degrade gracefully. That means
    importability is NOT evidence the backend works, and a renderer chooser
    that only tries to import would pick this module and then silently render
    nothing. plot_simulation._import_renderer calls this instead.
    """
    return OVITO_AVAILABLE


def render_snapshot(gsd_file: Path,
                   frame: int = -1,
                   size: Tuple[int, int] = (128, 128),
                   camera_dir: Optional[Tuple[float, float, float]] = None,
                   camera_pos: Optional[Tuple[float, float, float]] = None,
                   particle_radius: float = 0.58,
                   show_box: bool = False,
                   zoom_to_fit: bool = True,
                   background_color: Tuple[float, float, float] = (1.0, 1.0, 1.0),
                   alpha: bool = True) -> Optional[Path]:
    """Render a snapshot from a GSD file using OVITO.
    
    Args:
        gsd_file: Path to GSD file
        frame: Frame index to render (-1 for last frame)
        size: Output image size in pixels (width, height)
        camera_dir: Camera direction vector (default: diagonal view)
        camera_pos: Camera position (default: auto-calculated)
        particle_radius: Radius for particle visualization
        show_box: Whether to show the simulation box
        zoom_to_fit: Whether to zoom to fit particles
        background_color: RGB background color (0-1 range)
        alpha: Whether to render with transparent background
        
    Returns:
        Path to rendered image file or None if rendering failed
    """
    if not OVITO_AVAILABLE:
        logger.error("OVITO not available. Cannot render snapshot.")
        return None
        
    try:
        # Import the GSD file
        pipeline = import_file(str(gsd_file))
        
        # Jump to the desired frame
        if frame < 0:
            # Get total number of frames
            pipeline.compute()
            total_frames = pipeline.source.num_frames
            frame = total_frames + frame
        
        # First add a modifier to find and filter wall_viz particles
        def filter_wall_viz(frame: int, data: DataCollection):
            """Find and mark wall_viz particles for deletion."""
            if hasattr(data.particles_, 'particle_types_'):
                # Get particle type names
                particle_type_names = []
                num_types = len(data.particles_.particle_types_.type_list)
                
                for i in range(num_types):
                    type_obj = data.particles_.particle_types_.type_by_id_(i)
                    particle_type_names.append(type_obj.name)
                
                logger.debug(f"Particle types in system: {particle_type_names}")
                
                # Find the type ID for wall_viz
                wall_viz_type_id = None
                for i, type_name in enumerate(particle_type_names):
                    if type_name == 'wall_viz':
                        wall_viz_type_id = i
                        break
                
                if wall_viz_type_id is not None:
                    logger.debug(f"Found wall_viz particles (type {wall_viz_type_id})")
                    # Create selection based on particle type
                    selection = data.particles_.create_property('Selection')
                    selection[:] = 0  # Initialize all to 0
                    particle_types = data.particles_.particle_types_
                    for i in range(data.particles_.count):
                        if particle_types[i] == wall_viz_type_id:
                            selection[i] = 1
                else:
                    logger.debug("No wall_viz particles found in this snapshot")
        
        # Add the custom modifier
        pipeline.modifiers.append(filter_wall_viz)
        
        # Add delete selected modifier to remove marked particles
        pipeline.modifiers.append(DeleteSelectedModifier())
        
        # Now compute the final data with wall_viz particles removed
        data = pipeline.compute(frame)
        data.particles.vis.radius = particle_radius
        data.cell.vis.enabled = show_box
        
        # If we have bonds, configure them with tab10 colors matching matplotlib plots
        if hasattr(data.particles, 'bonds'):
            data.particles.bonds.vis.enabled = True
            data.particles.bonds.vis.width = 1.0  # Thicker bonds for better visibility
            data.particles.bonds.vis.coloring_mode = BondsVis.ColoringMode.ByBondType
        
        # Center particles on their centroid so the camera always frames them
        def center_particles(frame: int, data: DataCollection):
            positions = data.particles_.positions_
            centroid = np.mean(positions, axis=0)
            positions[:] -= centroid
        pipeline.modifiers.append(center_particles)

        # Map GSD log color property to OVITO's built-in Color property
        def set_particle_colors(frame: int, data: DataCollection):
            if 'color' in data.particles:
                colors = np.asarray(data.particles['color'])
                data.particles_.create_property('Color', data=colors)
        pipeline.modifiers.append(set_particle_colors)

        # Create a modifier function to set bond colors using tab10 colormap
        def set_bond_colors(frame: int, data: DataCollection):
            """Set bond type colors to match matplotlib tab10 colormap."""
            if hasattr(data.particles_, 'bonds_') and hasattr(data.particles_.bonds_, 'bond_types_'):
                bond_types = data.particles_.bonds_.bond_types_
                if bond_types is not None:
                    # Get the number of bond types
                    num_types = len(bond_types.type_list)
                    
                    # Get colors from centralized palette
                    colors = get_colors(num_types)
                    
                    # Set color for each bond type
                    for i in range(num_types):
                        try:
                            bond_type = bond_types.type_by_id_(i)
                            # Set RGB color (excluding alpha)
                            bond_type.color = colors[i][:3]
                        except Exception:
                            # Bond type ID might not be sequential
                            pass
                    
                    # Also handle bond types by name if they exist
                    for i, type_name in enumerate(bond_types.type_list):
                        try:
                            bond_type = bond_types.type_by_name_(type_name)
                            bond_type.color = colors[i][:3]
                        except Exception:
                            pass
        
        # Add the color modifier to the pipeline
        pipeline.modifiers.append(set_bond_colors)
        
        # Add pipeline to scene
        pipeline.add_to_scene()
        
        # Set up viewport
        vp = Viewport(type=Viewport.Type.Top)
        
        vp.fov = np.radians(35)  # Field of view in radians
        
        # Create temporary file for output
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
            output_path = Path(tmp.name)
        
        try:
            from ovito.vis import AnariRenderer
            renderer = AnariRenderer()
        except ImportError:
            renderer = TachyonRenderer()

        # Use OVITO's zoom_all function to automatically frame the particles
        vp.zoom_all()
        
        # Add some padding to prevent clipping (zoom out slightly)
        # The smaller the fov_scale, the more zoomed out
        vp.fov = vp.fov * 1.2  # 20% more field of view for padding
        
        # Render the image
        vp.render_image(
            filename=str(output_path),
            size=size,
            background=background_color,
            renderer=renderer,
            alpha=alpha,
            frame=frame
        )
        
        # Clean up
        pipeline.remove_from_scene()
        
        return output_path
        
    except Exception as e:
        logger.error(f"Failed to render snapshot from {gsd_file}: {e}")
        return None




def get_phase_snapshots(simulation_dir: Path,
                       protocol_name: str = '') -> Dict[str, Path]:
    """Find GSD files for each simulation stage in pyOrigamiSim output.

    Searches both the new subdirectory layout (3_snapshots/, 4_gsd/) and
    the legacy flat layout for backwards compatibility.

    Args:
        simulation_dir: Directory containing simulation output
        protocol_name: Unused (kept for API compatibility)

    Returns:
        Dictionary mapping phase names to GSD file paths
    """
    snapshots = {}

    sim_dir = Path(simulation_dir)

    # Directories to search: new layout subdirs + root for legacy
    snapshot_dirs = [sim_dir / '3_snapshots', sim_dir]
    gsd_dirs = [sim_dir / '4_gsd', sim_dir]

    # RB stage snapshot files
    for search_dir in snapshot_dirs:
        if not search_dir.is_dir():
            continue
        for gsd_file in sorted(search_dir.glob('*_RB_init.gsd')):
            snapshots.setdefault('RB_init', gsd_file)
        for gsd_file in sorted(search_dir.glob('*_RB_final.gsd')):
            snapshots.setdefault('RB_final', gsd_file)

    # Trajectory files (phase-numbered or legacy)
    for search_dir in gsd_dirs:
        if not search_dir.is_dir():
            continue
        for gsd_file in sorted(search_dir.glob('*_phase_0.gsd')):
            snapshots.setdefault('RB_trajectory', gsd_file)
        for gsd_file in sorted(search_dir.glob('*_phase_0_RB.gsd')):
            snapshots.setdefault('RB_trajectory', gsd_file)
        for gsd_file in sorted(search_dir.glob('*_RB.gsd')):
            snapshots.setdefault('RB_trajectory', gsd_file)

    # UC3B stage files
    for search_dir in snapshot_dirs:
        if not search_dir.is_dir():
            continue
        for gsd_file in sorted(search_dir.glob('*_UC3B_init.gsd')):
            snapshots.setdefault('UC3B_init', gsd_file)

    for search_dir in gsd_dirs:
        if not search_dir.is_dir():
            continue
        for gsd_file in sorted(search_dir.glob('*_phase_1.gsd')):
            snapshots.setdefault('UC3B_trajectory', gsd_file)
        for gsd_file in sorted(search_dir.glob('*_phase_1_CG.gsd')):
            snapshots.setdefault('UC3B_trajectory', gsd_file)
        for gsd_file in sorted(search_dir.glob('*_UC3B.gsd')):
            snapshots.setdefault('UC3B_trajectory', gsd_file)
        for gsd_file in sorted(search_dir.glob('*_phase_2.gsd')):
            snapshots.setdefault('UC3B_langevin', gsd_file)
        for gsd_file in sorted(search_dir.glob('*_phase_2_CG_lgvn.gsd')):
            snapshots.setdefault('UC3B_langevin', gsd_file)

    return snapshots


def create_thumbnail(gsd_file: Path,
                    frame: int = -1,
                    size: Tuple[int, int] = (100, 100)) -> Optional[np.ndarray]:
    """Create a thumbnail image from a GSD snapshot using OVITO.
    
    Args:
        gsd_file: Path to GSD file
        frame: Frame index (-1 for last)
        size: Thumbnail size in pixels
        
    Returns:
        RGBA image array or None if rendering failed
    """
    if not OVITO_AVAILABLE:
        logger.error("OVITO not available. Cannot create thumbnail.")
        return None
        
    # Render the snapshot with transparent background
    rendered_path = render_snapshot(
        gsd_file, 
        frame=frame,
        size=size,
        particle_radius=0.8,  # Smaller radius for thumbnails
        background_color=(0.0, 0.0, 0.0),  # Black background for better alpha channel
        alpha=True
    )
    
    if rendered_path is None:
        return None
    
    try:
        # Load the rendered image
        img = Image.open(rendered_path)
        
        # Convert to RGBA if needed
        if img.mode != 'RGBA':
            img = img.convert('RGBA')
        
        # Convert to numpy array
        img_array = np.array(img)
        
        # Clean up temporary file
        rendered_path.unlink()
        
        return img_array
        
    except Exception as e:
        logger.error(f"Failed to load rendered thumbnail: {e}")
        if rendered_path.exists():
            rendered_path.unlink()
        return None


if __name__ == "__main__":
    # Test rendering with OVITO
    import argparse
    
    parser = argparse.ArgumentParser(description='Render GSD snapshot using OVITO')
    parser.add_argument('gsd_file', type=Path, help='Path to GSD file')
    parser.add_argument('-f', '--frame', type=int, default=-1, 
                       help='Frame to render (-1 for last)')
    parser.add_argument('-o', '--output', type=Path, 
                       help='Output image file (default: snapshot.png)')
    parser.add_argument('--size', type=int, nargs=2, default=[800, 600],
                       help='Image size in pixels (width height)')
    parser.add_argument('--radius', type=float, default=0.58,
                       help='Particle radius')
    parser.add_argument('--show-box', action='store_true',
                       help='Show simulation box')
    parser.add_argument('--bg', type=float, nargs=3, default=[1.0, 1.0, 1.0],
                       help='Background color (R G B, 0-1 range)')
    parser.add_argument('--no-alpha', action='store_true',
                       help='Disable transparent background')
    
    args = parser.parse_args()
    
    if not OVITO_AVAILABLE:
        print("Error: OVITO is not installed. Please install it with:")
        print("  pip install ovito")
        exit(1)
    
    # Create render
    output_path = render_snapshot(
        args.gsd_file, 
        frame=args.frame,
        size=tuple(args.size),
        particle_radius=args.radius,
        show_box=args.show_box,
        background_color=tuple(args.bg),
        alpha=not args.no_alpha
    )
    
    if output_path:
        # If output file specified, move to that location
        if args.output:
            import shutil
            shutil.move(str(output_path), str(args.output))
            print(f"Saved render to {args.output}")
        else:
            print(f"Saved render to {output_path}")
    else:
        print("Rendering failed!")