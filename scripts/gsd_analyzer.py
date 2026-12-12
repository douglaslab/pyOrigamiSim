#!/usr/bin/env python3
"""
Comprehensive GSD file analyzer with comparison capabilities.
Provides detailed statistics on particles, bonds, frames, and metadata.
"""

import argparse
import gsd.hoomd
import numpy as np
from collections import defaultdict, Counter
from pathlib import Path
import json
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box


class GSDAnalyzer:
    def __init__(self, filepath):
        self.filepath = Path(filepath)
        self.trajectory = gsd.hoomd.open(str(filepath), 'r')
        self.frame0 = self.trajectory[0]
        
    def analyze(self):
        """Perform comprehensive analysis of the GSD file."""
        results = {
            'file_info': self._analyze_file_info(),
            'frames': self._analyze_frames(),
            'particles': self._analyze_particles(),
            'bonds': self._analyze_bonds(),
            'box': self._analyze_box(),
            'metadata': self._analyze_metadata(),
            'rigid_bodies': self._analyze_rigid_bodies(),
            'trajectory': self._analyze_trajectory()
        }
        return results
    
    def _analyze_file_info(self):
        """Basic file information."""
        return {
            'path': str(self.filepath),
            'name': self.filepath.name,
            'size_mb': self.filepath.stat().st_size / (1024 * 1024),
            'num_frames': len(self.trajectory)
        }
    
    def _analyze_frames(self):
        """Analyze frame-level information."""
        frames_info = []
        for i, frame in enumerate(self.trajectory):
            if i > 10 and i % max(1, len(self.trajectory) // 10) != 0:
                continue  # Sample frames for large trajectories
                
            info = {
                'frame': i,
                'timestep': frame.configuration.step,
                'num_particles': len(frame.particles.position) if frame.particles.N > 0 else 0,
                'num_bonds': len(frame.bonds.group) if hasattr(frame.bonds, 'group') and frame.bonds.N > 0 else 0
            }
            
            # Check for logged data
            if hasattr(frame, 'log'):
                info['has_log'] = frame.log is not None
            
            frames_info.append(info)
            
        return frames_info
    
    def _analyze_particles(self):
        """Detailed particle analysis from first frame."""
        frame = self.frame0
        
        if frame.particles.N == 0:
            return {'total': 0, 'types': {}, 'type_stats': {}, 'properties': {}}
        
        # Count particles by type
        type_counts = Counter()
        if frame.particles.typeid is not None:
            for tid in frame.particles.typeid:
                type_name = frame.particles.types[tid]
                type_counts[type_name] += 1
        
        # Analyze positions
        positions = frame.particles.position
        pos_stats = {
            'mean': np.mean(positions, axis=0).tolist(),
            'std': np.std(positions, axis=0).tolist(),
            'min': np.min(positions, axis=0).tolist(),
            'max': np.max(positions, axis=0).tolist()
        }
        
        # Check for all available particle properties
        properties = {}
        
        # Standard properties
        if hasattr(frame.particles, 'typeid') and frame.particles.typeid is not None:
            properties['typeid'] = True
        if hasattr(frame.particles, 'mass') and frame.particles.mass is not None:
            properties['mass'] = True
        if hasattr(frame.particles, 'charge') and frame.particles.charge is not None:
            properties['charge'] = True
        if hasattr(frame.particles, 'diameter') and frame.particles.diameter is not None:
            properties['diameter'] = True
        if hasattr(frame.particles, 'orientation') and frame.particles.orientation is not None:
            properties['orientation'] = True
        if hasattr(frame.particles, 'velocity') and frame.particles.velocity is not None:
            properties['velocity'] = True
        if hasattr(frame.particles, 'image') and frame.particles.image is not None:
            properties['image'] = True
            
        # Rigid body properties
        if hasattr(frame.particles, 'body') and frame.particles.body is not None:
            properties['body'] = True
            # Analyze body tags
            body_tags = frame.particles.body
            rigid_bodies = defaultdict(list)
            free_particles = 0
            
            for i, body_tag in enumerate(body_tags):
                if body_tag == -1:
                    free_particles += 1
                else:
                    rigid_bodies[body_tag].append(i)
            
            properties['body_analysis'] = {
                'num_rigid_bodies': len(rigid_bodies),
                'free_particles': free_particles,
                'rigid_body_sizes': [len(particles) for particles in rigid_bodies.values()]
            }
            
        if hasattr(frame.particles, 'moment_inertia') and frame.particles.moment_inertia is not None:
            properties['moment_inertia'] = True
        
        # Analyze by type
        type_stats = {}
        for ptype in type_counts:
            mask = [frame.particles.types[tid] == ptype for tid in frame.particles.typeid]
            type_positions = positions[mask]
            
            type_stat = {
                'count': len(type_positions),
                'mean_pos': np.mean(type_positions, axis=0).tolist(),
                'std_pos': np.std(type_positions, axis=0).tolist()
            }
            
            # Check for special properties
            if frame.particles.body is not None:
                type_bodies = frame.particles.body[mask]
                unique_bodies = set(b for b in type_bodies if b >= 0)
                type_stat['num_rigid_bodies'] = len(unique_bodies)
                type_stat['free_particles'] = np.sum(type_bodies < 0)
            
            type_stats[ptype] = type_stat
        
        return {
            'total': frame.particles.N,
            'types': dict(type_counts),
            'type_list': list(frame.particles.types),
            'position_stats': pos_stats,
            'type_stats': type_stats,
            'properties': properties
        }
    
    def _analyze_bonds(self):
        """Detailed bond analysis."""
        frame = self.frame0
        
        # Get all registered bond types
        registered_types = []
        if hasattr(frame.bonds, 'types') and frame.bonds.types is not None:
            registered_types = list(frame.bonds.types)
        
        if not hasattr(frame.bonds, 'N') or frame.bonds.N == 0:
            return {
                'total': 0, 
                'types': {}, 
                'type_stats': {},
                'registered_types': registered_types,
                'type_list': registered_types
            }
        
        # Count bonds by type
        type_counts = Counter()
        bond_lengths = defaultdict(list)
        
        if frame.bonds.typeid is not None:
            positions = frame.particles.position
            
            for i, (a, b) in enumerate(frame.bonds.group):
                type_id = frame.bonds.typeid[i]
                type_name = frame.bonds.types[type_id]
                type_counts[type_name] += 1
                
                # Calculate bond length
                if a < len(positions) and b < len(positions):
                    length = np.linalg.norm(positions[a] - positions[b])
                    bond_lengths[type_name].append(length)
        
        # Calculate statistics for each bond type
        type_stats = {}
        for btype, lengths in bond_lengths.items():
            if lengths:
                type_stats[btype] = {
                    'count': len(lengths),
                    'mean_length': np.mean(lengths),
                    'std_length': np.std(lengths),
                    'min_length': np.min(lengths),
                    'max_length': np.max(lengths)
                }
        
        return {
            'total': frame.bonds.N,
            'types': dict(type_counts),
            'registered_types': registered_types,
            'type_list': registered_types,
            'type_stats': type_stats
        }
    
    def _analyze_box(self):
        """Box dimensions analysis."""
        frame = self.frame0
        
        if frame.configuration.box is None:
            return {}
        
        box = frame.configuration.box
        return {
            'dimensions': box[:3].tolist(),
            'tilt_factors': box[3:].tolist(),
            'volume': np.prod(box[:3]),
            'is_periodic': True  # GSD always assumes periodic
        }
    
    def _analyze_metadata(self):
        """Extract any logged metadata."""
        metadata = {}
        
        # Check first frame for logged data
        if hasattr(self.frame0, 'log'):
            try:
                log_data = self.frame0.log
                if log_data is not None:
                    metadata['frame0_log'] = dict(log_data)
            except Exception:
                pass
        
        # Check for custom attributes
        frame = self.frame0
        custom_attrs = []
        for attr in dir(frame):
            if not attr.startswith('_') and attr not in ['configuration', 'particles', 'bonds', 'angles', 'dihedrals', 'impropers', 'constraints', 'pairs']:
                try:
                    value = getattr(frame, attr)
                    if value is not None:
                        custom_attrs.append(attr)
                except Exception:
                    pass
        
        if custom_attrs:
            metadata['custom_attributes'] = custom_attrs
        
        return metadata
    
    def _analyze_rigid_bodies(self):
        """Detailed rigid body analysis."""
        frame = self.frame0
        
        if not hasattr(frame.particles, 'body') or frame.particles.body is None:
            return {'has_rigid_bodies': False}
        
        # Basic rigid body info
        body_tags = frame.particles.body
        rigid_bodies = defaultdict(list)
        free_particles = []
        
        for i, body_tag in enumerate(body_tags):
            if body_tag == -1:
                free_particles.append(i)
            else:
                rigid_bodies[body_tag].append(i)
        
        # Analyze each rigid body
        rb_info = {}
        positions = frame.particles.position
        
        for rb_id, particle_indices in rigid_bodies.items():
            # Find center particle (where body_tag == particle_index)
            center_idx = None
            for idx in particle_indices:
                if body_tags[idx] == idx:
                    center_idx = idx
                    break
            
            if center_idx is None:
                continue
                
            # Get center of mass
            rb_positions = positions[particle_indices]
            com = np.mean(rb_positions, axis=0)
            
            # Calculate extent
            distances_from_com = np.linalg.norm(rb_positions - com, axis=1)
            
            rb_data = {
                'center_particle': center_idx,
                'num_particles': len(particle_indices),
                'center_of_mass': com.tolist(),
                'max_extent': float(np.max(distances_from_com)),
                'mean_extent': float(np.mean(distances_from_com))
            }
            
            # Check for orientation and angular momentum
            if hasattr(frame.particles, 'orientation') and frame.particles.orientation is not None:
                rb_data['orientation'] = frame.particles.orientation[center_idx].tolist()
            
            if hasattr(frame.particles, 'angmom') and frame.particles.angmom is not None:
                rb_data['angular_momentum'] = frame.particles.angmom[center_idx].tolist()
                
            if hasattr(frame.particles, 'moment_inertia') and frame.particles.moment_inertia is not None:
                rb_data['moment_inertia'] = frame.particles.moment_inertia[center_idx].tolist()
            
            rb_info[str(rb_id)] = rb_data
        
        return {
            'has_rigid_bodies': True,
            'num_rigid_bodies': len(rigid_bodies),
            'num_free_particles': len(free_particles),
            'rigid_body_details': rb_info,
            'size_distribution': [len(particles) for particles in rigid_bodies.values()]
        }
    
    def _analyze_trajectory(self):
        """Analyze trajectory evolution (energy, rotation, etc.)."""
        if len(self.trajectory) < 2:
            return {'single_frame': True}
        
        # Sample frames throughout trajectory
        num_frames = len(self.trajectory)
        sample_indices = []
        
        # Always include first and last
        sample_indices.append(0)
        
        # Add intermediate frames (up to 20 samples)
        if num_frames > 2:
            step = max(1, num_frames // 20)
            sample_indices.extend(range(step, num_frames - 1, step))
        
        sample_indices.append(num_frames - 1)
        sample_indices = sorted(set(sample_indices))
        
        trajectory_data = []
        
        for idx in sample_indices:
            frame = self.trajectory[idx]
            frame_data = {
                'frame': idx,
                'timestep': frame.configuration.step
            }
            
            # Check for energy data in log
            if hasattr(frame, 'log') and frame.log is not None:
                try:
                    log_dict = dict(frame.log)
                    if 'md/compute/ThermodynamicQuantities/potential_energy' in log_dict:
                        frame_data['potential_energy'] = log_dict['md/compute/ThermodynamicQuantities/potential_energy']
                    if 'md/compute/ThermodynamicQuantities/kinetic_energy' in log_dict:
                        frame_data['kinetic_energy'] = log_dict['md/compute/ThermodynamicQuantities/kinetic_energy']
                except Exception:
                    pass
            
            # Analyze rigid body rotation
            if hasattr(frame.particles, 'body') and frame.particles.body is not None:
                if hasattr(frame.particles, 'orientation') and frame.particles.orientation is not None:
                    # Find rigid body centers
                    body_tags = frame.particles.body
                    rb_orientations = []
                    
                    for i, body_tag in enumerate(body_tags):
                        if body_tag == i:  # This is a rigid body center
                            orientation = frame.particles.orientation[i]
                            # Convert quaternion to angle (simplified - just check if it's not identity)
                            if not np.allclose(orientation, [1.0, 0.0, 0.0, 0.0]):
                                rb_orientations.append(orientation.tolist())
                    
                    if rb_orientations:
                        frame_data['rotating_rigid_bodies'] = len(rb_orientations)
                        frame_data['sample_orientations'] = rb_orientations[:5]  # First 5
            
            # Check velocities
            if hasattr(frame.particles, 'velocity') and frame.particles.velocity is not None:
                velocities = frame.particles.velocity
                speed = np.linalg.norm(velocities, axis=1)
                frame_data['mean_speed'] = float(np.mean(speed))
                frame_data['max_speed'] = float(np.max(speed))
            
            trajectory_data.append(frame_data)
        
        # Analyze changes
        analysis = {
            'single_frame': False,
            'num_frames': num_frames,
            'sampled_frames': len(sample_indices),
            'frame_data': trajectory_data
        }
        
        # Check for energy conservation (NVE) or drift
        if len(trajectory_data) > 1:
            energies = [(f.get('potential_energy', 0), f.get('kinetic_energy', 0)) 
                       for f in trajectory_data if 'potential_energy' in f]
            
            if energies:
                pe_values = [e[0] for e in energies]
                ke_values = [e[1] for e in energies]
                total_values = [e[0] + e[1] for e in energies]
                
                analysis['energy_evolution'] = {
                    'initial_pe': pe_values[0],
                    'final_pe': pe_values[-1],
                    'pe_change': pe_values[-1] - pe_values[0],
                    'initial_ke': ke_values[0],
                    'final_ke': ke_values[-1],
                    'ke_change': ke_values[-1] - ke_values[0],
                    'initial_total': total_values[0],
                    'final_total': total_values[-1],
                    'total_change': total_values[-1] - total_values[0],
                    'total_drift_percent': 100 * (total_values[-1] - total_values[0]) / abs(total_values[0]) if total_values[0] != 0 else 0
                }
        
        return analysis


def print_analysis(analysis, title="GSD Analysis"):
    """Pretty print analysis results using Rich."""
    console = Console()
    
    # Title panel
    console.print(Panel(title, style="bold blue", box=box.DOUBLE))
    
    # File info
    info = analysis['file_info']
    console.print(f"\n[bold]File:[/bold] {info['name']}")
    console.print(f"[bold]Path:[/bold] {info['path']}")
    console.print(f"[bold]Size:[/bold] {info['size_mb']:.2f} MB")
    console.print(f"[bold]Frames:[/bold] {info['num_frames']}")
    
    # Box info
    if analysis['box']:
        box_info = analysis['box']
        console.print(f"\n[bold]Box dimensions:[/bold] {box_info['dimensions']}")
        console.print(f"[bold]Box volume:[/bold] {box_info['volume']:.2f}")
    
    # Particle info
    particles = analysis['particles']
    console.print(f"\n[bold]Total particles:[/bold] {particles['total']}")
    
    # Particle properties
    if 'properties' in particles and particles['properties']:
        console.print("\n[bold]Particle properties available:[/bold]")
        props_list = [k for k, v in particles['properties'].items() if v is True and k != 'body_analysis']
        if props_list:
            console.print(f"  {', '.join(props_list)}")
        
        # Special handling for body analysis
        if 'body_analysis' in particles['properties']:
            body_info = particles['properties']['body_analysis']
            console.print(f"\n[bold]Rigid body information:[/bold]")
            console.print(f"  Number of rigid bodies: {body_info['num_rigid_bodies']}")
            console.print(f"  Free particles: {body_info['free_particles']}")
            if body_info['rigid_body_sizes']:
                sizes = body_info['rigid_body_sizes']
                console.print(f"  Rigid body sizes: min={min(sizes)}, max={max(sizes)}, avg={sum(sizes)/len(sizes):.1f}")
    
    if particles['types']:
        console.print("\n[bold]Particle types:[/bold]")
        table = Table(box=box.ROUNDED)
        table.add_column("Type", style="cyan")
        table.add_column("Count", justify="right")
        table.add_column("Rigid Bodies", justify="right")
        table.add_column("Free Particles", justify="right")
        
        for ptype, count in sorted(particles['types'].items()):
            row = [ptype, str(count)]
            if ptype in particles['type_stats']:
                stats = particles['type_stats'][ptype]
                if 'num_rigid_bodies' in stats:
                    row.append(str(stats['num_rigid_bodies']))
                    row.append(str(stats.get('free_particles', 0)))
                else:
                    row.extend(['0', str(count)])
            else:
                row.extend(['0', str(count)])
            table.add_row(*row)
        
        console.print(table)
    
    # Bond info
    bonds = analysis['bonds']
    console.print(f"\n[bold]Total bonds:[/bold] {bonds['total']}")
    
    # Show registered bond types
    if 'registered_types' in bonds and bonds['registered_types']:
        console.print(f"\n[bold]Registered bond types:[/bold] {', '.join(bonds['registered_types'])}")
    
    if bonds['types']:
        console.print("\n[bold]Bond types with bonds:[/bold]")
        table = Table(box=box.ROUNDED)
        table.add_column("Type", style="cyan")
        table.add_column("Count", justify="right")
        table.add_column("Mean Length", justify="right")
        table.add_column("Std Length", justify="right")
        table.add_column("Min Length", justify="right")
        table.add_column("Max Length", justify="right")
        
        for btype, count in sorted(bonds['types'].items()):
            row = [btype, str(count)]
            if btype in bonds['type_stats']:
                stats = bonds['type_stats'][btype]
                row.extend([
                    f"{stats['mean_length']:.3f}",
                    f"{stats['std_length']:.3f}",
                    f"{stats['min_length']:.3f}",
                    f"{stats['max_length']:.3f}"
                ])
            else:
                row.extend(['-', '-', '-', '-'])
            table.add_row(*row)
        
        console.print(table)
    elif 'registered_types' in bonds and bonds['registered_types']:
        console.print("\n[yellow]No bonds present, but types are registered[/yellow]")
    
    # Frame info (sample)
    if len(analysis['frames']) > 1:
        console.print(f"\n[bold]Frame sample[/bold] (showing {min(5, len(analysis['frames']))} of {len(analysis['frames'])} analyzed):")
        table = Table(box=box.ROUNDED)
        table.add_column("Frame", justify="right")
        table.add_column("Timestep", justify="right")
        table.add_column("Particles", justify="right")
        table.add_column("Bonds", justify="right")
        
        for f in analysis['frames'][:5]:
            table.add_row(
                str(f['frame']),
                str(f['timestep']),
                str(f['num_particles']),
                str(f['num_bonds'])
            )
        
        console.print(table)
    
    # Metadata
    if analysis['metadata']:
        console.print("\n[bold]Metadata:[/bold]")
        console.print(json.dumps(analysis['metadata'], indent=2))
    
    # Rigid body analysis
    if 'rigid_bodies' in analysis and analysis['rigid_bodies'].get('has_rigid_bodies'):
        rb_info = analysis['rigid_bodies']
        console.print(f"\n[bold]Rigid Body Analysis:[/bold]")
        console.print(f"  Number of rigid bodies: {rb_info['num_rigid_bodies']}")
        console.print(f"  Free particles: {rb_info['num_free_particles']}")
        
        if rb_info.get('rigid_body_details'):
            # Show first few rigid bodies
            console.print("\n[bold]Sample Rigid Bodies:[/bold]")
            table = Table(box=box.ROUNDED)
            table.add_column("RB ID", style="cyan")
            table.add_column("Particles", justify="right")
            table.add_column("Max Extent", justify="right")
            table.add_column("Has Rotation", justify="center")
            table.add_column("Moment Inertia", justify="center")
            
            for rb_id, rb_data in list(rb_info['rigid_body_details'].items())[:5]:
                has_rotation = "No"
                if 'orientation' in rb_data:
                    orient = rb_data['orientation']
                    if not (orient[0] == 1.0 and all(x == 0.0 for x in orient[1:])):
                        has_rotation = "Yes"
                
                mi_str = "-"
                if 'moment_inertia' in rb_data:
                    mi = rb_data['moment_inertia']
                    if any(m > 0 for m in mi):
                        mi_str = f"[{mi[0]:.1f}, {mi[1]:.1f}, {mi[2]:.1f}]"
                
                table.add_row(
                    rb_id,
                    str(rb_data['num_particles']),
                    f"{rb_data['max_extent']:.3f}",
                    has_rotation,
                    mi_str
                )
            
            console.print(table)
    
    # Trajectory analysis
    if 'trajectory' in analysis and not analysis['trajectory'].get('single_frame', True):
        traj = analysis['trajectory']
        console.print(f"\n[bold]Trajectory Analysis:[/bold]")
        console.print(f"  Total frames: {traj['num_frames']}")
        console.print(f"  Frames analyzed: {traj['sampled_frames']}")
        
        # Energy evolution
        if 'energy_evolution' in traj:
            energy = traj['energy_evolution']
            console.print("\n[bold]Energy Evolution:[/bold]")
            table = Table(box=box.ROUNDED)
            table.add_column("Property", style="cyan")
            table.add_column("Initial", justify="right")
            table.add_column("Final", justify="right")
            table.add_column("Change", justify="right")
            
            table.add_row(
                "Potential Energy",
                f"{energy['initial_pe']:.2f}",
                f"{energy['final_pe']:.2f}",
                f"{energy['pe_change']:+.2f}"
            )
            table.add_row(
                "Kinetic Energy",
                f"{energy['initial_ke']:.2f}",
                f"{energy['final_ke']:.2f}",
                f"{energy['ke_change']:+.2f}"
            )
            table.add_row(
                "Total Energy",
                f"{energy['initial_total']:.2f}",
                f"{energy['final_total']:.2f}",
                f"{energy['total_change']:+.2f} ({energy['total_drift_percent']:+.2f}%)"
            )
            
            console.print(table)
        
        # Check for rigid body rotation
        frame_data = traj.get('frame_data', [])
        rotating_frames = [f for f in frame_data if 'rotating_rigid_bodies' in f]
        if rotating_frames:
            console.print(f"\n[bold green]Rigid bodies ARE rotating![/bold green]")
            console.print(f"  Frames with rotation: {len(rotating_frames)}/{len(frame_data)}")
            console.print(f"  Max rotating bodies in a frame: {max(f['rotating_rigid_bodies'] for f in rotating_frames)}")
        else:
            console.print(f"\n[bold red]No rigid body rotation detected![/bold red]")


def compare_analyses(analysis1, analysis2, file1, file2):
    """Compare two GSD analyses and highlight differences."""
    console = Console()
    
    # Title
    console.print(Panel("Comparison", style="bold blue", box=box.DOUBLE))
    console.print(f"\n[bold]File 1:[/bold] {file1}")
    console.print(f"[bold]File 2:[/bold] {file2}")
    
    # Compare basic properties
    console.print("\n[bold]Basic Properties:[/bold]")
    table = Table(box=box.ROUNDED)
    table.add_column("Property", style="cyan")
    table.add_column("File 1", justify="right")
    table.add_column("File 2", justify="right")
    table.add_column("Difference", justify="right")
    
    # Frames
    f1_frames = analysis1['file_info']['num_frames']
    f2_frames = analysis2['file_info']['num_frames']
    diff = f1_frames - f2_frames
    table.add_row("Frames", str(f1_frames), str(f2_frames), 
                  f"[green]{diff}[/green]" if diff == 0 else f"[red]{diff:+d}[/red]")
    
    # Particles
    p1_total = analysis1['particles']['total']
    p2_total = analysis2['particles']['total']
    diff = p1_total - p2_total
    table.add_row("Total Particles", str(p1_total), str(p2_total),
                  f"[green]{diff}[/green]" if diff == 0 else f"[red]{diff:+d}[/red]")
    
    # Bonds
    b1_total = analysis1['bonds']['total']
    b2_total = analysis2['bonds']['total']
    diff = int(b1_total) - int(b2_total)
    table.add_row("Total Bonds", str(b1_total), str(b2_total),
                  f"[green]{diff}[/green]" if diff == 0 else f"[red]{diff:+d}[/red]")
    
    console.print(table)
    
    # Compare particle types
    types1 = set(analysis1['particles']['types'].keys())
    types2 = set(analysis2['particles']['types'].keys())
    
    console.print("\n[bold]Particle Type Comparison:[/bold]")
    table = Table(box=box.ROUNDED)
    table.add_column("Type", style="cyan")
    table.add_column("File 1", justify="right")
    table.add_column("File 2", justify="right")
    table.add_column("Status", justify="center")
    
    all_types = sorted(types1 | types2)
    for ptype in all_types:
        count1 = analysis1['particles']['types'].get(ptype, 0)
        count2 = analysis2['particles']['types'].get(ptype, 0)
        diff = count1 - count2
        if diff == 0:
            status = "[green]Match[/green]"
        else:
            status = f"[red]Diff: {diff:+d}[/red]"
        table.add_row(ptype, str(count1), str(count2), status)
    
    console.print(table)
    
    # Compare bond types
    btypes1 = set(analysis1['bonds']['types'].keys())
    btypes2 = set(analysis2['bonds']['types'].keys())
    
    if btypes1 or btypes2:
        console.print("\n[bold]Bond Type Comparison:[/bold]")
        table = Table(box=box.ROUNDED)
        table.add_column("Type", style="cyan")
        table.add_column("File 1", justify="right")
        table.add_column("File 2", justify="right")
        table.add_column("Status", justify="center")
        table.add_column("Length Info")
        
        all_btypes = sorted(btypes1 | btypes2)
        for btype in all_btypes:
            count1 = analysis1['bonds']['types'].get(btype, 0)
            count2 = analysis2['bonds']['types'].get(btype, 0)
            diff = count1 - count2
            if diff == 0:
                status = "[green]Match[/green]"
            else:
                status = f"[red]Diff: {diff:+d}[/red]"
            
            # Add length info if available
            length_info = ""
            if btype in analysis1['bonds']['type_stats'] and btype in analysis2['bonds']['type_stats']:
                len1 = analysis1['bonds']['type_stats'][btype]['mean_length']
                len2 = analysis2['bonds']['type_stats'][btype]['mean_length']
                length_info = f"Lengths: {len1:.3f} vs {len2:.3f}"
            
            table.add_row(btype, str(count1), str(count2), status, length_info)
        
        console.print(table)
    
    # Compare rigid bodies
    rb1 = analysis1.get('rigid_bodies', {})
    rb2 = analysis2.get('rigid_bodies', {})
    
    if rb1.get('has_rigid_bodies') or rb2.get('has_rigid_bodies'):
        console.print("\n[bold]Rigid Body Comparison:[/bold]")
        table = Table(box=box.ROUNDED)
        table.add_column("Property", style="cyan")
        table.add_column("File 1", justify="right")
        table.add_column("File 2", justify="right")
        table.add_column("Status", justify="center")
        
        # Number of rigid bodies
        num_rb1 = rb1.get('num_rigid_bodies', 0)
        num_rb2 = rb2.get('num_rigid_bodies', 0)
        status = "[green]Match[/green]" if num_rb1 == num_rb2 else f"[red]Diff: {num_rb1-num_rb2:+d}[/red]"
        table.add_row("Rigid Bodies", str(num_rb1), str(num_rb2), status)
        
        # Free particles
        free1 = rb1.get('num_free_particles', 0)
        free2 = rb2.get('num_free_particles', 0)
        status = "[green]Match[/green]" if free1 == free2 else f"[red]Diff: {free1-free2:+d}[/red]"
        table.add_row("Free Particles", str(free1), str(free2), status)
        
        console.print(table)
    
    # Compare trajectories
    traj1 = analysis1.get('trajectory', {})
    traj2 = analysis2.get('trajectory', {})
    
    if not traj1.get('single_frame') or not traj2.get('single_frame'):
        console.print("\n[bold]Trajectory Comparison:[/bold]")
        
        # Energy comparison
        energy1 = traj1.get('energy_evolution', {})
        energy2 = traj2.get('energy_evolution', {})
        
        if energy1 and energy2:
            table = Table(box=box.ROUNDED)
            table.add_column("Energy Property", style="cyan")
            table.add_column("File 1", justify="right")
            table.add_column("File 2", justify="right")
            table.add_column("Difference", justify="right")
            
            # Final potential energy
            pe1 = energy1.get('final_pe', 0)
            pe2 = energy2.get('final_pe', 0)
            table.add_row("Final PE", f"{pe1:.2f}", f"{pe2:.2f}", f"{pe1-pe2:+.2f}")
            
            # PE change
            pe_change1 = energy1.get('pe_change', 0)
            pe_change2 = energy2.get('pe_change', 0)
            table.add_row("PE Change", f"{pe_change1:+.2f}", f"{pe_change2:+.2f}", 
                         f"{pe_change1-pe_change2:+.2f}")
            
            # Total energy drift
            drift1 = energy1.get('total_drift_percent', 0)
            drift2 = energy2.get('total_drift_percent', 0)
            table.add_row("Total Drift %", f"{drift1:+.2f}%", f"{drift2:+.2f}%", 
                         f"{drift1-drift2:+.2f}%")
            
            console.print(table)
        
        # Rotation comparison
        frames1 = traj1.get('frame_data', [])
        frames2 = traj2.get('frame_data', [])
        
        rotating1 = any('rotating_rigid_bodies' in f for f in frames1)
        rotating2 = any('rotating_rigid_bodies' in f for f in frames2)
        
        if rotating1 or rotating2:
            console.print("\n[bold]Rigid Body Rotation:[/bold]")
            if rotating1 and rotating2:
                console.print("  [green]Both files show rigid body rotation[/green]")
            elif rotating1:
                console.print("  [yellow]Only File 1 shows rotation[/yellow]")
            elif rotating2:
                console.print("  [yellow]Only File 2 shows rotation[/yellow]")
        else:
            console.print("\n[bold]Rigid Body Rotation:[/bold]")
            console.print("  [red]Neither file shows rigid body rotation[/red]")
    
    # Summary
    console.print(Panel("Summary of Differences", style="bold yellow"))
    
    if types1 != types2:
        only_in_1 = types1 - types2
        only_in_2 = types2 - types1
        if only_in_1:
            console.print(f"[yellow]Particle types only in File 1:[/yellow] {', '.join(sorted(only_in_1))}")
        if only_in_2:
            console.print(f"[yellow]Particle types only in File 2:[/yellow] {', '.join(sorted(only_in_2))}")
    
    if btypes1 != btypes2:
        only_in_1 = btypes1 - btypes2
        only_in_2 = btypes2 - btypes1
        if only_in_1:
            console.print(f"[yellow]Bond types only in File 1:[/yellow] {', '.join(sorted(only_in_1))}")
        if only_in_2:
            console.print(f"[yellow]Bond types only in File 2:[/yellow] {', '.join(sorted(only_in_2))}")


def main():
    parser = argparse.ArgumentParser(description='Analyze GSD files and optionally compare them')
    parser.add_argument('gsd_file', help='Primary GSD file to analyze')
    parser.add_argument('--compare', help='Secondary GSD file for comparison')
    parser.add_argument('--frames', type=int, help='Limit analysis to first N frames')
    parser.add_argument('--json', help='Save analysis as JSON')
    
    args = parser.parse_args()
    
    # Analyze primary file
    analyzer1 = GSDAnalyzer(args.gsd_file)
    analysis1 = analyzer1.analyze()
    
    print_analysis(analysis1, f"Analysis of {Path(args.gsd_file).name}")
    
    # Compare if requested
    if args.compare:
        analyzer2 = GSDAnalyzer(args.compare)
        analysis2 = analyzer2.analyze()
        
        print_analysis(analysis2, f"Analysis of {Path(args.compare).name}")
        
        compare_analyses(analysis1, analysis2, 
                        Path(args.gsd_file).name, 
                        Path(args.compare).name)
    
    # Save JSON if requested
    if args.json:
        output = {
            'primary': analysis1,
            'gsd_file': args.gsd_file
        }
        if args.compare:
            output['secondary'] = analysis2
            output['compare_file'] = args.compare
        
        with open(args.json, 'w') as f:
            json.dump(output, f, indent=2)
        print(f"\nAnalysis saved to {args.json}")


if __name__ == '__main__':
    main()