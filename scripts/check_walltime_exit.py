#!/usr/bin/env python3
"""
Check if a simulation exited due to walltime limit and estimate completion time.
"""
import sys
import gsd.hoomd
import os
import json

def check_walltime_exit(output_dir):
    """Check if simulation hit walltime limit and estimate completion."""
    status = {}
    status_file = os.path.join(output_dir, '2_logs', 'run_status.json')
    if os.path.exists(status_file):
        try:
            with open(status_file) as handle:
                status = json.load(handle)
        except (OSError, ValueError):
            status = {}
    status_timeout = status.get('status') == 'timeout'

    # Check console output for walltime error (new layout then legacy)
    console_file = os.path.join(output_dir, '2_logs', 'console_output.txt')
    if not os.path.exists(console_file):
        console_file = os.path.join(output_dir, 'console_output.txt')
    if not os.path.exists(console_file) and not status_timeout:
        return {'walltime_exit': False}

    console = ''
    if os.path.exists(console_file):
        with open(console_file, 'r', errors='ignore') as f:
            console = f.read()

    if (not status_timeout and 'WalltimeLimitReached' not in console
            and 'HOOMD_WALLTIME_STOP' not in console):
        return {'walltime_exit': False}
    
    # Find the GSD file (new layout then legacy)
    from pathlib import Path
    p = Path(output_dir)
    gsd_files = sorted(p.glob('4_gsd/*_phase_2.gsd')) or \
                sorted(p.glob('4_gsd/*_phase_2_CG_lgvn.gsd')) or \
                sorted(p.glob('4_gsd/*_phase_1.gsd')) or \
                sorted(p.glob('4_gsd/*_phase_1_CG.gsd')) or \
                sorted(p.glob('4_gsd/*_phase_0.gsd')) or \
                sorted(p.glob('4_gsd/*_phase_0_RB.gsd')) or \
                sorted(p.glob('*_UC3B.gsd')) or \
                sorted(p.glob('*_RB.gsd'))

    if not gsd_files:
        result = {
            'walltime_exit': True,
            'message': 'Walltime limit reached (no trajectory to analyze)'
        }
        if 'actual_timestep' in status:
            result['current_step'] = int(status['actual_timestep'])
        return result

    gsd_path = str(gsd_files[0])
    
    try:
        with gsd.hoomd.open(gsd_path, 'r') as traj:
            first_frame = traj[0]
            last_frame = traj[-1]
            
            start_step = first_frame.configuration.step
            current_step = last_frame.configuration.step
            
            # Calculate elapsed time from file timestamps
            # Find init GSD for start time
            init_files = sorted(p.glob('3_snapshots/*_init.gsd')) or sorted(p.glob('*_init.gsd'))
            start_time = os.path.getmtime(str(init_files[0])) if init_files else os.path.getmtime(gsd_path)
            end_time = os.path.getmtime(gsd_path)
            elapsed_seconds = end_time - start_time
            
            steps_completed = current_step - start_step
            
            # Estimate based on common protocols
            # UC3B single-step: 1M steps, minimize: 155K steps per iteration
            if steps_completed > 0:
                steps_per_second = steps_completed / elapsed_seconds
                
                # Estimate remaining - common targets
                possible_targets = [1000000, 1155000, 155000, 300000]
                remaining_estimates = []
                
                for target in possible_targets:
                    if target > current_step:
                        remaining_steps = target - current_step
                        remaining_seconds = remaining_steps / steps_per_second
                        remaining_estimates.append({
                            'target': target,
                            'remaining_hours': remaining_seconds / 3600,
                            'total_hours': (elapsed_seconds + remaining_seconds) / 3600
                        })
                
                return {
                    'walltime_exit': True,
                    'current_step': current_step,
                    'start_step': start_step,
                    'steps_completed': steps_completed,
                    'elapsed_hours': elapsed_seconds / 3600,
                    'steps_per_second': steps_per_second,
                    'estimates': remaining_estimates,
                    'message': f'Walltime limit reached at step {current_step}'
                }
            else:
                return {
                    'walltime_exit': True,
                    'message': 'Walltime limit reached (no progress data)'
                }
                
    except Exception as e:
        return {
            'walltime_exit': True,
            'message': f'Walltime limit reached (analysis error: {e})'
        }

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: check_walltime_exit.py <output_dir>")
        sys.exit(1)
    
    result = check_walltime_exit(sys.argv[1])
    
    if result['walltime_exit']:
        print("STATUS: INCOMPLETE (walltime limit)")
        if 'steps_completed' in result:
            print(f"Progress: {result['steps_completed']:,} steps in {result['elapsed_hours']:.2f} hours")
            print(f"Rate: {result['steps_per_second']:.1f} steps/sec")
            if result['estimates']:
                print("\nEstimated completion times:")
                for est in result['estimates']:
                    print(f"  Target {est['target']:,} steps: {est['total_hours']:.2f} hours total ({est['remaining_hours']:.2f} hours remaining)")
        else:
            print(result['message'])
        sys.exit(2)  # Special exit code for walltime
    else:
        print("STATUS: No walltime exit detected")
        sys.exit(0)
