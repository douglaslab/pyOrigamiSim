"""Small, machine-readable simulator completion marker."""

import json
import hashlib
import os
import subprocess
from pathlib import Path


STATUS_RELATIVE_PATH = Path('2_logs') / 'run_status.json'


def file_sha256(path):
    """Return a full content digest without loading a checkpoint into RAM."""
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return 'sha256:' + digest.hexdigest()


def source_identity(entrypoint):
    """Return commit and entrypoint hash recorded at simulation time."""
    entrypoint = Path(entrypoint).resolve()
    digest = hashlib.sha256(entrypoint.read_bytes()).hexdigest()
    identity = {
        'simulator_entrypoint_sha256': 'sha256:' + digest,
        'simulator_commit': 'unknown',
        'simulator_worktree_dirty': None,
    }
    try:
        root = subprocess.run(
            ['git', '-C', str(entrypoint.parent), 'rev-parse', '--show-toplevel'],
            check=True, capture_output=True, text=True).stdout.strip()
        identity['simulator_commit'] = subprocess.run(
            ['git', '-C', root, 'rev-parse', 'HEAD'], check=True,
            capture_output=True, text=True).stdout.strip()
        identity['simulator_worktree_dirty'] = bool(subprocess.run(
            ['git', '-C', root, 'status', '--porcelain', '--untracked-files=no'],
            check=True, capture_output=True, text=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        pass
    return identity


def write_run_status(output_directory, status, stage, actual_timestep=0,
                     reason=None, requested=None):
    """Atomically write the current terminal/run state."""
    target = Path(output_directory) / STATUS_RELATIVE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'status': str(status),
        'stage': str(stage),
        'actual_timestep': int(actual_timestep),
    }
    if reason is not None:
        payload['reason'] = str(reason)
    if requested:
        payload['requested'] = dict(requested)
    temporary = target.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    os.replace(str(temporary), str(target))
    return target


def write_runtime_failure_status(output_directory, stage, simulation, error,
                                 requested=None):
    """Record a non-retriable simulator exception before it propagates."""
    message = str(error)
    reason = (
        'NONFINITE_PARTICLE_COORDINATES'
        if 'Non-finite particle coordinates detected' in message
        else 'RUNTIME_ERROR'
    )
    return write_run_status(
        output_directory,
        'failed',
        stage,
        actual_timestep=getattr(simulation, 'num_steps', 0),
        reason=reason,
        requested=requested,
    )


def fail_running_run(output_directory):
    """Replace a nonterminal ``running`` marker when the process exits.

    This is intended for an ``atexit`` callback. Terminal states are left
    untouched so normal completion and the explicit wall-time status remain
    authoritative.
    """
    target = Path(output_directory) / STATUS_RELATIVE_PATH
    try:
        payload = json.loads(target.read_text())
    except (OSError, ValueError):
        return False
    if payload.get('status') != 'running':
        return False
    write_run_status(
        output_directory,
        'failed',
        payload.get('stage', 'unknown'),
        actual_timestep=payload.get('actual_timestep', 0),
        reason='PROCESS_EXITED_WITHOUT_TERMINAL_STATUS',
        requested=payload.get('requested'),
    )
    return True
