"""The walltime diagnostic recognizes the simulator's terminal marker."""

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'check_walltime_exit', ROOT / 'scripts/check_walltime_exit.py')
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_timeout_status_is_authoritative_without_console_or_trajectory(tmp_path):
    logs = tmp_path / '2_logs'
    logs.mkdir()
    (logs / 'run_status.json').write_text(json.dumps({
        'status': 'timeout', 'stage': 'cg', 'actual_timestep': 4321,
    }))
    result = MODULE.check_walltime_exit(tmp_path)
    assert result['walltime_exit'] is True
    assert result['current_step'] == 4321


def test_running_status_alone_is_not_a_timeout(tmp_path):
    logs = tmp_path / '2_logs'
    logs.mkdir()
    (logs / 'run_status.json').write_text(json.dumps({
        'status': 'running', 'stage': 'cg', 'actual_timestep': 0,
    }))
    assert MODULE.check_walltime_exit(tmp_path) == {'walltime_exit': False}
