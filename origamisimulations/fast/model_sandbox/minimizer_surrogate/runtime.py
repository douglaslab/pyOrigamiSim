"""Runtime guards shared by scientific-analysis entry points."""

from __future__ import annotations

import os


def require_scheduler(*, allow_local_test: bool) -> None:
    """Refuse substantive analysis outside a scheduler allocation.

    ``allow_local_test`` exists only for small synthetic fixtures and schema
    checks. Production data preparation, training, and evaluation are expected
    to run in an Expanse Slurm allocation.
    """

    if os.environ.get("SLURM_JOB_ID"):
        return
    if allow_local_test:
        return
    raise SystemExit(
        "refusing scientific analysis outside a scheduler allocation; "
        "submit this command through Slurm or pass --allow-local-test only "
        "for a narrowly scoped synthetic/schema test"
    )
