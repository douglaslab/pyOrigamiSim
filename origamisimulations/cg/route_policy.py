"""Resolve requested UC3B protocols without importing the simulator stack.

The historical simulator conditionally rewrites ``multi`` and ``minimize``
requests for designs without dsDNA skips or inserts.  Keeping that decision in
a pure function makes the legacy behavior explicit and lets experiments opt
out without changing any force-field or protocol implementation.
"""

from dataclasses import dataclass


CG_ROUTE_POLICIES = ("legacy", "exact")


@dataclass(frozen=True)
class CGRouteResolution:
    """The requested and effective UC3B route for one simulation."""

    requested_protocol: str
    requested_cgnitr: int
    policy: str
    dsdna_modification_count: int
    reason: str
    resolved_protocol: str
    resolved_cgnitr: int

    def args_metadata(self):
        """Return flat scalar fields suitable for the existing args.yaml."""
        return {
            "cg_requested_protocol": self.requested_protocol,
            "cg_requested_cgnitr": self.requested_cgnitr,
            "cg_route_policy": self.policy,
            "cg_dsdna_modification_count": self.dsdna_modification_count,
            "cg_route_reason": self.reason,
            "cg_resolved_protocol": self.resolved_protocol,
            "cg_resolved_cgnitr": self.resolved_cgnitr,
        }


def resolve_cg_route(
    requested_protocol,
    requested_cgnitr,
    dsdna_modification_count,
    policy="legacy",
):
    """Resolve a UC3B protocol request under ``legacy`` or ``exact`` policy.

    ``legacy`` reproduces the prior inline routing exactly: when the dsDNA
    skip/insert count is zero, requested ``multi`` and ``minimize`` routes
    become ``single`` with one iteration.  Every other request is preserved.

    ``exact`` always preserves both the requested protocol and ``cgnitr``.
    The function intentionally does not validate protocol names or iteration
    ranges because configuration files historically could supply arbitrary
    values; routing must not introduce a new compatibility restriction.
    """
    if policy not in CG_ROUTE_POLICIES:
        choices = ", ".join(CG_ROUTE_POLICIES)
        raise ValueError(
            f"unknown CG route policy {policy!r}; choose one of: {choices}"
        )

    if (
        policy == "legacy"
        and dsdna_modification_count == 0
        and requested_protocol in ("multi", "minimize")
    ):
        resolved_protocol = "single"
        resolved_cgnitr = 1
        reason = "legacy_zero_dsdna_modifications_auto_single"
    else:
        resolved_protocol = requested_protocol
        resolved_cgnitr = requested_cgnitr
        if policy == "exact":
            reason = "exact_request_honored"
        else:
            reason = "legacy_request_preserved"

    return CGRouteResolution(
        requested_protocol=requested_protocol,
        requested_cgnitr=requested_cgnitr,
        policy=policy,
        dsdna_modification_count=dsdna_modification_count,
        reason=reason,
        resolved_protocol=resolved_protocol,
        resolved_cgnitr=resolved_cgnitr,
    )
