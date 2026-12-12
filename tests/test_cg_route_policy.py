"""Focused tests for opt-in UC3B route deconfounding."""

import sys
import unittest
from pathlib import Path


SIMULATOR_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIMULATOR_ROOT))

from origamisimulations.cg.route_policy import resolve_cg_route  # noqa: E402


class LegacyRoutePolicyTests(unittest.TestCase):
    def test_legacy_matches_historical_cross_product(self):
        for protocol in ("single", "multi", "minimize"):
            for modification_count in (0, 3):
                for requested_cgnitr in (0, 1, 7):
                    with self.subTest(
                        protocol=protocol,
                        modification_count=modification_count,
                        requested_cgnitr=requested_cgnitr,
                    ):
                        resolution = resolve_cg_route(
                            protocol,
                            requested_cgnitr,
                            modification_count,
                            policy="legacy",
                        )
                        should_auto_route = modification_count == 0 and protocol in (
                            "multi",
                            "minimize",
                        )
                        self.assertEqual(
                            resolution.resolved_protocol,
                            "single" if should_auto_route else protocol,
                        )
                        self.assertEqual(
                            resolution.resolved_cgnitr,
                            1 if should_auto_route else requested_cgnitr,
                        )

    def test_default_policy_is_legacy(self):
        resolution = resolve_cg_route("multi", 8, 0)
        self.assertEqual(resolution.policy, "legacy")
        self.assertEqual(resolution.resolved_protocol, "single")
        self.assertEqual(resolution.resolved_cgnitr, 1)

    def test_legacy_preserves_non_routed_protocols(self):
        for protocol in ("short", "skip", "unrecognized-config-value"):
            with self.subTest(protocol=protocol):
                resolution = resolve_cg_route(protocol, 0, 0, policy="legacy")
                self.assertEqual(resolution.resolved_protocol, protocol)
                self.assertEqual(resolution.resolved_cgnitr, 0)
                self.assertEqual(resolution.reason, "legacy_request_preserved")


class ExactRoutePolicyTests(unittest.TestCase):
    def test_exact_honors_protocol_iterations_and_modification_count(self):
        for protocol in ("single", "multi", "minimize"):
            for modification_count in (0, 240):
                for requested_cgnitr in (0, 1, 9):
                    with self.subTest(
                        protocol=protocol,
                        modification_count=modification_count,
                        requested_cgnitr=requested_cgnitr,
                    ):
                        resolution = resolve_cg_route(
                            protocol,
                            requested_cgnitr,
                            modification_count,
                            policy="exact",
                        )
                        self.assertEqual(resolution.resolved_protocol, protocol)
                        self.assertEqual(resolution.resolved_cgnitr, requested_cgnitr)
                        self.assertEqual(resolution.reason, "exact_request_honored")

    def test_flat_metadata_records_request_decision_and_resolution(self):
        resolution = resolve_cg_route("minimize", 4, 0, policy="legacy")
        self.assertEqual(
            resolution.args_metadata(),
            {
                "cg_requested_protocol": "minimize",
                "cg_requested_cgnitr": 4,
                "cg_route_policy": "legacy",
                "cg_dsdna_modification_count": 0,
                "cg_route_reason": "legacy_zero_dsdna_modifications_auto_single",
                "cg_resolved_protocol": "single",
                "cg_resolved_cgnitr": 1,
            },
        )

    def test_unknown_policy_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown CG route policy"):
            resolve_cg_route("single", 2, 0, policy="automatic")


if __name__ == "__main__":
    unittest.main()
