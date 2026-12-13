"""Unit tests for Swarm Autopsy recorder, packer, verifier, evaluator, and HTML report."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from swarm_autopsy.evaluator import compare_evaluations, evaluate_against_ground_truth
from swarm_autopsy.packer import pack_episode
from swarm_autopsy.recorder import record_full_episode
from swarm_autopsy.report import generate_html_report
from swarm_autopsy.verifier import verify_report


class TestSwarmAutopsyPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = record_full_episode(
            n_agents=32,
            policy_name="backoff",
            fault_preset="standard",
            seed=950_000,
            max_ticks=45,
        )
        cls.log_full, cls.stats_full = pack_episode(cls.bundle, min_level=1)
        cls.log_compact, cls.stats_compact = pack_episode(cls.bundle, min_level=2)

    def test_planted_faults_actually_triggered(self) -> None:
        planted = self.bundle["ground_truth"]["planted_faults"]
        self.assertGreaterEqual(len(planted), 5)
        triggered = [pf for pf in planted if pf["trigger_count"] > 0]
        self.assertGreaterEqual(len(triggered), 4, f"Expected >=4 faults to trigger, got {planted}")

    def test_packer_preserves_holder_waits_and_line_numbers(self) -> None:
        lines = self.log_compact.splitlines()
        self.assertGreater(len(lines), 50)
        # Check strict 1-based numbering L000001..LNNNNNN
        self.assertTrue(lines[0].startswith("L000001 | HDR |"))
        last_num = len(lines)
        self.assertTrue(lines[-1].startswith(f"L{last_num:06d} |"))
        # Compact log should be meaningfully smaller than full no-obs log
        self.assertLess(self.stats_compact.estimated_tokens, self.stats_full.estimated_tokens)

    def test_verifier_passes_real_evidence_and_catches_hallucinations(self) -> None:
        lines = self.log_compact.splitlines()
        # Find a real denied or HOLDING line to build a genuine finding
        target_ln = None
        target_agent = None
        target_tick = 0
        for idx, line in enumerate(lines, start=1):
            if " | ACT | " in line and ("denied:" in line or "[HOLDING:" in line):
                parts = [p.strip() for p in line.split("|")]
                target_ln = idx
                target_tick = int(parts[1][1:])
                target_agent = parts[3]
                break
        self.assertIsNotNone(target_ln, "Expected at least one denied/HOLDING line in planted-fault run")
        assert target_ln is not None and target_agent is not None

        synthetic_report = {
            "mode": "full_context",
            "model": "subq-savant-1.4",
            "executive_summary": "Synthetic test report.",
            "findings": [
                {
                    "id": "F1",
                    "category": "division_breakdown",
                    "severity": "high",
                    "title": f"Real verified issue for {target_agent}",
                    "agents": [target_agent],
                    "tasks": [],
                    "tick_start": target_tick,
                    "tick_end": target_tick,
                    "evidence_lines": [target_ln],
                    "evidence_quotes": [target_agent],
                    "explanation": "Matches exact line in log.",
                },
                {
                    "id": "F2",
                    "category": "deadlock",
                    "severity": "high",
                    "title": "Hallucinated culprit and out-of-bounds line",
                    "agents": ["a999999"],
                    "tasks": ["T999"],
                    "tick_start": 10,
                    "tick_end": 20,
                    "evidence_lines": [99999999],
                    "evidence_quotes": ["totally fabricated quote"],
                    "explanation": "Should be flagged as hallucinated.",
                },
            ],
        }
        verified = verify_report(synthetic_report, self.log_compact)
        vs = verified["verification_summary"]
        self.assertEqual(vs["verified"], 1)
        self.assertEqual(vs["hallucinated"], 1)

        # Evaluate against ground truth & generate HTML
        ev = evaluate_against_ground_truth(verified, self.bundle["ground_truth"])
        self.assertIn("planted_faults", ev)
        cmp_res = compare_evaluations(ev, ev)
        self.assertEqual(cmp_res["delta_recall_pct_points"], 0.0)

        html_out = generate_html_report(
            verified,
            self.log_compact,
            viz_trace={"metrics": self.bundle["meta"]["metrics"], "ticks": self.bundle["viz"]},
            eval_report=ev,
            pack_stats=self.stats_compact.to_dict(),
        )
        self.assertIn("Swarm Autopsy", html_out)
        self.assertIn(target_agent, html_out)


if __name__ == "__main__":
    unittest.main()
