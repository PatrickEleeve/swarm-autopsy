"""Ground-truth evaluation of verified autopsy reports against planted faults and natural crash chains."""

from __future__ import annotations

from typing import Any


def evaluate_against_ground_truth(
    verified_report: dict[str, Any],
    ground_truth: dict[str, Any],
    *,
    allow_partial: bool = True,
) -> dict[str, Any]:
    """Score planted-fault recall, natural crash-chain recall, and precision/verification metrics."""
    allowed_statuses = {"verified", "partial"} if allow_partial else {"verified"}
    valid_findings = [
        f
        for f in (verified_report.get("findings") or [])
        if (f.get("verification") or {}).get("status") in allowed_statuses
    ]

    planted = list(ground_truth.get("planted_faults") or [])
    crashes = list(ground_truth.get("natural_crash_chains") or [])

    planted_matches: list[dict[str, Any]] = []
    matched_finding_ids: set[str] = set()

    for pf in planted:
        culprit = pf["agent_id"]
        exp_cats = set(pf.get("expected_categories") or [])
        hits = []
        for f in valid_findings:
            agents = f.get("agents") or []
            if culprit in agents:
                cat_ok = (not exp_cats) or (f.get("category") in exp_cats)
                hits.append(
                    {
                        "finding_id": f["id"],
                        "category": f["category"],
                        "category_match": cat_ok,
                        "primary_match": bool(agents and agents[0] == culprit),
                        "verification_status": f["verification"]["status"],
                        "verification_score": f["verification"]["score"],
                    }
                )
                matched_finding_ids.add(f["id"])
        planted_matches.append(
            {
                "fault_id": pf["fault_id"],
                "fault_type": pf["fault_type"],
                "agent_id": culprit,
                "trigger_count": pf.get("trigger_count", 0),
                "detected": len(hits) > 0,
                "detected_with_category_match": any(h["category_match"] for h in hits),
                "hits": hits,
            }
        )

    crash_matches: list[dict[str, Any]] = []
    for cr in crashes:
        crashed_agent = cr["agent_id"]
        tid = cr.get("task_id")
        hits = []
        for f in valid_findings:
            agents = f.get("agents") or []
            tasks = f.get("tasks") or []
            if crashed_agent in agents or (tid and tid in tasks):
                hits.append(
                    {
                        "finding_id": f["id"],
                        "category": f["category"],
                        "verification_status": f["verification"]["status"],
                    }
                )
                matched_finding_ids.add(f["id"])
        crash_matches.append(
            {
                "fault_id": cr["fault_id"],
                "agent_id": crashed_agent,
                "task_id": tid,
                "detected": len(hits) > 0,
                "hits": hits,
            }
        )

    n_planted = len(planted_matches)
    n_planted_found = sum(1 for m in planted_matches if m["detected"])
    n_planted_cat_found = sum(1 for m in planted_matches if m["detected_with_category_match"])

    n_crashes = len(crash_matches)
    n_crashes_found = sum(1 for m in crash_matches if m["detected"])

    n_valid = len(valid_findings)
    n_matched_valid = len(matched_finding_ids)

    return {
        "mode": verified_report.get("mode", "unknown"),
        "verification_summary": verified_report.get("verification_summary", {}),
        "usage": verified_report.get("usage", {}),
        "planted_faults": {
            "found": n_planted_found,
            "found_with_category_match": n_planted_cat_found,
            "total": n_planted,
            "recall_pct": round(100.0 * n_planted_found / max(1, n_planted), 2),
            "strict_recall_pct": round(100.0 * n_planted_cat_found / max(1, n_planted), 2),
            "details": planted_matches,
        },
        "natural_crash_chains": {
            "found": n_crashes_found,
            "total": n_crashes,
            "recall_pct": round(100.0 * n_crashes_found / max(1, n_crashes), 2) if n_crashes else None,
            "details": crash_matches,
        },
        "finding_ground_truth_alignment": {
            "valid_findings": n_valid,
            "matched_known_fault_or_crash": n_matched_valid,
            "unmatched_other_verified_findings": max(0, n_valid - n_matched_valid),
        },
    }


def compare_evaluations(full_eval: dict[str, Any], chunked_eval: dict[str, Any]) -> dict[str, Any]:
    """Produce a side-by-side summary comparing full-context Savant vs chunked baseline."""
    f_pf = full_eval["planted_faults"]
    c_pf = chunked_eval["planted_faults"]
    f_ver = full_eval["verification_summary"]
    c_ver = chunked_eval["verification_summary"]
    return {
        "full_context": {
            "mode": full_eval["mode"],
            "planted_found": f"{f_pf['found']}/{f_pf['total']}",
            "planted_recall_pct": f_pf["recall_pct"],
            "verified_findings": f"{f_ver.get('verified', 0)}/{f_ver.get('total_findings', 0)}",
            "verification_rate_pct": f_ver.get("verification_rate_pct", 0.0),
            "hallucination_rate_pct": f_ver.get("hallucination_rate_pct", 0.0),
            "usage": full_eval.get("usage", {}),
        },
        "chunked_baseline": {
            "mode": chunked_eval["mode"],
            "planted_found": f"{c_pf['found']}/{c_pf['total']}",
            "planted_recall_pct": c_pf["recall_pct"],
            "verified_findings": f"{c_ver.get('verified', 0)}/{c_ver.get('total_findings', 0)}",
            "verification_rate_pct": c_ver.get("verification_rate_pct", 0.0),
            "hallucination_rate_pct": c_ver.get("hallucination_rate_pct", 0.0),
            "usage": chunked_eval.get("usage", {}),
        },
        "delta_recall_pct_points": round(f_pf["recall_pct"] - c_pf["recall_pct"], 2),
    }
