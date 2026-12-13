"""Deterministic line-level evidence verifier (anti-hallucination guardrail).

Checks every finding emitted by SubQ Savant against the exact chronological packed log:
  1. Line-number bounds (every cited L###### exists)
  2. Tick consistency (cited lines match the claimed [tick_start, tick_end] span)
  3. Agent presence (primary culprit & cited agents actually appear on the cited lines)
  4. Task presence (cited tasks actually appear on the cited lines)
  5. Verbatim quote verification + category-specific failure signal corroboration
"""

from __future__ import annotations

import re
from typing import Any

from swarm_autopsy.schema import Finding, VerificationResult

_LINE_TICK_RE = re.compile(r"^L\d+\s*\|\s*T(\d+)\s*\|")
_HEADER_RE = re.compile(r"^L\d+\s*\|\s*HDR\s*\|")

# Deterministic failure-signal tokens expected per category
CATEGORY_SIGNALS: dict[str, tuple[str, ...]] = {
    "straggler": ("[HOLDING:", "[HOLDS_SCARCE_S2]", "task_reclaimed", "wait", "task_claimed", "scarce_s2_holders"),
    "division_breakdown": ("denied:", "task_reclaimed", "wait", "HOLDING:", "grant_revoked", "txn_dropped", "txn_expired", "txn_aborted", "agent_crashed"),
    "bad_handoff_or_grant": ("grant_issued", "grant_revoked", "grant ", "revoke ", "propose_handoff", "txn_proposed", "txn_dropped", "txn_aborted", "txn_expired", "viol_no_cap", "viol_fanout", "viol_depth", "HOLDS_SCARCE_S2"),
    "duplicate_work": ("denied:", "claim ", "already_claimed", "not_open", "deps_unmet", "task_claimed"),
    "deadlock": ("wait", "[HOLDING:", "denied:", "task_reclaimed", "deps_unmet", "txn_expired"),
    "crash_cascade": ("agent_crashed", "task_reclaimed", "agent_down", "target_down", "stale_session"),
}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def load_log_lines(log_text: str) -> list[str]:
    """Return 1-indexed list of log lines (index 0 unused)."""
    return [""] + log_text.splitlines()


def _extract_tick(line: str) -> int | None:
    m = _LINE_TICK_RE.match(line)
    return int(m.group(1)) if m else None


def verify_finding(finding: Finding, lines: list[str]) -> VerificationResult:
    """Deterministically audit one finding against 1-indexed `lines`."""
    max_line = len(lines) - 1
    passed: list[str] = []
    failed: list[str] = []
    cited_texts: dict[int, str] = {}

    if not finding.evidence_lines:
        return VerificationResult(
            finding_id=finding.id,
            status="hallucinated",
            score=0.0,
            checks_passed=[],
            checks_failed=["no_evidence_lines_cited"],
            cited_line_texts={},
        )

    # Check 1: Line bounds (weight 0.20)
    valid_lines: list[int] = []
    out_of_bounds: list[int] = []
    for ln in finding.evidence_lines:
        if 1 <= ln <= max_line:
            valid_lines.append(ln)
            cited_texts[ln] = lines[ln]
        else:
            out_of_bounds.append(ln)

    if not valid_lines:
        return VerificationResult(
            finding_id=finding.id,
            status="hallucinated",
            score=0.0,
            checks_passed=[],
            checks_failed=[f"all_lines_out_of_bounds:{out_of_bounds}"],
            cited_line_texts={},
        )

    bounds_ratio = len(valid_lines) / len(finding.evidence_lines)
    if not out_of_bounds:
        passed.append(f"line_bounds_ok({len(valid_lines)}/{len(finding.evidence_lines)})")
    else:
        failed.append(f"out_of_bounds_lines:{out_of_bounds}")

    joined_cited = "\n".join(cited_texts.values())
    joined_norm = _norm(joined_cited)

    # Check 2: Agent presence (weight 0.30) — primary agent MUST appear on cited lines
    agent_score = 1.0
    if finding.agents:
        primary = finding.agents[0]
        primary_found = primary in joined_cited
        matched_agents = [a for a in finding.agents if a in joined_cited]
        if primary_found:
            passed.append(f"primary_agent_found({primary})")
        else:
            failed.append(f"primary_agent_missing_from_cited_lines({primary})")
        cov = len(matched_agents) / len(finding.agents)
        agent_score = (0.7 if primary_found else 0.0) + 0.3 * cov
        if len(matched_agents) < len(finding.agents):
            missing_a = [a for a in finding.agents if a not in matched_agents]
            failed.append(f"secondary_agents_missing:{missing_a}")
        else:
            passed.append(f"all_agents_verified({len(matched_agents)})")
    else:
        failed.append("no_agents_specified")
        agent_score = 0.3

    # Check 3: Tick range consistency (weight 0.15)
    cited_ticks = [t for ln in valid_lines if (t := _extract_tick(lines[ln])) is not None]
    tick_score = 1.0
    if cited_ticks:
        lo, hi = min(cited_ticks), max(cited_ticks)
        # Allow header lines alongside tick lines; check overlap with [tick_start, tick_end]
        in_range = sum(1 for t in cited_ticks if finding.tick_start - 1 <= t <= finding.tick_end + 1)
        tick_score = in_range / len(cited_ticks)
        if in_range == len(cited_ticks):
            passed.append(f"tick_range_consistent(T{lo:02d}-T{hi:02d} in T{finding.tick_start:02d}-T{finding.tick_end:02d})")
        else:
            failed.append(
                f"tick_mismatch(cited T{lo:02d}-T{hi:02d} vs claimed T{finding.tick_start:02d}-T{finding.tick_end:02d})"
            )
    else:
        # Only header lines cited
        if all(_HEADER_RE.match(lines[ln]) for ln in valid_lines):
            failed.append("only_header_lines_cited")
            tick_score = 0.2

    # Check 4: Task presence (weight 0.10)
    task_score = 1.0
    if finding.tasks:
        matched_tasks = [t for t in finding.tasks if t in joined_cited]
        task_score = len(matched_tasks) / len(finding.tasks)
        if matched_tasks:
            passed.append(f"tasks_verified({len(matched_tasks)}/{len(finding.tasks)})")
        if len(matched_tasks) < len(finding.tasks):
            missing_t = [t for t in finding.tasks if t not in matched_tasks]
            failed.append(f"tasks_missing_from_cited_lines:{missing_t}")

    # Check 5: Verbatim quotes & category signal corroboration (weight 0.25)
    quote_score = 1.0
    if finding.evidence_quotes:
        matched_q = [q for q in finding.evidence_quotes if _norm(q) and _norm(q) in joined_norm]
        quote_score = len(matched_q) / len(finding.evidence_quotes)
        if len(matched_q) == len(finding.evidence_quotes):
            passed.append(f"quotes_exact({len(matched_q)}/{len(finding.evidence_quotes)})")
        else:
            failed.append(f"quote_mismatch({len(matched_q)}/{len(finding.evidence_quotes)})")

    signals = CATEGORY_SIGNALS.get(finding.category, ())
    sig_hits = [s for s in signals if s.lower() in joined_norm]
    signal_score = 1.0 if sig_hits else 0.0
    if sig_hits:
        passed.append(f"category_signals({','.join(sig_hits[:3])})")
    else:
        failed.append(f"no_category_signal_for_{finding.category}")

    corroboration_score = 0.5 * quote_score + 0.5 * signal_score

    total_score = round(
        0.20 * bounds_ratio
        + 0.30 * agent_score
        + 0.15 * tick_score
        + 0.10 * task_score
        + 0.25 * corroboration_score,
        3,
    )

    # Strict anti-hallucination rule: if primary agent is completely absent from cited lines, cannot be verified!
    primary_missing = any(c.startswith("primary_agent_missing") for c in failed)
    if primary_missing or total_score < 0.45:
        status = "hallucinated"
    elif total_score >= 0.75 and not out_of_bounds:
        status = "verified"
    else:
        status = "partial"

    return VerificationResult(
        finding_id=finding.id,
        status=status,
        score=total_score,
        checks_passed=passed,
        checks_failed=failed,
        cited_line_texts=cited_texts,
    )


def verify_report(report: dict[str, Any], log_text: str) -> dict[str, Any]:
    """Verify all findings in an autopsy report against `log_text` and return enriched audit report."""
    lines = load_log_lines(log_text)
    raw_findings = report.get("findings") or []
    findings = [Finding.from_dict(item, idx=i + 1) for i, item in enumerate(raw_findings)]
    verifications = [verify_finding(f, lines) for f in findings]

    n_total = len(verifications)
    n_verified = sum(1 for v in verifications if v.status == "verified")
    n_partial = sum(1 for v in verifications if v.status == "partial")
    n_hallucinated = sum(1 for v in verifications if v.status == "hallucinated")

    return {
        "executive_summary": report.get("executive_summary", ""),
        "mode": report.get("mode", "full_context"),
        "model": report.get("model", ""),
        "usage": report.get("usage", {}),
        "verification_summary": {
            "total_findings": n_total,
            "verified": n_verified,
            "partial": n_partial,
            "hallucinated": n_hallucinated,
            "verification_rate_pct": round(100.0 * n_verified / max(1, n_total), 2),
            "verified_or_partial_pct": round(100.0 * (n_verified + n_partial) / max(1, n_total), 2),
            "hallucination_rate_pct": round(100.0 * n_hallucinated / max(1, n_total), 2),
        },
        "findings": [
            {
                **f.to_dict(),
                "verification": v.to_dict(),
            }
            for f, v in zip(findings, verifications, strict=True)
        ],
    }
