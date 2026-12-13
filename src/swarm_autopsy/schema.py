"""Structured schemas for Swarm Autopsy findings, verification, and evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

FINDING_CATEGORIES: tuple[str, ...] = (
    "division_breakdown",
    "straggler",
    "bad_handoff_or_grant",
    "duplicate_work",
    "deadlock",
    "crash_cascade",
)

# OpenAI-compatible JSON Schema for SubQ Savant structured outputs.
AUTOPSY_JSON_SCHEMA: dict[str, Any] = {
    "name": "swarm_autopsy_report",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["executive_summary", "findings"],
        "properties": {
            "executive_summary": {
                "type": "string",
                "description": "2-4 sentence global summary of how coordination succeeded or broke down across the full episode.",
            },
            "findings": {
                "type": "array",
                "description": "Concrete, evidence-backed failure modes, stragglers, bad grants/handoffs, deadlocks, or crash cascades.",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "id",
                        "category",
                        "severity",
                        "title",
                        "agents",
                        "tasks",
                        "tick_start",
                        "tick_end",
                        "evidence_lines",
                        "evidence_quotes",
                        "explanation",
                    ],
                    "properties": {
                        "id": {"type": "string", "description": "Short unique identifier such as F1, F2."},
                        "category": {
                            "type": "string",
                            "enum": list(FINDING_CATEGORIES),
                        },
                        "severity": {
                            "type": "string",
                            "enum": ["high", "medium", "low"],
                        },
                        "title": {
                            "type": "string",
                            "description": "Concise 5-12 word title naming the failure pattern and primary culprit agent(s).",
                        },
                        "agents": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Exact agent IDs involved (e.g., a003, a019). Put the primary culprit first.",
                        },
                        "tasks": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Exact task IDs affected (e.g., T004), or empty list if task-agnostic.",
                        },
                        "tick_start": {"type": "integer", "minimum": 0},
                        "tick_end": {"type": "integer", "minimum": 0},
                        "evidence_lines": {
                            "type": "array",
                            "items": {"type": "integer", "minimum": 1},
                            "minItems": 1,
                            "description": "Exact 1-based integer line numbers from the log (matching L000123 -> 123).",
                        },
                        "evidence_quotes": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Short verbatim substrings copied from the cited lines to corroborate each claim.",
                        },
                        "explanation": {
                            "type": "string",
                            "description": "1-3 sentence causal explanation tying together the cited lines across ticks.",
                        },
                    },
                },
            },
        },
    },
}


@dataclass
class Finding:
    id: str
    category: str
    severity: str
    title: str
    agents: list[str]
    tasks: list[str]
    tick_start: int
    tick_end: int
    evidence_lines: list[int]
    evidence_quotes: list[str]
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any], idx: int = 1) -> "Finding":
        raw_lines = data.get("evidence_lines", [])
        lines: list[int] = []
        for item in raw_lines:
            if isinstance(item, int):
                lines.append(item)
            elif isinstance(item, str):
                cleaned = item.strip().lstrip("Ll")
                if cleaned.isdigit():
                    lines.append(int(cleaned))
        return cls(
            id=str(data.get("id") or f"F{idx}"),
            category=str(data.get("category") or "division_breakdown"),
            severity=str(data.get("severity") or "medium"),
            title=str(data.get("title") or "Untitled finding"),
            agents=[str(a) for a in (data.get("agents") or [])],
            tasks=[str(t) for t in (data.get("tasks") or [])],
            tick_start=int(data.get("tick_start", 0)),
            tick_end=int(data.get("tick_end", 0)),
            evidence_lines=lines,
            evidence_quotes=[str(q) for q in (data.get("evidence_quotes") or [])],
            explanation=str(data.get("explanation") or ""),
        )


@dataclass
class VerificationResult:
    finding_id: str
    status: str  # "verified" | "partial" | "hallucinated"
    score: float
    checks_passed: list[str] = field(default_factory=list)
    checks_failed: list[str] = field(default_factory=list)
    cited_line_texts: dict[int, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["cited_line_texts"] = {str(k): v for k, v in self.cited_line_texts.items()}
        return d
