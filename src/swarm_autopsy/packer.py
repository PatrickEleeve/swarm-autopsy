"""Compact chronological log packer with token estimation and automatic budget degradation."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class PackStats:
    level_used: int
    level_name: str
    num_lines: int
    num_chars: int
    estimated_tokens: int
    token_method: str
    max_tokens: int
    ticks: int
    n_agents: int
    n_tasks: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def count_tokens(text: str) -> tuple[int, str]:
    """Count tokens using tiktoken (cl100k_base) when available, else calibrated BPE heuristic."""
    try:
        import tiktoken  # type: ignore

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text)), "tiktoken:cl100k_base"
    except Exception:
        # Calibrated against SubQ Savant tokenizer on pipe-delimited logs (~2.5-3.0 chars/tok).
        return int(math.ceil(len(text) / 2.7)), "heuristic:chars/2.7"


def _format_event(ev: dict[str, Any]) -> str:
    etype = str(ev.get("type", "event"))
    parts = [etype]
    for k, v in ev.items():
        if k in ("type", "tick", "scenario_json", "env_cfg"):
            continue
        if isinstance(v, list):
            if not v:
                continue
            val = ",".join(str(x) for x in v[:8])
        elif isinstance(v, dict):
            continue
        else:
            val = str(v)
        parts.append(f"{k}={val}")
    return " ".join(parts)


def _format_action(row: dict[str, Any], include_obs: bool) -> str:
    aid = row["a"]
    kind = row["k"]
    args = row.get("args") or []
    st = row.get("st", "ok")
    code = row.get("code")
    act_str = kind if not args else f"{kind} {' '.join(str(x) for x in args)}"
    st_str = f"{st}:{code}" if code else st
    line = f"{aid} | {act_str} | {st_str}"
    if include_obs and row.get("obs"):
        line += f" | obs={row['obs'][:140]}"
    return line


def _render_at_level(raw: dict[str, Any], level: int) -> str:
    """Render raw episode dict to 1-based line-numbered text at degradation level 0..3.

    Level 0: full actions (incl. all waits) + obs deltas + all events
    Level 1: full actions (incl. all waits) + all events (no obs deltas)
    Level 2: all non-wait actions + waits by task-holders / s2-holders + all events + wait summary w/ agent list
    Level 3: all non-wait actions + waits by task-holders / s2-holders + all events + compact wait count only
    """
    meta = raw["meta"]
    metrics = meta["metrics"]
    s2_holders = set(meta.get("s2_holders") or [])
    ticks = raw["ticks"]

    include_obs = level == 0
    collapse_idle_waits = level >= 2
    omit_wait_agent_list = level >= 3

    body_lines: list[str] = []

    # Header lines (part of the numbered log so Savant can cite initial topology too)
    body_lines.append(
        "HDR | "
        f"N={metrics['N']} tasks={metrics['n_tasks']} services={metrics['n_services']} "
        f"ticks={metrics['ticks']} dag_done={metrics['n_done']}/{metrics['n_tasks']} "
        f"({metrics['dag_completion_pct']}%) end={metrics['end_reason']} "
        f"grants={metrics['grants']} revokes={metrics['revokes']} reclaims={metrics['reclaims']} "
        f"crashes={metrics['crashes']} denied_pct={metrics['denied_pct']}%"
    )
    body_lines.append(f"HDR | scarce_s2_holders({len(s2_holders)})=" + ",".join(sorted(s2_holders)))

    # Compact DAG dependency map (grouped by service so Savant knows upstream/downstream dependencies)
    tasks_meta = meta.get("tasks") or []
    by_svc: dict[int, list[str]] = {}
    for tm in tasks_meta:
        deps = ",".join(tm["deps"]) if tm["deps"] else "-"
        by_svc.setdefault(int(tm["svc"]), []).append(f"{tm['id']}({tm['skill']}|deps:{deps})")
    for svc_idx in sorted(by_svc):
        body_lines.append(f"HDR | DAG svc{svc_idx}: " + " -> ".join(by_svc[svc_idx]))

    # Track active task holders across ticks so wait-compression NEVER hides a task-holder stalling!
    current_holders: dict[str, set[str]] = {}  # agent_id -> set of task_ids

    for t_rec in ticks:
        t = int(t_rec["t"])
        t_tag = f"T{t:02d}"
        idle_waiters: list[str] = []

        for row in t_rec["actions"]:
            aid = row["a"]
            is_wait = row["k"] == "wait" and row.get("st") == "ok"
            holds_task = bool(current_holders.get(aid))
            is_scarce = aid in s2_holders

            if is_wait and collapse_idle_waits and not holds_task and not is_scarce:
                idle_waiters.append(aid)
                continue

            suffix = ""
            if is_wait and holds_task:
                suffix = f" [HOLDING:{','.join(sorted(current_holders[aid]))}]"

            body_lines.append(f"{t_tag} | ACT | {_format_action(row, include_obs=include_obs)}{suffix}")

        if idle_waiters:
            if omit_wait_agent_list:
                body_lines.append(f"{t_tag} | WAIT_SUMMARY | idle_wait_count={len(idle_waiters)}")
            else:
                preview = ",".join(idle_waiters[:24])
                more = f",...(+{len(idle_waiters) - 24})" if len(idle_waiters) > 24 else ""
                body_lines.append(
                    f"{t_tag} | WAIT_SUMMARY | idle_wait_count={len(idle_waiters)} agents={preview}{more}"
                )

        for ev in t_rec["events"]:
            etype = ev.get("type")
            body_lines.append(f"{t_tag} | EVT | {_format_event(ev)}")
            # Update live holder tracker from ground-truth environment events
            if etype == "task_claimed":
                tid = str(ev.get("task"))
                for s in current_holders.values():
                    s.discard(tid)
                current_holders.setdefault(str(ev.get("agent")), set()).add(tid)
            elif etype in ("task_done", "task_released", "lease_expired", "task_expired"):
                tid = str(ev.get("task"))
                for s in current_holders.values():
                    s.discard(tid)
            elif etype == "task_reclaimed":
                tid = str(ev.get("task"))
                for s in current_holders.values():
                    s.discard(tid)
                current_holders.setdefault(str(ev.get("agent")), set()).add(tid)
            elif etype == "txn_committed":
                tid = str(ev.get("task"))
                for s in current_holders.values():
                    s.discard(tid)
                if ev.get("target"):
                    current_holders.setdefault(str(ev.get("target")), set()).add(tid)
            elif etype == "agent_crashed":
                crashed_aid = str(ev.get("agent"))
                current_holders.pop(crashed_aid, None)

    # Prefix strictly with 1-based line numbers L000001..LNNNNNN
    width = max(6, len(str(len(body_lines))))
    numbered = [f"L{i:0{width}d} | {line}" for i, line in enumerate(body_lines, start=1)]
    return "\n".join(numbered) + "\n"


LEVEL_NAMES = {
    0: "full_with_obs",
    1: "full_no_obs",
    2: "collapse_idle_waits",
    3: "collapse_idle_waits_compact",
}


def pack_episode(
    raw: dict[str, Any],
    *,
    max_tokens: int = 3_500_000,
    min_level: int = 1,
) -> tuple[str, PackStats]:
    """Pack raw episode into compact line-numbered log, degrading automatically if over `max_tokens`."""
    metrics = raw["meta"]["metrics"]
    chosen_text = ""
    chosen_level = min_level
    chosen_tokens = 0
    chosen_method = ""

    for level in range(max(0, min_level), 4):
        text = _render_at_level(raw, level)
        toks, method = count_tokens(text)
        chosen_text = text
        chosen_level = level
        chosen_tokens = toks
        chosen_method = method
        if toks <= max_tokens:
            break

    stats = PackStats(
        level_used=chosen_level,
        level_name=LEVEL_NAMES[chosen_level],
        num_lines=chosen_text.count("\n"),
        num_chars=len(chosen_text),
        estimated_tokens=chosen_tokens,
        token_method=chosen_method,
        max_tokens=max_tokens,
        ticks=int(metrics["ticks"]),
        n_agents=int(metrics["N"]),
        n_tasks=int(metrics["n_tasks"]),
    )
    return chosen_text, stats


def pack_file(raw_path: Path, out_log_path: Path, *, max_tokens: int = 3_500_000, min_level: int = 1) -> PackStats:
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    packed_text, stats = pack_episode(raw, max_tokens=max_tokens, min_level=min_level)
    out_log_path.parent.mkdir(parents=True, exist_ok=True)
    out_log_path.write_text(packed_text, encoding="utf-8")
    stats_path = out_log_path.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats.to_dict(), indent=2), encoding="utf-8")
    return stats
