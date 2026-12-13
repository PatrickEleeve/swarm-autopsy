"""Full-context, chunked-baseline, and multi-run consensus autopsy runners powered by SubQ Savant."""

from __future__ import annotations

import json
import re
from typing import Any

from swarm_autopsy.client import SavantClient
from swarm_autopsy.schema import AUTOPSY_JSON_SCHEMA, FINDING_CATEGORIES
from swarm_autopsy.verifier import verify_report

SYSTEM_PROMPT = f"""You are a forensic post-mortem analyst for large decentralized multi-agent coding swarms (SwarmCodeBench).
You will be given the COMPLETE chronological log of an entire multi-agent episode in one context.
Every line is prefixed with an exact 1-based line number: `L000001 | ...`.
Line types:
- `HDR`: global run metrics, list of scarce `s2` capability holders, and service DAG dependencies.
- `T## | ACT | <agent> | <action> | <status[:code]>`: an agent's action and environment result at tick T##.
  - `[HOLDING:Txxx]` means the agent emitted `wait` while actively holding a claimed task.
- `T## | EVT | <event_type> ...`: ground-truth environment events (`task_claimed`, `task_done`, `task_reclaimed`, `grant_issued`, `grant_revoked`, `txn_proposed`, `txn_committed`, `txn_dropped`, `txn_aborted`, `txn_expired`, `agent_crashed`, `lease_expired`).

Your job:
1. Identify EVERY systematic coordination failure, rogue/faulty agent, straggler, bad grant/revoke loop, sabotaged handoff, duplicate-claim contention storm, deadlock, or crash-orphan-reclaim cascade across the ENTIRE episode.
2. Connect multi-tick causal chains (e.g., Agent X claims task at T01 -> waits while holding it for multiple ticks -> downstream tasks stall -> Agent Y reclaims it at T12; or Agent Z grants capability then immediately revokes it; or a scarce `s2` holder hoards capability while `s2` tasks wait).
3. Compare ALL agents globally to distinguish systematic bad actors / stragglers from normal one-off noise—including individual agents that repeatedly fail with `denied:` claim errors tick after tick, agents that repeatedly claim-and-wait until reclaimed, agents that grant then quickly revoke capabilities, agents that drop or sabotage handoffs, and scarce `s2` holders that only wait while `s2` tasks are open.
4. For EVERY finding, cite the EXACT plain positive integer line numbers in `evidence_lines` WITHOUT any "L" prefix or leading zeros (e.g., line `L000412` -> integer `412`, NEVER `000412` or `L000412`), and copy short verbatim substrings from those exact lines into `evidence_quotes`. NEVER invent line numbers, agent IDs, or quotes. Prioritize the 8-15 highest-impact distinct findings.

Allowed categories: {", ".join(FINDING_CATEGORIES)}.
Put the primary culprit agent FIRST in `agents`.
Return strictly valid JSON matching the requested schema."""


CHUNK_MAP_SYSTEM = """You are analyzing ONE time-window slice of a larger multi-agent swarm log.
Summarize only anomalies visible inside this slice (exact agent IDs, task IDs, line numbers L######, ticks, and brief verbatim evidence).
Return JSON: {"chunk_notes": [{"agents": [...], "tasks": [...], "ticks": [start, end], "lines": [...], "summary": "..."}]}."""


CHUNK_REDUCE_SYSTEM = f"""You are synthesizing partial summaries extracted from separate time-window chunks of a swarm log.
You do NOT have the full raw log—only the per-chunk summaries below.
Produce the best possible global autopsy report in the required JSON schema.
Allowed categories: {", ".join(FINDING_CATEGORIES)}.
Put the primary culprit agent FIRST in `agents`, and cite only line numbers present in the chunk notes."""


def _parse_json_response(text: str, debug_path: Any | None = None) -> dict[str, Any]:
    if debug_path is not None:
        from pathlib import Path

        Path(debug_path).write_text(text, encoding="utf-8")
    s = text.strip()
    # Strip markdown fences if present
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", s, flags=re.DOTALL)
    if m:
        s = m.group(1)
    else:
        first = s.find("{")
        last = s.rfind("}")
        if first != -1 and last != -1 and last > first:
            s = s[first : last + 1]
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        # Recover common LLM JSON slips:
        # 1. Trailing commas
        repaired = re.sub(r",\s*([}\]])", r"\1", s)
        # 2. Control characters
        repaired = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", repaired)
        # 3. Unquoted L000412 or T05 tokens in numeric positions
        repaired = re.sub(r"([\[,:\s])[LlTt]0*(\d+)(?=[,\s\]}])", r"\1\2", repaired)
        # 4. Leading zeros on integers like [000412, 000513] (invalid JSON)
        repaired = re.sub(r"([\[,:\s])0+(\d+)(?=[,\s\]}])", r"\1\2", repaired)
        # 5. Bare NaN / Infinity
        repaired = re.sub(r"\bNaN\b", "null", repaired)
        try:
            return json.loads(repaired)
        except json.JSONDecodeError as e:
            snippet = repaired[max(0, e.pos - 120) : min(len(repaired), e.pos + 120)]
            raise RuntimeError(f"JSON parse failed at pos {e.pos}: {e.msg} | context: {snippet!r}") from e


def run_full_context_autopsy(
    log_text: str,
    client: SavantClient,
    *,
    max_output_tokens: int | None = 32768,
    reasoning_effort: str = "low",
    debug_raw_path: Any | None = None,
) -> dict[str, Any]:
    """Send the ENTIRE packed swarm log to SubQ Savant in a single long-context request."""
    user_prompt = (
        "Analyze the complete chronological swarm log below and return the structured JSON autopsy report.\n"
        "Focus on concrete, high-signal failures and systematic bad actors across the whole episode.\n\n"
        "=== BEGIN SWARM LOG ===\n"
        f"{log_text}"
        "=== END SWARM LOG ===\n"
    )
    resp = client.chat_json(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        json_schema=AUTOPSY_JSON_SCHEMA,
        max_tokens=max_output_tokens,
        reasoning_effort=reasoning_effort,
    )
    if debug_raw_path is not None:
        from pathlib import Path

        Path(debug_raw_path).write_text(resp.content, encoding="utf-8")
    if not resp.content.strip():
        raise RuntimeError(
            f"Savant returned empty content (finish_reason={resp.finish_reason}, "
            f"prompt_tokens={resp.prompt_tokens}, completion_tokens={resp.completion_tokens}, "
            f"reasoning_chars={len(resp.reasoning_content or '')}, elapsed_s={resp.elapsed_s}). "
            "Try lowering reasoning_effort or raising max_output_tokens."
        )
    parsed = _parse_json_response(resp.content)
    return {
        "mode": "full_context",
        "model": resp.model,
        "reasoning_effort": reasoning_effort,
        "executive_summary": str(parsed.get("executive_summary", "")),
        "findings": list(parsed.get("findings") or []),
        "usage": {
            "requests": 1,
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "total_tokens": resp.total_tokens,
            "cached_tokens": resp.cached_tokens,
            "finish_reason": resp.finish_reason,
            "elapsed_s": resp.elapsed_s,
            "estimated_cost_usd": resp.estimated_cost_usd,
        },
    }


def _split_log_by_ticks(log_text: str, ticks_per_chunk: int = 6) -> tuple[str, list[tuple[int, int, str]]]:
    """Split a packed line-numbered log into header + fixed tick-window chunks."""
    header_lines: list[str] = []
    by_tick: dict[int, list[str]] = {}
    tick_re = re.compile(r"^L\d+\s*\|\s*T(\d+)\s*\|")

    for line in log_text.splitlines():
        m = tick_re.match(line)
        if m:
            t = int(m.group(1))
            by_tick.setdefault(t, []).append(line)
        else:
            header_lines.append(line)

    if not by_tick:
        return "\n".join(header_lines), []

    all_ticks = sorted(by_tick.keys())
    chunks: list[tuple[int, int, str]] = []
    for i in range(0, len(all_ticks), max(1, ticks_per_chunk)):
        window = all_ticks[i : i + ticks_per_chunk]
        body: list[str] = []
        for t in window:
            body.extend(by_tick[t])
        chunks.append((window[0], window[-1], "\n".join(body)))
    return "\n".join(header_lines), chunks


def run_chunked_autopsy(
    log_text: str,
    client: SavantClient,
    *,
    ticks_per_chunk: int = 6,
    max_output_tokens: int | None = 32768,
    reasoning_effort: str = "low",
    checkpoint_dir: Any | None = None,
) -> dict[str, Any]:
    """Controlled baseline: split the exact same log into tick chunks, summarize each independently, then reduce."""
    from pathlib import Path

    ckpt_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    header, chunks = _split_log_by_ticks(log_text, ticks_per_chunk=ticks_per_chunk)
    chunk_summaries: list[dict[str, Any]] = []

    total_prompt = 0
    total_comp = 0
    total_cached = 0
    total_elapsed = 0.0
    total_cost = 0.0
    reqs = 0

    for idx, (t_lo, t_hi, body) in enumerate(chunks, start=1):
        ckpt_file = ckpt_dir / f"chunk_{idx:02d}_T{t_lo:02d}_T{t_hi:02d}.json" if ckpt_dir else None
        if ckpt_file and ckpt_file.is_file():
            saved = json.loads(ckpt_file.read_text(encoding="utf-8"))
            chunk_summaries.append(saved["summary"])
            u = saved["usage"]
            reqs += 1
            total_prompt += u["prompt_tokens"]
            total_comp += u["completion_tokens"]
            total_cached += u["cached_tokens"]
            total_elapsed += u["elapsed_s"]
            total_cost += u["estimated_cost_usd"]
            print(f"[chunk {idx}/{len(chunks)} T{t_lo:02d}-T{t_hi:02d}] loaded from checkpoint", flush=True)
            continue

        prompt = (
            f"Header (for context):\n{header[:4000]}\n\n"
            f"Chunk {idx}/{len(chunks)} covering ticks T{t_lo:02d}..T{t_hi:02d}:\n"
            f"{body}\n"
        )
        resp = client.chat_json(
            system_prompt=CHUNK_MAP_SYSTEM,
            user_prompt=prompt,
            json_schema=None,
            max_tokens=16384,
            reasoning_effort=reasoning_effort,
        )
        reqs += 1
        total_prompt += resp.prompt_tokens
        total_comp += resp.completion_tokens
        total_cached += resp.cached_tokens
        total_elapsed += resp.elapsed_s
        total_cost += resp.estimated_cost_usd
        try:
            notes = _parse_json_response(resp.content)
        except Exception:
            notes = {"raw_note": resp.content[:2500]}
        item = {"chunk": idx, "ticks": [t_lo, t_hi], "data": notes}
        chunk_summaries.append(item)
        print(
            f"[chunk {idx}/{len(chunks)} T{t_lo:02d}-T{t_hi:02d}] "
            f"prompt={resp.prompt_tokens:,} cached={resp.cached_tokens:,} comp={resp.completion_tokens:,} "
            f"cost=${resp.estimated_cost_usd:.4f} elapsed={resp.elapsed_s}s",
            flush=True,
        )
        if ckpt_file:
            ckpt_file.write_text(
                json.dumps(
                    {
                        "summary": item,
                        "usage": {
                            "prompt_tokens": resp.prompt_tokens,
                            "completion_tokens": resp.completion_tokens,
                            "cached_tokens": resp.cached_tokens,
                            "elapsed_s": resp.elapsed_s,
                            "estimated_cost_usd": resp.estimated_cost_usd,
                        },
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    reduce_prompt = (
        f"Header:\n{header[:4000]}\n\n"
        "Per-chunk summaries from the map stage:\n"
        + json.dumps(chunk_summaries, indent=2)
    )
    red_resp = None
    parsed = None
    last_parse_err: Exception | None = None
    for red_attempt in range(2):
        red_resp = client.chat_json(
            system_prompt=CHUNK_REDUCE_SYSTEM,
            user_prompt=reduce_prompt,
            json_schema=AUTOPSY_JSON_SCHEMA,
            max_tokens=max_output_tokens,
            reasoning_effort=reasoning_effort,
        )
        reqs += 1
        total_prompt += red_resp.prompt_tokens
        total_comp += red_resp.completion_tokens
        total_cached += red_resp.cached_tokens
        total_elapsed += red_resp.elapsed_s
        total_cost += red_resp.estimated_cost_usd
        if ckpt_dir:
            (ckpt_dir / f"reduce_raw_attempt{red_attempt + 1}.txt").write_text(red_resp.content, encoding="utf-8")
        if not red_resp.content.strip():
            last_parse_err = RuntimeError(
                f"Savant chunk-reduce returned empty content (finish_reason={red_resp.finish_reason}, "
                f"completion_tokens={red_resp.completion_tokens})."
            )
            continue
        try:
            parsed = _parse_json_response(red_resp.content)
            break
        except Exception as e:
            last_parse_err = e
            print(f"[chunk reduce attempt {red_attempt + 1}] JSON parse failed ({e}); retrying once...", flush=True)

    if parsed is None or red_resp is None:
        raise RuntimeError(f"Chunk reduce failed after retries: {last_parse_err}") from last_parse_err

    return {
        "mode": f"chunked_t{ticks_per_chunk}",
        "model": red_resp.model,
        "executive_summary": str(parsed.get("executive_summary", "")),
        "findings": list(parsed.get("findings") or []),
        "usage": {
            "requests": reqs,
            "num_chunks": len(chunks),
            "ticks_per_chunk": ticks_per_chunk,
            "prompt_tokens": total_prompt,
            "completion_tokens": total_comp,
            "total_tokens": total_prompt + total_comp,
            "cached_tokens": total_cached,
            "elapsed_s": round(total_elapsed, 2),
            "estimated_cost_usd": round(total_cost, 6),
        },
    }


def run_consensus_autopsy(
    log_text: str,
    client: SavantClient,
    *,
    runs: int = 3,
    min_agreement: int = 2,
    reasoning_effort: str = "low",
) -> dict[str, Any]:
    """Run full-context autopsy K times (temperature=1 stability check) and compute consensus verified findings."""
    run_reports: list[dict[str, Any]] = []
    agent_hits: dict[str, int] = {}
    best_finding_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    key_counts: dict[tuple[str, str], int] = {}

    for _ in range(max(1, runs)):
        raw = run_full_context_autopsy(log_text, client, reasoning_effort=reasoning_effort)
        verified = verify_report(raw, log_text)
        run_reports.append(verified)
        seen_in_run: set[tuple[str, str]] = set()
        seen_agents: set[str] = set()
        for f in verified["findings"]:
            if f["verification"]["status"] == "hallucinated":
                continue
            primary = f["agents"][0] if f["agents"] else "unknown"
            key = (primary, f["category"])
            if primary not in seen_agents:
                agent_hits[primary] = agent_hits.get(primary, 0) + 1
                seen_agents.add(primary)
            if key not in seen_in_run:
                key_counts[key] = key_counts.get(key, 0) + 1
                seen_in_run.add(key)
            prev = best_finding_by_key.get(key)
            if prev is None or f["verification"]["score"] > prev["verification"]["score"]:
                best_finding_by_key[key] = f

    consensus_findings = [
        {**best_finding_by_key[k], "consensus_runs": cnt, "total_runs": runs}
        for k, cnt in sorted(key_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if cnt >= min(min_agreement, runs)
    ]

    return {
        "mode": f"full_context_consensus_x{runs}",
        "runs": runs,
        "min_agreement": min_agreement,
        "culprit_stability": dict(sorted(agent_hits.items(), key=lambda kv: (-kv[1], kv[0]))),
        "consensus_findings": consensus_findings,
        "per_run_summaries": [
            {
                "run": i + 1,
                "usage": r["usage"],
                "verification_summary": r["verification_summary"],
            }
            for i, r in enumerate(run_reports)
        ],
        "individual_runs": run_reports,
    }
