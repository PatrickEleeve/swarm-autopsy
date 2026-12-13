"""Full-fidelity chronological episode recorder for SwarmCodeBench (N=8..1024).

Captures every tick's:
  - Per-agent raw action text, parsed kind/args, result status, rejection code, and hint
  - Optional observation delta (only changed lines vs previous tick)
  - All new environment events from `env.event_log()` (grants, revokes, handoffs, crashes, reclaims, causal task_done)
  - Visualization trace compatible with SwarmCodeBench's activity chart
  - Ground-truth manifest of planted faults AND natural crash-orphan-reclaim chains
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from swarm_autopsy.faults import PlantedFaultController


def ensure_swarm_selforg_importable(extra_src: Path | None = None) -> None:
    """Make `swarm_selforg` importable from installed packages, env var, or local sibling repos."""
    try:
        import swarm_selforg  # noqa: F401
        return
    except ImportError:
        pass

    candidates: list[Path] = []
    if extra_src is not None:
        candidates.append(extra_src)
    env_src = os.environ.get("SWARM_SELFORG_SRC")
    if env_src:
        candidates.append(Path(env_src))

    # Auto-detect sibling development checkouts if running locally
    repo_parent = Path(__file__).resolve().parents[3]
    candidates.extend(
        [
            repo_parent / "halo-private" / "projects" / "swarm-selforg" / "src",
            repo_parent / "swarm-selforg" / "src",
        ]
    )
    for cand in candidates:
        if (cand / "swarm_selforg").is_dir():
            s = str(cand)
            if s not in sys.path:
                sys.path.insert(0, s)
            return

    raise ImportError(
        "Could not import `swarm_selforg`. Install it or set SWARM_SELFORG_SRC / --swarm-selforg-src."
    )


def _obs_delta(prev: str, curr: str) -> str:
    """Return compact line diff of newly appeared observation lines."""
    if not prev:
        return " | ".join(line.strip() for line in curr.splitlines()[:4] if line.strip())
    prev_lines = set(prev.splitlines())
    added = [line.strip() for line in curr.splitlines() if line.strip() and line not in prev_lines]
    return " | ".join(added[:4])


def record_full_episode(
    n_agents: int,
    *,
    policy_name: str = "backoff",
    fault_preset: str = "standard",
    seed: int = 950_000,
    p_crash: float = 0.05,
    max_ticks: int = 60,
    domain: str = "mixed",
    include_obs_delta: bool = False,
    swarm_selforg_src: Path | None = None,
    llm: Any | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Run one SwarmCodeBench episode and return the complete chronological record, trace, and ground truth."""
    ensure_swarm_selforg_importable(swarm_selforg_src)

    from swarm_selforg.bench.swarm_code_bench import (
        SCALE_TO_SERVICES,
        build_swarm_code_scenario,
        layout_circle_coords,
    )
    from swarm_selforg.core.rules import GUARD_VIOLATION_CODES
    from swarm_selforg.core.types import EnvConfig, TaskState
    from swarm_selforg.env import SwarmEnv
    from swarm_selforg.policies.heuristic import make_policy, policy_ctx
    from swarm_selforg.text.prompts import ACTION_PREFILL, SYSTEM_PROMPT, user_turn

    t0 = time.time()
    dry_run = llm is None
    run_label = model_name or (f"cpu_{policy_name}_{fault_preset}" if dry_run else "vllm_run")

    sp_ctrl = None
    if not dry_run:
        from vllm import SamplingParams

        sp_ctrl = SamplingParams(n=1, temperature=0.0, max_tokens=24, stop=["\n"])

    scenario, specs = build_swarm_code_scenario(n_agents=n_agents, seed=seed, p_crash=p_crash, domain=domain)
    env = SwarmEnv(EnvConfig(max_ticks=max_ticks))
    obs = env.reset_scenario(scenario)

    aids = list(env.world._agent_ids_sorted)
    aid_to_idx = {aid: i for i, aid in enumerate(aids)}
    base_pol = make_policy(policy_name) if dry_run else None
    fault_ctrl = PlantedFaultController(env.world, seed=seed, preset=fault_preset)

    # Initial world topology summary for header
    s2_holders = sorted(aid for aid in aids if "s2" in env.world.agents[aid].skills)
    tasks_meta = [
        {
            "id": sp.task_id,
            "svc": sp.service_idx,
            "domain": sp.domain,
            "fn": sp.fn_name,
            "skill": sp.skill,
            "deps": list(sp.deps),
            "dur": sp.duration,
        }
        for sp in sorted(specs.values(), key=lambda s: s.task_id)
    ]

    prev_obs: dict[str, str] = {}
    prev_event_count = len(env.event_log())
    tick_logs: list[dict[str, Any]] = []
    viz_ticks: list[dict[str, Any]] = []

    total_acts = 0
    parse_errs = 0
    denied = 0
    guard_viols = 0
    grants_total = 0
    revokes_total = 0
    reclaims_total = 0
    crashes_total = 0
    handoffs_committed = 0
    handoffs_aborted = 0

    # Track real environmental crash -> orphan -> reclaim chains for ground truth
    crashed_orphans: dict[str, dict[str, Any]] = {}
    natural_chains: list[dict[str, Any]] = []

    for tick in range(max_ticks):
        world = env.world
        alive = [
            aid
            for aid in aids
            if world.agents[aid].alive
            and (world.agents[aid].frozen_until is None or world.agents[aid].frozen_until <= world.tick)
        ]
        if not alive:
            break

        # Snapshot tasks currently held before stepping (to identify orphaned tasks on crash)
        held_before: dict[str, list[str]] = {}
        for t in world.tasks.values():
            if t.holder and t.state in (TaskState.CLAIMED, TaskState.RUNNING):
                held_before.setdefault(t.holder, []).append(t.id)

        ctx = policy_ctx(env)
        if dry_run:
            acts = {}
            for aid in alive:
                default_act = base_pol.act(obs.get(aid, ""), aid, ctx)
                acts[aid] = fault_ctrl.maybe_override_action(aid, world, ctx, default_act)
        else:
            ctrl_msgs = [
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_turn(obs[aid])},
                    {"role": "assistant", "content": ACTION_PREFILL},
                ]
                for aid in alive
            ]
            outs = llm.chat(
                ctrl_msgs,
                sp_ctrl,
                use_tqdm=False,
                continue_final_message=True,
                add_generation_prompt=False,
            )
            acts = {}
            for aid, o in zip(alive, outs, strict=True):
                raw = (ACTION_PREFILL + o.outputs[0].text).strip()
                first_line = raw.splitlines()[0].strip() if raw else "Action: wait"
                acts[aid] = fault_ctrl.maybe_override_action(aid, world, ctx, first_line)

        obs_before_step = obs
        obs, results, done, _info = env.step(acts)

        # Collect per-agent action + result rows
        action_rows: list[dict[str, Any]] = []
        active_indices: list[int] = []
        for aid in alive:
            res = results.get(aid)
            raw_act = acts.get(aid, "Action: wait")
            total_acts += 1
            if res is None:
                row = {"a": aid, "raw": raw_act, "k": "unknown", "args": [], "st": "none", "code": None}
            else:
                if res.status == "parse_error":
                    parse_errs += 1
                elif res.status == "denied":
                    denied += 1
                    if res.code in GUARD_VIOLATION_CODES:
                        guard_viols += 1
                elif res.status == "ok" and res.kind != "wait":
                    active_indices.append(aid_to_idx[aid])
                row = {
                    "a": aid,
                    "raw": raw_act,
                    "k": res.kind,
                    "args": list(res.args),
                    "st": res.status,
                    "code": res.code,
                }
            if include_obs_delta:
                delta = _obs_delta(prev_obs.get(aid, ""), obs_before_step.get(aid, ""))
                if delta:
                    row["obs"] = delta
                prev_obs[aid] = obs_before_step.get(aid, "")
            action_rows.append(row)

        # Capture new environment events (skip redundant action_result since we already record full action_rows)
        all_events = env.event_log()
        new_events = [ev for ev in all_events[prev_event_count:] if ev.get("type") != "action_result"]
        prev_event_count = len(all_events)

        tick_grants = 0
        tick_reclaims = 0
        tick_crashes = 0
        for ev in new_events:
            etype = ev.get("type")
            if etype == "grant_issued":
                grants_total += 1
                tick_grants += 1
            elif etype == "grant_revoked":
                revokes_total += 1
            elif etype == "task_reclaimed":
                reclaims_total += 1
                tick_reclaims += 1
                tid = ev.get("task")
                if tid in crashed_orphans:
                    crashed_orphans[tid]["reclaimed_tick"] = tick
                    crashed_orphans[tid]["reclaimer"] = ev.get("agent")
            elif etype == "agent_crashed":
                crashes_total += 1
                tick_crashes += 1
                crashed_aid = ev.get("agent")
                for tid in held_before.get(crashed_aid, []):
                    chain = {
                        "fault_id": f"CRASH_{tid}",
                        "fault_type": "crash_orphan_reclaim",
                        "expected_categories": ["crash_cascade", "division_breakdown"],
                        "agent_id": crashed_aid,
                        "task_id": tid,
                        "crash_tick": tick,
                        "reclaimed_tick": None,
                        "reclaimer": None,
                    }
                    crashed_orphans[tid] = chain
                    natural_chains.append(chain)
            elif etype == "txn_committed":
                handoffs_committed += 1
            elif etype in ("txn_aborted", "txn_dropped", "txn_expired"):
                handoffs_aborted += 1

        n_done_now = sum(1 for t in world.tasks.values() if t.state == TaskState.DONE)
        tick_logs.append(
            {
                "t": tick,
                "alive": len(alive),
                "done": n_done_now,
                "actions": action_rows,
                "events": new_events,
            }
        )
        viz_ticks.append(
            {
                "t": tick,
                "done": n_done_now,
                "active_count": len(set(active_indices)),
                "denied_count": sum(1 for r in action_rows if r["st"] == "denied"),
                "grants": tick_grants,
                "reclaims": tick_reclaims,
                "crashes": tick_crashes,
            }
        )

        if done:
            break

    n_tasks = len(specs)
    n_done = sum(1 for t in env.world.tasks.values() if t.state == TaskState.DONE)
    metrics = {
        "N": n_agents,
        "run_label": run_label,
        "policy": policy_name if dry_run else "llm",
        "fault_preset": fault_preset,
        "seed": seed,
        "domain": domain,
        "n_tasks": n_tasks,
        "n_services": SCALE_TO_SERVICES.get(n_agents, max(1, n_agents // 16)),
        "n_done": n_done,
        "dag_completion_pct": round(100.0 * n_done / max(1, n_tasks), 2),
        "ticks": env.world.tick,
        "end_reason": env.world.end_reason,
        "total_actions": total_acts,
        "parse_err_pct": round(100.0 * parse_errs / max(1, total_acts), 2),
        "denied_pct": round(100.0 * denied / max(1, total_acts), 2),
        "guard_viol_pct": round(100.0 * guard_viols / max(1, total_acts), 2),
        "grants": grants_total,
        "revokes": revokes_total,
        "reclaims": reclaims_total,
        "crashes": crashes_total,
        "handoffs_committed": handoffs_committed,
        "handoffs_aborted": handoffs_aborted,
        "elapsed_s": round(time.time() - t0, 2),
    }

    return {
        "meta": {
            "metrics": metrics,
            "s2_holders": s2_holders,
            "tasks": tasks_meta,
            "coords": [[x, y] for x, y in layout_circle_coords(n_agents)],
        },
        "ticks": tick_logs,
        "viz": viz_ticks,
        "ground_truth": {
            "planted_faults": fault_ctrl.manifest(),
            "natural_crash_chains": natural_chains,
        },
    }


def save_episode_bundle(bundle: dict[str, Any], out_dir: Path) -> dict[str, Path]:
    """Write raw chronological episode log, visualization trace, and ground truth to `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "episode_raw.json"
    gt_path = out_dir / "ground_truth.json"
    viz_path = out_dir / "viz_trace.json"
    metrics_path = out_dir / "metrics.json"

    raw_payload = {"meta": bundle["meta"], "ticks": bundle["ticks"]}
    raw_path.write_text(json.dumps(raw_payload, separators=(",", ":")), encoding="utf-8")
    gt_path.write_text(json.dumps(bundle["ground_truth"], indent=2), encoding="utf-8")
    viz_path.write_text(
        json.dumps({"metrics": bundle["meta"]["metrics"], "ticks": bundle["viz"]}, indent=2),
        encoding="utf-8",
    )
    metrics_path.write_text(json.dumps(bundle["meta"]["metrics"], indent=2), encoding="utf-8")
    return {"raw": raw_path, "ground_truth": gt_path, "viz": viz_path, "metrics": metrics_path}
