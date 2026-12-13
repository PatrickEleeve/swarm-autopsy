"""CLI entrypoint for Swarm Autopsy.

Subcommands:
  record   - Record a full-fidelity SwarmCodeBench episode (with optional planted faults) on CPU
  pack     - Pack raw episode JSON into a line-numbered chronological log & count tokens
  autopsy  - Run SubQ Savant autopsy (full-context, chunked baseline, or multi-run consensus) + verify
  verify   - Deterministically verify an existing JSON autopsy report against a packed log
  eval     - Evaluate a verified autopsy report against ground_truth.json
  compare  - Run both full-context Savant and chunked baseline on the same log & compare recall
  report   - Render an interactive single-file HTML report
  pipeline - End-to-end single-command run: record -> pack -> autopsy -> verify -> eval -> report
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from swarm_autopsy.autopsy import run_chunked_autopsy, run_consensus_autopsy, run_full_context_autopsy
from swarm_autopsy.client import SavantClient
from swarm_autopsy.evaluator import compare_evaluations, evaluate_against_ground_truth
from swarm_autopsy.packer import pack_file
from swarm_autopsy.recorder import record_full_episode, save_episode_bundle
from swarm_autopsy.report import write_html_report
from swarm_autopsy.verifier import verify_report


def _cmd_record(args: argparse.Namespace) -> int:
    bundle = record_full_episode(
        n_agents=args.n_agents,
        policy_name=args.policy,
        fault_preset=args.faults,
        seed=args.seed,
        p_crash=args.p_crash,
        max_ticks=args.max_ticks,
        domain=args.domain,
        include_obs_delta=args.obs_delta,
        swarm_selforg_src=args.swarm_selforg_src,
    )
    out_dir = Path(args.out_dir)
    paths = save_episode_bundle(bundle, out_dir)
    m = bundle["meta"]["metrics"]
    gt = bundle["ground_truth"]
    print(
        f"[record] N={m['N']} policy={m['policy']} faults={m['fault_preset']} "
        f"DAG={m['dag_completion_pct']}% ticks={m['ticks']} crashes={m['crashes']} "
        f"reclaims={m['reclaims']} grants={m['grants']} revokes={m['revokes']} "
        f"planted={len(gt['planted_faults'])} natural_crash_chains={len(gt['natural_crash_chains'])} "
        f"({m['elapsed_s']}s)"
    )
    print(f"Saved bundle -> {paths['raw'].parent}")
    return 0


def _cmd_pack(args: argparse.Namespace) -> int:
    stats = pack_file(
        Path(args.raw_json),
        Path(args.out_log),
        max_tokens=args.max_tokens,
        min_level=args.min_level,
    )
    print(
        f"[pack] level={stats.level_used} ({stats.level_name}) "
        f"lines={stats.num_lines:,} chars={stats.num_chars:,} "
        f"tokens~={stats.estimated_tokens:,} ({stats.token_method}) -> {args.out_log}"
    )
    return 0


def _cmd_autopsy(args: argparse.Namespace) -> int:
    log_path = Path(args.log)
    log_text = log_path.read_text(encoding="utf-8")
    client = SavantClient(model=args.model)

    if args.mode == "full":
        raw_rep = run_full_context_autopsy(
            log_text, client, max_output_tokens=args.max_output_tokens, reasoning_effort=args.reasoning_effort
        )
        verified = verify_report(raw_rep, log_text)
    elif args.mode == "chunked":
        raw_rep = run_chunked_autopsy(
            log_text,
            client,
            ticks_per_chunk=args.chunk_ticks,
            max_output_tokens=args.max_output_tokens,
            reasoning_effort=args.reasoning_effort,
        )
        verified = verify_report(raw_rep, log_text)
    elif args.mode == "consensus":
        verified = run_consensus_autopsy(
            log_text,
            client,
            runs=args.runs,
            min_agreement=args.min_agreement,
            reasoning_effort=args.reasoning_effort,
        )
    else:
        raise ValueError(f"Unknown mode: {args.mode}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(verified, indent=2), encoding="utf-8")

    if "verification_summary" in verified:
        vs = verified["verification_summary"]
        u = verified.get("usage", {})
        print(
            f"[autopsy:{verified['mode']}] verified={vs['verified']}/{vs['total_findings']} "
            f"partial={vs['partial']} hallucinated={vs['hallucinated']} "
            f"prompt_tok={u.get('prompt_tokens', 0):,} comp_tok={u.get('completion_tokens', 0):,} "
            f"cost=${u.get('estimated_cost_usd', 0):.4f} elapsed={u.get('elapsed_s', 0)}s -> {out_path}"
        )
    else:
        print(
            f"[autopsy:consensus] runs={verified['runs']} consensus_findings={len(verified['consensus_findings'])} -> {out_path}"
        )
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    log_text = Path(args.log).read_text(encoding="utf-8")
    verified = verify_report(report, log_text)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(verified, indent=2), encoding="utf-8")
    vs = verified["verification_summary"]
    print(
        f"[verify] verified={vs['verified']}/{vs['total_findings']} ({vs['verification_rate_pct']}%) "
        f"partial={vs['partial']} hallucinated={vs['hallucinated']} -> {out}"
    )
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    verified = json.loads(Path(args.verified_report).read_text(encoding="utf-8"))
    gt = json.loads(Path(args.ground_truth).read_text(encoding="utf-8"))
    ev = evaluate_against_ground_truth(verified, gt, allow_partial=not args.strict_verified)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(ev, indent=2), encoding="utf-8")
    pf = ev["planted_faults"]
    cr = ev["natural_crash_chains"]
    print(
        f"[eval:{ev['mode']}] planted_recall={pf['found']}/{pf['total']} ({pf['recall_pct']}%) "
        f"strict_cat={pf['found_with_category_match']}/{pf['total']} "
        f"crash_chains={cr['found']}/{cr['total']}"
    )
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    log_text = Path(args.log).read_text(encoding="utf-8")
    gt = json.loads(Path(args.ground_truth).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    client = SavantClient(model=args.model)

    full_ver_path = out_dir / "full_verified.json"
    full_eval_path = out_dir / "full_eval.json"
    if full_ver_path.is_file() and full_eval_path.is_file():
        full_ver = json.loads(full_ver_path.read_text(encoding="utf-8"))
        full_eval = json.loads(full_eval_path.read_text(encoding="utf-8"))
        print(f"[compare] Loaded cached full-context result from {full_ver_path}", flush=True)
    else:
        full_raw = run_full_context_autopsy(
            log_text,
            client,
            reasoning_effort=args.reasoning_effort,
            debug_raw_path=out_dir / "full_raw_response.txt",
        )
        full_ver = verify_report(full_raw, log_text)
        full_eval = evaluate_against_ground_truth(full_ver, gt)
        full_ver_path.write_text(json.dumps(full_ver, indent=2), encoding="utf-8")
        full_eval_path.write_text(json.dumps(full_eval, indent=2), encoding="utf-8")
        u = full_ver.get("usage", {})
        pf = full_eval["planted_faults"]
        vs = full_ver["verification_summary"]
        print(
            f"[compare:full] verified={vs['verified']}/{vs['total_findings']} planted={pf['found']}/{pf['total']} "
            f"prompt={u.get('prompt_tokens', 0):,} cached={u.get('cached_tokens', 0):,} "
            f"cost=${u.get('estimated_cost_usd', 0):.4f} elapsed={u.get('elapsed_s', 0)}s",
            flush=True,
        )

    chunk_raw = run_chunked_autopsy(
        log_text,
        client,
        ticks_per_chunk=args.chunk_ticks,
        reasoning_effort=args.reasoning_effort,
        checkpoint_dir=out_dir / "chunks_ckpt",
    )
    chunk_ver = verify_report(chunk_raw, log_text)
    chunk_eval = evaluate_against_ground_truth(chunk_ver, gt)

    comp = compare_evaluations(full_eval, chunk_eval)

    (out_dir / "chunked_verified.json").write_text(json.dumps(chunk_ver, indent=2), encoding="utf-8")
    (out_dir / "chunked_eval.json").write_text(json.dumps(chunk_eval, indent=2), encoding="utf-8")
    (out_dir / "comparison.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")

    print(
        f"[compare] Full-Context: {comp['full_context']['planted_found']} ({comp['full_context']['planted_recall_pct']}%) | "
        f"Chunked: {comp['chunked_baseline']['planted_found']} ({comp['chunked_baseline']['planted_recall_pct']}%) | "
        f"Delta: {comp['delta_recall_pct_points']:+.1f} pp -> {out_dir / 'comparison.json'}"
    )
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    verified = json.loads(Path(args.verified_report).read_text(encoding="utf-8"))
    log_text = Path(args.log).read_text(encoding="utf-8")
    viz = json.loads(Path(args.viz).read_text(encoding="utf-8")) if args.viz else None
    ev = json.loads(Path(args.eval).read_text(encoding="utf-8")) if args.eval else None
    stats = json.loads(Path(args.stats).read_text(encoding="utf-8")) if args.stats else None
    out = write_html_report(Path(args.out), verified, log_text, viz_trace=viz, eval_report=ev, pack_stats=stats)
    print(f"[report] Wrote interactive HTML report -> {out}")
    return 0


def _cmd_pipeline(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = record_full_episode(
        n_agents=args.n_agents,
        policy_name=args.policy,
        fault_preset=args.faults,
        seed=args.seed,
        max_ticks=args.max_ticks,
        swarm_selforg_src=args.swarm_selforg_src,
    )
    paths = save_episode_bundle(bundle, out_dir)
    log_path = out_dir / "packed.log"
    stats = pack_file(paths["raw"], log_path, max_tokens=args.max_tokens, min_level=args.min_level)
    print(
        f"[pipeline] Recorded N={args.n_agents} & packed -> {stats.num_lines:,} lines, "
        f"~{stats.estimated_tokens:,} tokens ({stats.level_name})"
    )

    if args.skip_api:
        print("[pipeline] --skip-api set; stopping after record + pack.")
        return 0

    log_text = log_path.read_text(encoding="utf-8")
    client = SavantClient(model=args.model)
    raw_rep = run_full_context_autopsy(log_text, client)
    verified = verify_report(raw_rep, log_text)
    ver_path = out_dir / "autopsy_verified.json"
    ver_path.write_text(json.dumps(verified, indent=2), encoding="utf-8")

    ev = evaluate_against_ground_truth(verified, bundle["ground_truth"])
    eval_path = out_dir / "eval.json"
    eval_path.write_text(json.dumps(ev, indent=2), encoding="utf-8")

    html_path = write_html_report(
        out_dir / "autopsy_report.html",
        verified,
        log_text,
        viz_trace={"metrics": bundle["meta"]["metrics"], "ticks": bundle["viz"]},
        eval_report=ev,
        pack_stats=stats.to_dict(),
    )
    vs = verified["verification_summary"]
    pf = ev["planted_faults"]
    print(
        f"[pipeline] DONE! verified={vs['verified']}/{vs['total_findings']} "
        f"planted_recall={pf['found']}/{pf['total']} ({pf['recall_pct']}%) "
        f"HTML={html_path}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="swarm-autopsy", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_rec = sub.add_parser("record", help="Record a full-fidelity SwarmCodeBench episode on CPU")
    p_rec.add_argument("-N", "--n-agents", type=int, default=256)
    p_rec.add_argument("--policy", default="backoff", choices=["backoff", "greedy", "random", "spam"])
    p_rec.add_argument("--faults", default="standard", choices=["standard", "none"])
    p_rec.add_argument("--seed", type=int, default=950_000)
    p_rec.add_argument("--p-crash", type=float, default=0.05)
    p_rec.add_argument("--max-ticks", type=int, default=60)
    p_rec.add_argument("--domain", default="mixed")
    p_rec.add_argument("--obs-delta", action="store_true")
    p_rec.add_argument("--swarm-selforg-src", type=Path, default=None)
    p_rec.add_argument("-o", "--out-dir", required=True)
    p_rec.set_defaults(func=_cmd_record)

    p_pack = sub.add_parser("pack", help="Pack raw episode JSON into compact numbered log")
    p_pack.add_argument("raw_json")
    p_pack.add_argument("-o", "--out-log", required=True)
    p_pack.add_argument("--max-tokens", type=int, default=3_500_000)
    p_pack.add_argument("--min-level", type=int, default=1, choices=[0, 1, 2, 3])
    p_pack.set_defaults(func=_cmd_pack)

    p_aut = sub.add_parser("autopsy", help="Run SubQ Savant autopsy + deterministic verification")
    p_aut.add_argument("log")
    p_aut.add_argument("-o", "--out", required=True)
    p_aut.add_argument("--mode", default="full", choices=["full", "chunked", "consensus"])
    p_aut.add_argument("--model", default=None)
    p_aut.add_argument("--chunk-ticks", type=int, default=6)
    p_aut.add_argument("--runs", type=int, default=3)
    p_aut.add_argument("--min-agreement", type=int, default=2)
    p_aut.add_argument("--reasoning-effort", default="low", choices=["low", "high", "max"])
    p_aut.add_argument("--max-output-tokens", type=int, default=32768)
    p_aut.set_defaults(func=_cmd_autopsy)

    p_ver = sub.add_parser("verify", help="Verify an autopsy JSON report against a packed log")
    p_ver.add_argument("report")
    p_ver.add_argument("log")
    p_ver.add_argument("-o", "--out", required=True)
    p_ver.set_defaults(func=_cmd_verify)

    p_ev = sub.add_parser("eval", help="Evaluate verified report against ground_truth.json")
    p_ev.add_argument("verified_report")
    p_ev.add_argument("ground_truth")
    p_ev.add_argument("--strict-verified", action="store_true")
    p_ev.add_argument("-o", "--out", default=None)
    p_ev.set_defaults(func=_cmd_eval)

    p_cmp = sub.add_parser("compare", help="Run Full-Context vs Chunked Baseline on the same log")
    p_cmp.add_argument("log")
    p_cmp.add_argument("ground_truth")
    p_cmp.add_argument("-o", "--out-dir", required=True)
    p_cmp.add_argument("--model", default=None)
    p_cmp.add_argument("--chunk-ticks", type=int, default=6)
    p_cmp.add_argument("--reasoning-effort", default="low", choices=["low", "high", "max"])
    p_cmp.set_defaults(func=_cmd_compare)

    p_rep = sub.add_parser("report", help="Render single-file interactive HTML report")
    p_rep.add_argument("verified_report")
    p_rep.add_argument("log")
    p_rep.add_argument("-o", "--out", required=True)
    p_rep.add_argument("--viz", default=None)
    p_rep.add_argument("--eval", default=None)
    p_rep.add_argument("--stats", default=None)
    p_rep.set_defaults(func=_cmd_report)

    p_pipe = sub.add_parser("pipeline", help="End-to-end record -> pack -> autopsy -> verify -> eval -> HTML")
    p_pipe.add_argument("-N", "--n-agents", type=int, default=256)
    p_pipe.add_argument("--policy", default="backoff", choices=["backoff", "greedy", "random", "spam"])
    p_pipe.add_argument("--faults", default="standard", choices=["standard", "none"])
    p_pipe.add_argument("--seed", type=int, default=950_000)
    p_pipe.add_argument("--max-ticks", type=int, default=60)
    p_pipe.add_argument("--max-tokens", type=int, default=3_500_000)
    p_pipe.add_argument("--min-level", type=int, default=1, choices=[0, 1, 2, 3])
    p_pipe.add_argument("--model", default=None)
    p_pipe.add_argument("--swarm-selforg-src", type=Path, default=None)
    p_pipe.add_argument("--skip-api", action="store_true")
    p_pipe.add_argument("-o", "--out-dir", required=True)
    p_pipe.set_defaults(func=_cmd_pipeline)

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
