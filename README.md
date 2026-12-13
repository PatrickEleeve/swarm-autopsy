# Swarm Autopsy

**Single-request long-context forensic post-mortem analysis and deterministic evidence verification for 1,024-agent swarm runs**, powered by **SubQ Savant** (`subq-savant-1.4`, 4M-token context window).

---

## 1. What It Does

When a 1,024-agent decentralized swarm stalls, wastes compute, or drops handoffs, looking at isolated turns misses the root cause. **Swarm Autopsy** packs an entire multi-agent episode—every agent's chronological action, result status, rejection code, optional observation delta, and ground-truth environment event (capability grants/revokes, handoff transactions, task reclaims, lease expiries, and agent crashes)—into a strictly line-numbered log (`L000001..LNNNNNN`), sends the **whole episode in one request** to **SubQ Savant**, and audits every claim with a **zero-LLM deterministic evidence verifier**.

Every finding returned by Savant must cite exact integer line numbers and verbatim substrings. Our verifier inspects those exact lines against the raw log and flags any unsupported or fabricated claim as `hallucinated`, keeping only corroborated findings in the interactive HTML report.

- **Try the pre-recorded 1,024-agent interactive report immediately**: open [`examples/n1024_demo/autopsy_report.html`](examples/n1024_demo/autopsy_report.html) in any browser—click any finding on the left to jump directly to its highlighted `L######` evidence lines in the 47,637-line log.

---

## 2. Why Long Context Matters

Swarm coordination failures are **multi-tick, multi-agent causal chains** and **global outlier problems**:

1. **Cross-tick causal chains**: In our 1,024-agent run, planted straggler `A0629` claims `T014` at `T10` (looks completely normal in isolation), emits `wait` while holding `T014` across middle ticks (looks normal in a short window), and triggers a reclaim storm until `A0888` reclaims `T014` ticks later.
2. **Global comparison across 1,024 agents**: Spotting a single rogue capability thrasher (`A0864`, cycling `grant`/`revoke` on scarce `s2` across 40 ticks) or a single duplicate-claim spammer (`A0673`, failing `claim` every tick across the whole episode) amidst 1,024 concurrent agents requires seeing every agent across every tick at once.

### Controlled Experiment: Full-Context vs. Chunked Map-Reduce (Same Log, Same Model)

We evaluated **SubQ Savant (`subq-savant-1.4`, `reasoning_effort="low"`)** on the **exact same 1,024-agent, 40-tick, 47,637-line log (`966,231` prompt tokens)** containing **6 planted faulty agents** plus **2 natural crash-orphan chains**, comparing:
- **Full-Context**: Entire 966K-token log in **1 single request**.
- **Chunked Baseline**: Exact same log split into **5 non-overlapping 8-tick chunks** (map stage) followed by a synthesis step (reduce stage) without raw logs—identical to standard short-context map-reduce pipelines.

| Metric | Full-Context (Run 1) | Full-Context (Run 2, cached) | Full-Context (Run 3, cached) | Chunked Baseline (5 chunks + reduce) | Full vs. Chunked Delta |
|---|---:|---:|---:|---:|---:|
| **Planted Faults Found** | **4 / 6 (66.7%)** | **4 / 6 (66.7%)** | **4 / 6 (66.7%)** | 1 / 6 (16.7%) | **+50.0 pp (4×)** |
| **Natural Crash-Orphan Chains** | **1 / 2 (50.0%)** | 0 / 2 (0.0%) | **1 / 2 (50.0%)** | 0 / 2 (0.0%) | **+50.0 pp** |
| **Findings Strictly Verified** | **12 / 15 (80.0%)** | **11 / 12 (91.7%)** | **11 / 12 (91.7%)** | 0 / 4 (0.0%, 2 partial) | **+80.0 to +91.7 pp** |
| **Hallucinations Caught by Verifier** | 3 / 15 (20.0%) | 1 / 12 (8.3%) | 1 / 12 (8.3%) | 2 / 4 (50.0%) | **−30.0 to −41.7 pp** |
| **API Requests** | **1** | **1** | **1** | 6 | 6× fewer calls |
| **Prompt Tokens (Cached)** | 966,231 (0) | 966,231 (966,144) | 966,231 (966,144) | 987,611 (783,744) | — |
| **Wall-Clock Latency** | **319.5s** | **134.7s** | **136.9s** | 564.5s | **1.8×–4.1× faster** |
| **Estimated API Cost (USD)** | \$0.1100 | **\$0.0162** | **\$0.0161** | \$0.0535 | — |

**Why chunking failed**: Once split into 8-tick slices, the reduce step could no longer verify raw lines (strict citation verification dropped to **0/4**, hallucination jumped to **50%**) and missed both `claim_and_stall` stragglers (`A0618`, `A0629`), the `duplicate_claim_spammer` (`A0673`), and the crash-orphan chain (`A0506`/`T229`), catching only `A0864` partially.

---

## 3. How It Uses SubQ Savant

- **Model & Endpoint**: `subq-savant-1.4` via OpenAI-compatible `https://api.subq.ai/v1/chat/completions` ([`src/swarm_autopsy/client.py`](src/swarm_autopsy/client.py)).
- **True Multi-Million-Token Context**: Tested up to **3,577,812 real prompt tokens (3.58M)** in a single request (`L0` with per-tick observation deltas) and **966,231 real prompt tokens** in our primary `L1` full-action benchmark.
- **Native Structured Output**: Enforces `response_format={"type": "json_schema", "strict": true}` ([`src/swarm_autopsy/schema.py`](src/swarm_autopsy/schema.py)) returning typed categories (`division_breakdown`, `straggler`, `bad_handoff_or_grant`, `duplicate_work`, `deadlock`, `crash_cascade`), involved agents, tasks, tick ranges, 1-based line numbers, verbatim quotes, and causal explanations.
- **Reasoning Effort & Prompt Caching**: Uses `reasoning_effort="low"` with `max_tokens=32768` so internal reasoning tokens do not truncate JSON output; repeated queries on the same 966K-token log achieved **99.99% prompt-cache hit rate** (`966,144 / 966,231` tokens cached), cutting per-run cost from \$0.110 to **\$0.016** and latency from 319s to 135s.
- **Deterministic Evidence Verifier**: Because long-context reasoning models can still hallucinate citations, [`src/swarm_autopsy/verifier.py`](src/swarm_autopsy/verifier.py) deterministically checks line bounds, primary/secondary agent presence, tick consistency, task presence, verbatim quotes, and category-specific failure signals on every finding. Across our three N=1,024 runs, it verified **34 / 39 (87.2%)** findings and caught **5 / 39 (12.8%)** hallucinated claims (for example, catching a finding that claimed a `T07` contention stampede while citing unrelated `T00` lines).

---

## 4. Quick Start

Zero mandatory third-party dependencies (pure Python 3.11+ standard library; optional `tiktoken` for exact local token counts).

```bash
# 1. Configure your SubQ Savant API key (never commit .env)
cp .env.example .env
# Edit .env and set SUBQ_API_KEY=...

# 2. Verify our deterministic checker offline on the included N=1,024 demo bundle
PYTHONPATH=src python -m swarm_autopsy verify examples/n1024_demo/full_context_verified.json examples/n1024_demo/n1024_966k.log -o /tmp/reverified.json
PYTHONPATH=src python -m swarm_autopsy eval examples/n1024_demo/full_context_verified.json examples/n1024_demo/ground_truth.json

# 3. Run a live single-request SubQ Savant autopsy on the included 966K-token N=1,024 log
PYTHONPATH=src python -m swarm_autopsy autopsy examples/n1024_demo/n1024_966k.log -o runs/my_autopsy.json --reasoning-effort low

# 4. Run the full-context vs. chunked comparison experiment yourself
PYTHONPATH=src python -m swarm_autopsy compare examples/n1024_demo/n1024_966k.log examples/n1024_demo/ground_truth.json -o runs/my_compare --chunk-ticks 8

# 5. Render the interactive HTML report
PYTHONPATH=src python -m swarm_autopsy report runs/my_autopsy.json examples/n1024_demo/n1024_966k.log --viz examples/n1024_demo/viz_trace.json --eval examples/n1024_demo/full_context_eval.json -o runs/report.html

# 6. Run unit tests
PYTHONPATH=src python -m unittest discover -s tests -v
```

---

## 5. Evaluation & Measured Results

All numbers below are **real, directly measured outputs** from `subq-savant-1.4`.

### A. Scaling & Context-Density Tradeoff (`56K` -> `966K` -> `3.58M` real prompt tokens)

| Benchmark | Swarm Size | Real Prompt Tokens | Findings Verified | Hallucinated Caught | Planted Fault Recall | Latency | Est. Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| `N=64` L1 (full actions + events) | 64 | 55,871 | 8 / 8 (100.0%) | 0 | **4 / 5 (80.0%)** | 64.5s | \$0.0104 |
| `N=1024` L1 (full actions + events, avg of 3 runs) | 1,024 | 966,231 | **34 / 39 (87.2%)** | 5 | **4 / 6 (66.7%)** | 135–319s | \$0.016–\$0.110 |
| `N=1024` L0 (full actions + events + obs deltas) | 1,024 | **3,577,812** | **11 / 11 (100.0%)** | 0 | 2 / 6 (33.3%) | 465.4s | \$0.3647 |

**Key engineering insight**: Including raw per-tick observation deltas (`L0`) pushed a single 1,024-agent request to **3.58M real tokens**, where Savant still maintained **100% citation accuracy (`11/11` verified, 0 hallucinations)** and even tracked a 6-tick crash-orphan-reclaim chain (`A0507` -> `T182` -> `A0768`). However, the ~2.6M tokens of repetitive observation boilerplate diluted individual-agent anomaly signals, cutting planted-fault recall from **66.7% (`4/6`)** down to **33.3% (`2/6`)**. Our packer's automatic degradation (`L0` -> `L1`, stripping repetitive observation text while preserving every action, rejection code, and environment event) **doubled recall** and cut cost 3.3×.

### B. Multi-Run Stability at Fixed `temperature=1` (`N=1,024`, 966,231 tokens)

Across 3 independent runs on the exact same log, Savant identified the **exact same 4 of 6 planted culprits 3/3 times (100% consistency)**:

| Planted Fault | Type | Culprit Agent | Trigger Ticks | Detection Across 3 Runs | Chunked Baseline |
|---|---|---|---:|---:|---:|
| `PF1` | `claim_and_stall` | `A0618` | 8 | **3 / 3** | 0 / 1 |
| `PF2` | `grant_thrasher` | `A0864` | 40 | **3 / 3** | 1 / 1 *(partial)* |
| `PF3` | `handoff_saboteur` | `A0533` | 10 | 0 / 3 | 0 / 1 |
| `PF4` | `duplicate_claim_spammer` | `A0673` | 40 | **3 / 3** | 0 / 1 |
| `PF5` | `cap_hoarder` | `A0848` | 33 | 0 / 3 | 0 / 1 |
| `PF6` | `claim_and_stall` | `A0629` | 10 | **3 / 3** | 0 / 1 |

**Why `PF3` and `PF5` were missed at N=1,024**:
- `PF5` (`A0848`, scarce `s2` hoarder): At `N=1,024`, 128 agents hold `s2` while only 128 `s2` tasks exist across 64 services, so dozens of healthy `s2` holders legitimately wait on early ticks—making one passive hoarder statistically indistinguishable from normal idle peers without an explicit per-agent utilization table.
- `PF3` (`A0533`, `handoff_saboteur`): Triggered only 10 times amid 332 total `txn_proposed` and 110 natural `txn_expired` events across 1,024 agents, so normal handoff churn masked its 10 sabotaged handoffs.
- **Bonus bug discovery**: On our first 3.59M-token run, Savant actually uncovered a real bug in our own packer's live-holder state machine (we had forgotten to clear holders on `lease_expired` events, creating 5 false `[HOLDING:]` tags that Savant immediately flagged). Fixing `lease_expired` tracking cleanly isolated the true stragglers (`A0618`, `A0629`).

---

## 6. Limitations & Next Steps

- **Fixed `temperature=1`**: Savant does not allow lowering temperature below 1; use `--mode consensus --runs 3` to retain only findings corroborated across multiple runs (cached repeats cost only ~\$0.016 per 1M-token pass).
- **Citation hallucinations**: Savant hallucinated 8%–20% of findings in our 966K-token runs (matching SubQ's documented behavior). Swarm Autopsy mitigates this via the deterministic evidence verifier, never presenting unverified claims as confirmed.
- **Context dilution & degradation**: Logs exceeding 3.5M tokens automatically degrade (`L0` obs deltas -> `L1` full actions/events -> `L2` idle-wait compression while preserving task-holder waits).
- **Next steps**: Add lightweight per-agent summary rollups (e.g., per-agent `s2` task count and handoff abort rate) to the log header so subtle passive faults (`PF3`, `PF5`) stand out cleanly at `N=1,024+`.

---

## 7. Data & SwarmCodeBench

Logs are generated from **SwarmCodeBench** (`N=8..1,024` decentralized agents solving tiled 6-module Python microservice DAGs under local observations, scarce `s2` capability delegation, countersigned handoff transactions, and 5% agent crashes) using [`src/swarm_autopsy/recorder.py`](src/swarm_autopsy/recorder.py) and [`src/swarm_autopsy/faults.py`](src/swarm_autopsy/faults.py). All demo logs, ground-truth manifests, verified JSON outputs, and the interactive HTML report are bundled in [`examples/n1024_demo/`](examples/n1024_demo/).
