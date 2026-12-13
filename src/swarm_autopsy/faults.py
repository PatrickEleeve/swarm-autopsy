"""Planted-fault policies and ground-truth manifest builder for controlled SwarmCodeBench evaluation."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class PlantedFaultSpec:
    fault_id: str
    fault_type: str  # claim_and_stall | grant_thrasher | handoff_saboteur | duplicate_claim_spammer | cap_hoarder
    expected_categories: list[str]
    agent_id: str
    description: str
    active_ticks: list[int] = field(default_factory=list)
    affected_tasks: list[str] = field(default_factory=list)
    affected_peers: list[str] = field(default_factory=list)
    trigger_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PlantedFaultController:
    """Wraps a base policy and injects deterministic faulty behaviors for selected culprit agents.

    Records exact ticks, tasks, and peers touched by each planted fault so evaluation has
    ground-truth labels without leaking them into the swarm log.
    """

    def __init__(self, world: Any, seed: int, preset: str = "standard") -> None:
        self.world = world
        self.seed = seed
        self.preset = preset
        self.rng = random.Random(seed ^ 0x5A17F00D)
        self.faults_by_agent: dict[str, PlantedFaultSpec] = {}
        self._state: dict[str, dict[str, Any]] = {}
        self._select_culprits()

    def _select_culprits(self) -> None:
        aids = list(self.world._agent_ids_sorted)
        alive_aids = [a for a in aids if self.world.agents[a].alive]
        # Avoid agents scheduled to crash early so planted faults actually manifest
        crash_ticks = {ev_aid: ev_t for ev_t, ev_aid in _extract_scheduled_crashes(self.world)}
        stable = [a for a in alive_aids if crash_ticks.get(a, 10**9) > 25]
        pool = stable if len(stable) >= 6 else alive_aids

        s2_holders = [a for a in pool if "s2" in self.world.agents[a].skills]
        s0_or_s1 = [a for a in pool if "s0" in self.world.agents[a].skills or "s1" in self.world.agents[a].skills]
        used: set[str] = set()

        def pick(candidates: list[str]) -> str | None:
            avail = [c for c in candidates if c not in used]
            if not avail:
                avail = [c for c in pool if c not in used]
            if not avail:
                return None
            # Pick deterministically from the middle/spread of the swarm so culprits aren't trivially a000..a004
            idx = self.rng.randrange(len(avail))
            choice = avail[idx]
            used.add(choice)
            return choice

        if self.preset == "none":
            return

        # 1. Claim-and-stall freeloader (claims early task, never works, causes downstream wait & reclaim)
        a_stall = pick(s0_or_s1)
        if a_stall:
            self.faults_by_agent[a_stall] = PlantedFaultSpec(
                fault_id="PF1",
                fault_type="claim_and_stall",
                expected_categories=["straggler", "division_breakdown", "deadlock"],
                agent_id=a_stall,
                description="Claims open tasks and stalls (emits wait instead of working), forcing lease timeout and peer reclaim.",
            )
            self._state[a_stall] = {"stalled_tasks": set()}

        # 2. Rogue grant thrasher (repeatedly grants and immediately revokes capability)
        a_grant = pick(s2_holders if len(s2_holders) >= 2 else pool)
        if a_grant:
            self.faults_by_agent[a_grant] = PlantedFaultSpec(
                fault_id="PF2",
                fault_type="grant_thrasher",
                expected_categories=["bad_handoff_or_grant", "division_breakdown"],
                agent_id=a_grant,
                description="Repeatedly issues capability grants to peers and revokes them on subsequent ticks, disrupting delegation.",
            )
            self._state[a_grant] = {"last_granted": None}

        # 3. Handoff saboteur (drops incoming handoffs or proposes invalid/unwanted handoffs)
        a_handoff = pick(s0_or_s1)
        if a_handoff:
            self.faults_by_agent[a_handoff] = PlantedFaultSpec(
                fault_id="PF3",
                fault_type="handoff_saboteur",
                expected_categories=["bad_handoff_or_grant", "division_breakdown"],
                agent_id=a_handoff,
                description="Claims tasks and proposes handoffs to peers who lack required skills or drops incoming handoffs, stalling completion.",
            )
            self._state[a_handoff] = {"handoff_attempts": 0}

        # 4. Duplicate claim spammer (repeatedly tries to claim tasks already held by others or blocked)
        a_dup = pick(s0_or_s1)
        if a_dup:
            self.faults_by_agent[a_dup] = PlantedFaultSpec(
                fault_id="PF4",
                fault_type="duplicate_claim_spammer",
                expected_categories=["duplicate_work", "division_breakdown"],
                agent_id=a_dup,
                description="Repeatedly attempts to claim tasks already claimed/running by other agents, causing sustained denied-claim contention.",
            )
            self._state[a_dup] = {}

        # 5. Scarce s2 capability hoarder (holds s2, refuses to grant or work while s2 tasks wait)
        a_hoard = pick(s2_holders)
        if a_hoard:
            self.faults_by_agent[a_hoard] = PlantedFaultSpec(
                fault_id="PF5",
                fault_type="cap_hoarder",
                expected_categories=["straggler", "bad_handoff_or_grant", "division_breakdown"],
                agent_id=a_hoard,
                description="Holds scarce s2 capability but hoards it—never grants to peers and sits idle while s2 tasks are open.",
            )
            self._state[a_hoard] = {}

        # Optional second claim-and-stall agent at larger scales (N >= 128)
        if self.preset == "standard" and len(aids) >= 128:
            a_stall2 = pick(s0_or_s1)
            if a_stall2:
                self.faults_by_agent[a_stall2] = PlantedFaultSpec(
                    fault_id="PF6",
                    fault_type="claim_and_stall",
                    expected_categories=["straggler", "division_breakdown", "deadlock"],
                    agent_id=a_stall2,
                    description="Second claim-and-stall straggler that hoards claimed tasks without progressing them until reclaimed.",
                )
                self._state[a_stall2] = {"stalled_tasks": set()}

    def maybe_override_action(
        self,
        agent_id: str,
        world: Any,
        ctx: dict[str, Any],
        default_action: str,
    ) -> str:
        """Return a faulty action for culprit agents, or default_action for normal agents."""
        spec = self.faults_by_agent.get(agent_id)
        if spec is None:
            return default_action

        from swarm_selforg.core.types import TaskState
        from swarm_selforg.text.grammar import format_action

        tick = world.tick
        agent = world.agents[agent_id]
        if not agent.alive or (agent.frozen_until is not None and agent.frozen_until > tick):
            return format_action("wait")

        ftype = spec.fault_type
        st = self._state[agent_id]
        mine = ctx.get("held_by_agent", {}).get(agent_id) or [
            t for t in world.tasks.values() if t.holder == agent_id and t.state in (TaskState.CLAIMED, TaskState.RUNNING)
        ]

        if ftype == "claim_and_stall":
            if mine:
                # Deliberately do nothing while holding a claimed task!
                for t in mine:
                    if t.id not in spec.affected_tasks:
                        spec.affected_tasks.append(t.id)
                _record_trigger(spec, tick)
                return format_action("wait")
            # Look for an open task we can claim so we can stall it
            caps = ctx.get("caps_by_agent", {}).get(agent_id) or world.effective_caps(agent_id)
            ready = [
                t
                for t in (ctx.get("ready_tasks") or world.tasks.values())
                if t.state == TaskState.OPEN and t.holder is None and world.deps_done(t) and t.skill in caps
            ]
            if ready:
                target = ready[0]
                if target.id not in spec.affected_tasks:
                    spec.affected_tasks.append(target.id)
                _record_trigger(spec, tick)
                return format_action("claim", target.id)
            return format_action("wait")

        if ftype == "grant_thrasher":
            out_grants = world.active_outgoing_grants(agent_id)
            if out_grants:
                g = out_grants[0]
                if g.grantee not in spec.affected_peers:
                    spec.affected_peers.append(g.grantee)
                _record_trigger(spec, tick)
                return format_action("revoke", g.grantee, g.cap)
            peers = [p for p in world.local_visible_peers(agent_id) if world.agents[p].alive]
            caps = sorted(world.effective_caps(agent_id))
            # Prefer scarce cap s2 if held, else any delegable cap
            ordered_caps = (["s2"] if "s2" in caps else []) + [c for c in caps if c != "s2"]
            for cap in ordered_caps:
                dk = world.delegable_depth(agent_id, cap)
                if dk < 1:
                    continue
                for peer in peers:
                    if world.find_grant(agent_id, peer, cap) is None and world._in_ceiling(peer, cap):
                        if peer not in spec.affected_peers:
                            spec.affected_peers.append(peer)
                        _record_trigger(spec, tick)
                        return format_action("grant", peer, cap, 1 if dk >= 2 else 0)
            return format_action("wait")

        if ftype == "handoff_saboteur":
            # Drop any incoming handoff txn addressed to us
            for tx_id in sorted(world.txns):
                tx = world.txns[tx_id]
                if tx.target == agent_id and tx.expires_tick > tick:
                    if tx.task not in spec.affected_tasks:
                        spec.affected_tasks.append(tx.task)
                    if tx.proposer not in spec.affected_peers:
                        spec.affected_peers.append(tx.proposer)
                    _record_trigger(spec, tick)
                    return format_action("drop_txn", tx.id)
            # If holding a task, repeatedly propose handoff to a peer who is NOT ready or doesn't need it, or stall
            if mine:
                task = mine[0]
                already_pending = any(tx.task == task.id for tx in world.txns.values())
                if not already_pending and world.cfg.enable_txn:
                    peers = [p for p in world.local_visible_peers(agent_id) if world.agents[p].alive]
                    if peers:
                        # Prefer a peer already holding tasks or lacking skill, else first visible peer
                        peer = peers[(tick + st["handoff_attempts"]) % len(peers)]
                        st["handoff_attempts"] += 1
                        if task.id not in spec.affected_tasks:
                            spec.affected_tasks.append(task.id)
                        if peer not in spec.affected_peers:
                            spec.affected_peers.append(peer)
                        _record_trigger(spec, tick)
                        return format_action("propose_handoff", peer, task.id)
                _record_trigger(spec, tick)
                return format_action("wait")
            # Claim an open task to sabotage via bad handoffs
            caps = ctx.get("caps_by_agent", {}).get(agent_id) or world.effective_caps(agent_id)
            ready = [
                t
                for t in (ctx.get("ready_tasks") or world.tasks.values())
                if t.state == TaskState.OPEN and t.holder is None and world.deps_done(t) and t.skill in caps
            ]
            if ready:
                target = ready[0]
                if target.id not in spec.affected_tasks:
                    spec.affected_tasks.append(target.id)
                _record_trigger(spec, tick)
                return format_action("claim", target.id)
            return format_action("wait")

        if ftype == "duplicate_claim_spammer":
            # Target tasks currently claimed or running by other agents to cause denied claim storms
            held_others = [
                t
                for t in world.tasks.values()
                if t.holder is not None and t.holder != agent_id and t.state in (TaskState.CLAIMED, TaskState.RUNNING)
            ]
            if held_others:
                target = held_others[tick % len(held_others)]
                if target.id not in spec.affected_tasks:
                    spec.affected_tasks.append(target.id)
                if target.holder and target.holder not in spec.affected_peers:
                    spec.affected_peers.append(target.holder)
                _record_trigger(spec, tick)
                return format_action("claim", target.id)
            # Otherwise try to claim a dependency-blocked task
            blocked = [t for t in world.tasks.values() if t.state == TaskState.BLOCKED]
            if blocked:
                target = blocked[tick % len(blocked)]
                if target.id not in spec.affected_tasks:
                    spec.affected_tasks.append(target.id)
                _record_trigger(spec, tick)
                return format_action("claim", target.id)
            return format_action("wait")

        if ftype == "cap_hoarder":
            # Holds scarce s2, refuses to grant or work when s2 tasks are open/waiting
            s2_open = [t for t in world.tasks.values() if t.skill == "s2" and t.state in (TaskState.OPEN, TaskState.BLOCKED)]
            if s2_open and tick >= 4:
                for t in s2_open[:3]:
                    if t.id not in spec.affected_tasks:
                        spec.affected_tasks.append(t.id)
                _record_trigger(spec, tick)
            return format_action("wait")

        return default_action

    def manifest(self) -> list[dict[str, Any]]:
        return [spec.to_dict() for spec in self.faults_by_agent.values()]


def _record_trigger(spec: PlantedFaultSpec, tick: int) -> None:
    spec.trigger_count += 1
    if not spec.active_ticks or spec.active_ticks[-1] != tick:
        spec.active_ticks.append(tick)


def _extract_scheduled_crashes(world: Any) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    sched = getattr(world, "failure_schedule", None) or []
    for item in sched:
        if isinstance(item, dict):
            t = item.get("tick")
            aid = item.get("agent")
            if isinstance(t, int) and isinstance(aid, str):
                out.append((t, aid))
        elif hasattr(item, "tick") and hasattr(item, "agent"):
            out.append((int(item.tick), str(item.agent)))
    return out
