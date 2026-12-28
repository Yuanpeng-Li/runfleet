"""Scheduler plugins through detection, the poller and the shared cache, using an in-memory transport."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from runfleet import wait
from runfleet.agent import source, view
from runfleet.agent.data import ProblemCode
from runfleet.backends.base import ActionPlan, ActionSpec, Cadence, CollectorOutput, HostContext, MonitorView
from runfleet.config import FleetConfig, HostConfig
from runfleet.core.cache import Cache
from runfleet.core.clock import ManualClock
from runfleet.core.service import FleetService
from runfleet.errors import ActionError
from runfleet.models import ConnState, Job, JobKey, JobKind, JobState
from runfleet.probe.section import Section, SectionResult
from runfleet.transport.fake import FakeTransport
from tests.conftest import CLOCK_START
from tests.unit.stubs import REGISTRY, StubProcess, run_for


class Queue(StubProcess):
    name = "batch"
    job_section = "batch.status"
    wake_groups = frozenset({"batch.jobs"})

    def cadences(self, ctx: HostContext) -> list[Cadence]:
        return [Cadence("batch.jobs", 60, floor=3)]

    def sections(self, due: frozenset[str], ctx: HostContext) -> list[Section]:
        return [Section(self.job_section, "list")] if "batch.jobs" in due else []

    def ingest(self, results: Mapping[str, SectionResult], ctx: HostContext,
               monitors: MonitorView) -> CollectorOutput:
        listing = results.get(self.job_section)
        if listing is None or not listing.ok:
            return CollectorOutput()
        return CollectorOutput(jobs={
            jid: Job(JobKey(self.host.name, jid), JobKind.QUEUE, "work", "me", JobState.PENDING, "PD", jid,
                     source="queue") for jid in listing.stdout.split()})

    def actions(self, jobs: Sequence[Job], ctx: HostContext) -> list[ActionSpec]:
        return [ActionSpec("queue.cancel", "Cancel", True, True)]

    def plan_action(self, action_id: str, jobs: Sequence[Job], params: Mapping[str, object],
                    ctx: HostContext) -> ActionPlan:
        if action_id != "queue.cancel":
            raise ActionError("unknown action")
        return ActionPlan(self.actions(jobs, ctx)[0], self.host.name, tuple(j.key for j in jobs), (), {},
                          (Section("batch.cancel", "cancel"),), "cancel", "Cancel?", "")


def fleet(backend: str, clock: ManualClock, cache: Cache | None = None) -> tuple[FleetService, FakeTransport]:
    host = HostConfig("box", "box", backend=backend)
    transport = FakeTransport(host.name, clock=clock)
    transport.set_result("detect.id", f"user=me\ntz=+0000\nepoch={int(clock.now().timestamp())}")
    transport.set_result("detect.tools", "ps\nnvidia-smi")
    transport.set_result("process.ps", "123 0")
    transport.set_result("batch.status", "7")
    svc = FleetService(FleetConfig(hosts=(host,)), lambda _: transport, clock, cache)
    svc.lock_path = False
    svc.hooks = replace(svc.hooks, collectors=lambda: {**REGISTRY, "batch": Queue})
    return svc, transport


@pytest.mark.parametrize(("before", "after", "section"), [
    ("workstation", "batch", "batch.status"), ("batch", "auto", "process.ps"),
    ("batch", "workstation", "process.ps"),
])
async def test_switch_backend_ignores_fresh_caps_and_snapshot(tmp_path: Path, before: str, after: str,
                                                            section: str) -> None:
    path = tmp_path / "cache.sqlite"
    clock = ManualClock(CLOCK_START)
    cache = Cache(path)
    first, _ = fleet(before, clock, cache)
    await first.collect_once()
    await first.stop()
    second, transport = fleet(after, clock, cache)
    cached = source.load_view(second.config, ["box"], cache_path=path, now=clock.now(), lock_base=None).hosts[0]
    assert cached.snapshot is None and source.refresh_decision(cached, clock.now()) is None
    assert not await second._load_cache() and "box" not in second._cached_caps
    await second.collect_once(keep_cached=True)
    assert transport.probes[0].script.purpose == "detect"
    assert section in transport.probes[1].names
    assert {j.kind for j in second.store.jobs()} == {JobKind.QUEUE if after == "batch" else JobKind.TASK}
    await second.stop()
    await cache.close()


async def test_cached_plugin_that_failed_to_load_does_not_poll_only_monitors() -> None:
    clock = ManualClock(CLOCK_START)
    cache = Cache(None)
    first, _ = fleet("batch", clock, cache)
    await first.collect_once()
    await first.stop()
    second, transport = fleet("batch", clock, cache)
    second.hooks = replace(second.hooks, collectors=lambda: REGISTRY)
    await second.collect_once()
    error = second.store.hosts["box"].status.error
    assert error is not None and "not an installed scheduler plugin" in error.summary
    assert transport.count("detect") == 1 and not transport.count("poll")
    await second.stop()
    await cache.close()


@pytest.mark.parametrize("keep_cached", [True, False])
async def test_plugin_listing_failure_preserves_cache_age_and_blocks_actions(tmp_path: Path, keep_cached: bool) -> None:
    path = tmp_path / "cache.sqlite"
    clock = ManualClock(CLOCK_START)
    cache = Cache(path)
    first, _ = fleet("batch", clock, cache)
    await first.collect_once()
    await first.stop()
    clock.advance(120)
    second, transport = fleet("batch", clock, cache)
    transport.set_result("batch.status", rc=1, stderr="unavailable")
    await second.collect_once(keep_cached=keep_cached)
    state = second.store.hosts["box"]
    assert state.status.state is ConnState.DEGRADED and state.status.last_ok == clock.now()
    assert wait.answer_mark(state) is None
    if keep_cached:
        with pytest.raises(ActionError, match="batch.status failing"):
            second.plan("queue.cancel", [JobKey("box", "7")])
    cached = source.load_view(second.config, ["box"], cache_path=path, now=clock.now(), lock_base=None).hosts[0]
    assert cached.snapshot is not None and "7" in cached.snapshot.jobs
    assert cached.data_at("jobs") == CLOCK_START
    assert ProblemCode.LISTING_FAILED in {p.code for p in view.host_problems(cached, clock.now())}
    await second.stop()
    await cache.close()


async def test_plugin_action_wakes_the_declared_cadence() -> None:
    clock = ManualClock(CLOCK_START)
    svc, transport = fleet("batch", clock)
    await svc.start()
    try:
        await run_for(clock, 4)
        plans = svc.plan("queue.cancel", [JobKey("box", "7")])
        transport.set_result("batch.status", "")
        assert (await svc.execute(plans))[0].ok
        await run_for(clock, 4)
        assert not list(svc.store.jobs())   # without the wake, the next listing would be at 60 s
    finally:
        await svc.stop()
