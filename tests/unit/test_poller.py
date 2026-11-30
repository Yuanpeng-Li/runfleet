"""[WP1] HostPoller with ManualClock + FakeTransport + stub collectors (§5.4, §4.4, §10.3)."""

from __future__ import annotations

import asyncio
import random
from collections.abc import AsyncIterator, Callable
from dataclasses import replace
from datetime import timedelta

import pytest

from runfleet.config import GeneralSettings, HostConfig, SlurmSettings
from runfleet.core.clock import ManualClock
from runfleet.core.poller import HostLanes, HostPoller, _keep_sticky, merge_outputs, update_monitor_view
from runfleet.core.store import FleetStore
from runfleet.backends.base import CollectorOutput, MonitorView
from runfleet.models import ConnState, ErrorKind, HostError, Visibility
from runfleet.probe.section import SectionOutcome
from runfleet.transport.fake import FakeTransport, result
from tests.conftest import CLOCK_START
from tests.unit.stubs import STUB_HOOKS, StubProcess, StubProcfs, StubSlurm, run_for, settle, stub_caps

SLURM = HostConfig(name="k2", ssh="k2", backend="slurm")
WS = HostConfig(name="lynx", ssh="lynx", backend="workstation")


class Rig:
    def __init__(self, host: HostConfig, *, seed: int = 1, mux: str = "none", latency: float = 0.0,
                 general: GeneralSettings | None = None, cached: bool = False, permits: int = 8) -> None:
        self.clock = ManualClock(CLOCK_START)
        self.store = FleetStore([host])
        self.t = FakeTransport(host.name, mux_mode=mux, clock=self.clock, latency=latency)  # type: ignore[arg-type]
        self.t.set_result("detect.id", "user=me")
        self.lanes = HostLanes(asyncio.Semaphore(permits), self.t.mux)
        caps = stub_caps(host) if cached else None
        self.p = HostPoller(host, self.t, self.store, self.clock, random.Random(seed), self.lanes,
                            general=general or GeneralSettings(), hooks=STUB_HOOKS, caps=caps,
                            caps_at=CLOCK_START if cached else None)
        self.task: asyncio.Task[None] | None = None

    @property
    def status(self):  # type: ignore[no-untyped-def]
        return self.store.hosts[self.p.name].status

    def polls(self) -> list[float]:
        return [p.at for p in self.t.probes if p.script.purpose == "poll" and p.at is not None]

    def poll_names(self) -> list[tuple[str, ...]]:
        return [p.names for p in self.t.probes if p.script.purpose == "poll"]


@pytest.fixture
async def rig_factory() -> AsyncIterator[Callable[..., Rig]]:
    rigs: list[Rig] = []

    def make(host: HostConfig = SLURM, **kw: object) -> Rig:
        r = Rig(host, **kw)   # type: ignore[arg-type]
        r.task = asyncio.ensure_future(r.p.run())
        rigs.append(r)
        return r

    yield make
    for r in rigs:
        assert r.task is not None
        r.task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await r.task


# ---------------------------------------------------------------- ticks and cadence
async def test_first_cycle_detects_then_polls_with_piggyback(rig_factory: Callable[..., Rig]) -> None:
    rig = rig_factory()
    await settle()
    assert [p.script.purpose for p in rig.t.probes] == ["detect", "poll"]
    first = rig.poll_names()[0]
    assert set(first) == {"slurm.squeue", "slurm.sacct", "slurm.sinfo", "procfs.host"}
    assert rig.status.state is ConnState.OK
    assert rig.status.tick_interval == 15
    assert rig.status.last_ok == CLOCK_START


async def test_evaluation_only_at_ticks_and_slow_groups(rig_factory: Callable[..., Rig]) -> None:
    rig = rig_factory()
    await run_for(rig.clock, 300)
    names = rig.poll_names()
    times = rig.polls()
    assert all("slurm.squeue" in n and "procfs.host" in n for n in names)   # every tick: jobs + piggyback
    sacct_times = [t for t, n in zip(times, names, strict=True) if "slurm.sacct" in n]
    gaps = [b - a for a, b in zip(sacct_times, sacct_times[1:], strict=False)]
    assert gaps and all(105 <= g <= 140 for g in gaps), gaps          # ~120 s, decided at ticks only
    assert len(times) == len(set(times))                               # one probe per tick


async def test_politeness_slurm_host_one_hour(rig_factory: Callable[..., Rig]) -> None:
    """§1.1/§10.3: a default Slurm host with no wakes makes ≤ 240 probes per simulated hour."""
    for seed in range(5):
        rig = rig_factory(seed=seed)
        await run_for(rig.clock, 3600, step=1.0)
        polls = rig.polls()
        assert 225 <= len(polls) <= 240, (seed, len(polls))
        assert rig.t.count("detect") == 1
        for i in range(len(polls)):                          # any 60 s window holds at most 5 ticks
            assert sum(1 for t in polls[i:] if t < polls[i] + 60) <= 5
        rig.task.cancel()  # type: ignore[union-attr]


async def test_jitter_bounds(rig_factory: Callable[..., Rig]) -> None:
    rig = rig_factory(seed=7)
    await run_for(rig.clock, 900)
    times = rig.polls()
    gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
    assert min(gaps) >= 0.8 * 15 - 0.5 and max(gaps) <= 1.2 * 15 + 0.5
    assert len(set(round(g) for g in gaps)) > 2                       # it does jitter


async def test_hidden_and_focused_factors(rig_factory: Callable[..., Rig]) -> None:
    rig = rig_factory()
    await settle()
    rig.p.set_visibility(Visibility.HIDDEN)
    await run_for(rig.clock, 60)
    assert rig.status.tick_interval == 45
    before = len(rig.polls())
    await run_for(rig.clock, 450)
    assert 8 <= len(rig.polls()) - before <= 12                         # ~450/45
    ws = rig_factory(WS)
    await settle()
    ws.p.set_visibility(Visibility.FOCUSED)
    await run_for(ws.clock, 10)
    assert ws.status.tick_interval == pytest.approx(3.0)                # nvidia 5 s × 0.6


async def test_focused_only_group_runs_while_focused_and_at_once_on_focus(rig_factory: Callable[..., Rig]) -> None:
    rig = rig_factory()
    await settle()
    await run_for(rig.clock, 120)
    assert not any("slurm.occupants" in names for names in rig.poll_names())     # never while only visible
    n = len(rig.polls())
    rig.p.set_visibility(Visibility.FOCUSED)
    await run_for(rig.clock, 4)
    assert "slurm.occupants" in rig.poll_names()[n]                             # served at once (3 s floor)
    assert rig.status.tick_interval == 15                                      # 30 s: it does not set the tick
    await run_for(rig.clock, 90)
    served = [i for i, names in enumerate(rig.poll_names()) if "slurm.occupants" in names]
    assert 3 <= len(served) <= 5                                               # ~every 30 s while focused
    rig.p.set_visibility(Visibility.VISIBLE)
    rig.p.set_visibility(Visibility.FOCUSED)                                   # back within the period: no extra
    m = len(rig.polls())
    await run_for(rig.clock, 2)
    assert len(rig.polls()) == m
    rig.p.set_visibility(Visibility.HIDDEN)
    k = len(rig.polls())
    await run_for(rig.clock, 300)
    assert not any("slurm.occupants" in names for names in rig.poll_names()[k:])


async def test_focus_during_a_failing_probe_keeps_the_backoff(rig_factory: Callable[..., Rig]) -> None:
    """Regression (review): a focus wake set while a probe ran survived that probe's failure and retried at once."""
    rig = rig_factory(latency=2.0)
    await run_for(rig.clock, 20)
    rig.t.fail_next(ErrorKind.REFUSED, times=50)
    while not rig.status.in_flight:
        await run_for(rig.clock, 0.5)
    rig.p.set_visibility(Visibility.FOCUSED)                           # host detail opens mid-probe
    while rig.status.in_flight:
        await run_for(rig.clock, 0.5)
    assert rig.status.consecutive_failures == 1
    n, nxt = len(rig.t.probes), rig.p._next_at
    await run_for(rig.clock, max(0.0, nxt - rig.clock.monotonic()) - 1)
    assert len(rig.t.probes) == n                                       # nothing before the backoff deadline


async def test_floor_clamps_multiplier(rig_factory: Callable[..., Rig]) -> None:
    rig = rig_factory()
    await settle()
    rig.p.set_multiplier(0.5)                                          # 15 × 0.5 = 7.5 < floor 10
    await run_for(rig.clock, 30)
    assert rig.status.tick_interval == 10
    rig.p.set_multiplier(4.0)
    await run_for(rig.clock, 30)
    assert rig.status.tick_interval == 60


async def test_event_groups_ride_the_next_tick(rig_factory: Callable[..., Rig]) -> None:
    rig = rig_factory()
    rig.t.set_result("slurm.squeue", "101 R\n102 PD")
    await settle()
    names = rig.poll_names()
    assert len(names) == 1 and "slurm.scontrol" not in names[0]        # follow-up requested, not run yet
    await run_for(rig.clock, 19)
    names = rig.poll_names()
    assert "slurm.scontrol" in names[1]
    await run_for(rig.clock, 30)
    assert all("slurm.scontrol" not in n for n in rig.poll_names()[2:])  # served once


async def test_followup_naming_an_interval_group_is_served_next_tick(rig_factory: Callable[..., Rig],
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """`slurm.nodes` (interval, 120 s) requested as a follow-up runs at the next tick, not 2 minutes later."""
    orig = StubSlurm.ingest
    asked: list[bool] = []

    def ingest(self: StubSlurm, results, ctx, monitors):  # type: ignore[no-untyped-def]
        out = orig(self, results, ctx, monitors)
        if "slurm.squeue" in results and not asked:
            asked.append(True)
            out = replace(out, followups=out.followups | {"slurm.nodes"})
        return out

    monkeypatch.setattr(StubSlurm, "ingest", ingest)
    rig = rig_factory()
    await settle()
    assert "slurm.sinfo" in rig.poll_names()[0]
    await run_for(rig.clock, 19)
    assert "slurm.sinfo" in rig.poll_names()[1]                        # served at the next tick
    await run_for(rig.clock, 60)
    assert all("slurm.sinfo" not in n for n in rig.poll_names()[2:])   # then back on its 120 s cadence


async def test_piggyback_never_alone(rig_factory: Callable[..., Rig]) -> None:
    StubProcfs.piggyback_interval = 5.0
    try:
        rig = rig_factory()
        await run_for(rig.clock, 120)
        times = rig.polls()
        gaps = [b - a for a, b in zip(times, times[1:], strict=False)]
        assert min(gaps) >= 11                     # procfs every 5 s would add probes; it only rides jobs ticks
        assert all("procfs.host" in n for n in rig.poll_names())
    finally:
        StubProcfs.piggyback_interval = None


# ---------------------------------------------------------------- failures and backoff (§4.4)
async def test_transport_backoff_growth_and_reset(rig_factory: Callable[..., Rig]) -> None:
    rig = rig_factory()
    await settle()
    rig.t.fail_next(ErrorKind.TIMEOUT, times=3)
    states, delays = [], []
    last = rig.polls()[-1]
    for _ in range(3):
        before = len(rig.t.probes)
        while len(rig.t.probes) == before:
            await run_for(rig.clock, 1)
        states.append(rig.status.state)
        delays.append(rig.t.probes[-1].at)
    gaps = [delays[0] - last] + [b - a for a, b in zip(delays, delays[1:], strict=False)]
    assert states[:2] == [ConnState.RETRYING, ConnState.RETRYING]
    await settle()
    assert rig.status.state is ConnState.UNREACHABLE and rig.status.consecutive_failures == 3
    assert 12 <= gaps[1] <= 18.5 and 24 <= gaps[2] <= 36.5             # 15 × 2^(n-1) × U(0.8, 1.2)
    while rig.status.state is not ConnState.OK:
        await run_for(rig.clock, 1)
    assert rig.status.consecutive_failures == 0 and rig.status.error is None


async def test_dns_failure_goes_unreachable_with_long_backoff(rig_factory: Callable[..., Rig]) -> None:
    rig = rig_factory()
    await settle()
    rig.t.fail_next(ErrorKind.DNS)
    await run_for(rig.clock, 20)
    assert rig.status.state is ConnState.UNREACHABLE
    n = len(rig.t.probes)
    await run_for(rig.clock, 200)
    assert len(rig.t.probes) == n                                      # ≥ 240 s (300 × U(0.8, 1.2))


async def test_needs_auth_pauses_until_manual_retry(rig_factory: Callable[..., Rig]) -> None:
    rig = rig_factory()
    rig.t.prepare_errors.append(HostError(ErrorKind.AUTH, "authentication needed"))
    await settle()
    assert rig.status.state is ConnState.NEEDS_AUTH
    assert rig.t.probes == []
    await run_for(rig.clock, 600)
    assert rig.t.probes == [] and rig.t.calls.count("prepare") == 1
    rig.t.prepare_errors.append(HostError(ErrorKind.AUTH, "authentication needed"))
    rig.p.wake("manual")                                               # exactly one more BatchMode attempt
    await run_for(rig.clock, 5)
    assert rig.t.calls.count("prepare") == 2 and rig.status.state is ConnState.NEEDS_AUTH
    assert rig.t.forced_prepares == 1                                  # the retry bypasses the 30 s master throttle
    await run_for(rig.clock, 300)
    assert rig.t.calls.count("prepare") == 2
    rig.p.reconnect()                                                  # after `c`: re-prepare, poll now
    await settle()
    assert rig.status.state is ConnState.OK and rig.t.count("poll") >= 1


async def test_focus_and_visibility_changes_keep_the_transport_backoff(rig_factory: Callable[..., Rig]) -> None:
    """Regression (review core): _reschedule re-gridded from the last good tick and retried an unreachable host at
    once on every alt-tab / scope change."""
    rig = rig_factory()
    await settle()
    rig.t.fail_next(ErrorKind.REFUSED, times=50)
    while rig.status.consecutive_failures < 4:
        await run_for(rig.clock, 1)
    assert rig.status.state is ConnState.UNREACHABLE
    n = len(rig.t.probes)
    nxt = rig.p._next_at
    for _ in range(5):                                                  # blur/focus toggles
        rig.p.set_multiplier(4.0)
        await run_for(rig.clock, 0.5)
        rig.p.set_multiplier(1.0)
        rig.p.set_visibility(Visibility.FOCUSED)
        rig.p.set_visibility(Visibility.VISIBLE)
        await run_for(rig.clock, 0.5)
    assert len(rig.t.probes) == n and rig.p._next_at == nxt


async def test_forced_groups_survive_a_transport_failure(rig_factory: Callable[..., Rig]) -> None:
    """wake(groups=…) after an action: a failed probe must not drop the forced refresh."""
    rig = rig_factory()
    await run_for(rig.clock, 20)
    rig.t.fail_next(ErrorKind.REFUSED)
    rig.p.wake("action", frozenset({"slurm.history"}))
    await run_for(rig.clock, 4)
    assert rig.status.consecutive_failures == 1
    while rig.status.consecutive_failures:
        await run_for(rig.clock, 1)
    assert "slurm.sacct" in rig.poll_names()[-1]


async def test_partial_timeout_is_degraded_not_transport_failure(rig_factory: Callable[..., Rig]) -> None:
    rig = rig_factory()
    await settle()
    rig.t.queue("slurm.squeue", result("slurm.squeue", "", None, outcome=SectionOutcome.TIMEOUT))
    await run_for(rig.clock, 19)
    st = rig.status
    assert st.state is ConnState.DEGRADED and st.consecutive_failures == 0
    assert st.sections["slurm.squeue"].outcome == "timeout" and st.sections["slurm.squeue"].error is not None
    assert st.sections["procfs.host"].ok
    assert rig.p._group_fail.get("slurm.jobs") == 1                   # group backoff, transport untouched
    assert st.tick_interval == 30
    await run_for(rig.clock, 40)
    assert rig.status.state is ConnState.OK and "slurm.jobs" not in rig.p._group_fail


async def test_section_failure_backs_off_its_group_up_to_max(rig_factory: Callable[..., Rig]) -> None:
    rig = rig_factory()
    rig.t.set_result("slurm.sacct", "", 1, "Problem talking to the database")
    await run_for(rig.clock, 2000, step=1.0)
    names, times = rig.poll_names(), rig.polls()
    sacct = [t for t, n in zip(times, names, strict=True) if "slurm.sacct" in n]
    gaps = [b - a for a, b in zip(sacct, sacct[1:], strict=False)]
    assert gaps[0] >= 230 and max(gaps) <= 620                         # 120 → 240 → 480 → capped at 600
    assert rig.status.state is ConnState.DEGRADED
    assert rig.status.error is not None and "database" in rig.status.error.summary


async def test_single_in_flight_and_manual_refresh_floor(rig_factory: Callable[..., Rig]) -> None:
    rig = rig_factory(latency=2.0)
    await run_for(rig.clock, 3)
    rig.p.wake("manual")
    rig.p.wake("manual")
    await run_for(rig.clock, 10)
    assert rig.t.max_in_flight == 1
    times = rig.polls()
    assert len(times) == 2 and times[1] - times[0] >= 3.0              # ≥ 3 s after the previous probe


async def test_manual_refresh_retries_failing_groups_at_once(rig_factory: Callable[..., Rig]) -> None:
    """User report: a cluster stayed "degraded" after `r`, a restart fixed it at once. `r` forced only the fast groups
    and kept the failure backoff (up to 10 min); it now clears every group's backoff and re-runs the failing ones."""
    rig = rig_factory()
    rig.t.set_result("slurm.sacct", "", 1, "Problem talking to the database")
    await run_for(rig.clock, 130)                                      # failed at 0 s: next try 4 min later
    assert rig.status.state is ConnState.DEGRADED and rig.p._group_fail.get("slurm.history") == 1
    assert "slurm.sacct" not in rig.poll_names()[-1]
    rig.t.set_result("slurm.sacct", "1|COMPLETED")                     # the database is back
    rig.p.wake("manual")
    await run_for(rig.clock, 4)
    assert "slurm.sacct" in rig.poll_names()[-1] and rig.status.state is ConnState.OK
    assert not rig.p._group_fail


async def test_manual_refresh_reruns_slow_groups_unless_they_just_ran(rig_factory: Callable[..., Rig]) -> None:
    rig = rig_factory()
    await run_for(rig.clock, 40)                                       # sacct and sinfo ran at 0 s (period 120 s)
    rig.p.wake("manual")
    await run_for(rig.clock, 4)
    assert {"slurm.squeue", "slurm.sacct", "slurm.sinfo"} <= set(rig.poll_names()[-1])
    n = rig.t.count("poll")
    rig.p.wake("manual")                                               # again 5 s later: only the fast group
    await run_for(rig.clock, 4)
    assert rig.t.count("poll") == n + 1
    assert "slurm.squeue" in rig.poll_names()[-1] and "slurm.sacct" not in rig.poll_names()[-1]


async def test_manual_refresh_during_a_poll_does_not_repeat_what_it_served(rig_factory: Callable[..., Rig]) -> None:
    """Review: the groups were chosen at the press, from the runs before the poll in flight, so `r` during a poll that
    was reading sacct and sinfo read them again right after it."""
    rig = rig_factory(latency=2.0)
    await run_for(rig.clock, 40)
    rig.p.wake("manual")
    await run_for(rig.clock, 0.5)                                      # the manual poll (sacct, sinfo) is in flight
    assert rig.status.in_flight and "slurm.sacct" in rig.poll_names()[-1]
    rig.p.wake("manual")
    await run_for(rig.clock, 5)
    names = rig.poll_names()[-1]
    assert "slurm.squeue" in names and "slurm.sacct" not in names and "slurm.sinfo" not in names


async def test_manual_refresh_forces_the_master_attempt_and_polls_through_it(rig_factory: Callable[..., Rig]) -> None:
    """The master is gone (ControlPersist ran out during the idle pause): `r` makes the next attempt bypass the 30 s
    throttle (and replace a hung managed master) and polls right after it instead of a tick later."""
    rig = rig_factory(mux="managed")
    await settle()
    polls = rig.t.count("poll")
    rig.t.master_ok = False
    rig.p.wake("manual")
    await run_for(rig.clock, 4)
    assert rig.t.forced_prepares == 1 and rig.t.count("poll") == polls + 1
    await run_for(rig.clock, 20)                                       # still no master: unforced attempts again
    assert rig.t.forced_prepares == 1 and rig.t.calls.count("prepare") >= 3


async def test_manual_refresh_replaces_a_hung_master_without_waiting_for_the_probe(
        rig_factory: Callable[..., Rig]) -> None:
    """A probe stuck on a managed master that stopped answering held `r` back until its local deadline (up to 90 s).
    The hung master is stopped by local means at once — even when the stuck probe holds the only ssh permit
    (`max_parallel_ssh = 1`) — and the poller alone makes the new one: one press, one login."""
    rig = rig_factory(mux="managed", latency=60.0, permits=1)
    rig.t.prepare_makes_master = True
    await run_for(rig.clock, 61)                                       # detect done, the first poll is in flight
    assert rig.status.in_flight and rig.t.count("poll") == 1
    rig.p.wake("manual")                                               # the master answers: nothing is stopped
    await settle()
    assert rig.t.calls.count("reset_if_wedged") == 1 and rig.status.in_flight
    rig.t.wedged = True
    await run_for(rig.clock, 3)                                        # 3 s floor since the last wake's poll
    rig.p.wake("manual")
    await run_for(rig.clock, 4)
    assert rig.t.calls.count("reset_if_wedged") == 2 and not rig.t.wedged
    assert rig.t.count("poll") == 2                                    # cut off, re-made, polled: seconds, not 60
    assert rig.t.forced_prepares == 1 and rig.t.master_ok


async def test_transport_failures_are_logged_once_per_run(rig_factory: Callable[..., Rig],
                                                          caplog: pytest.LogCaptureFixture) -> None:
    rig = rig_factory()
    await settle()
    caplog.set_level("INFO", logger="runfleet.core.poller")
    rig.t.fail_next(HostError(ErrorKind.REFUSED, "connection refused", "ssh: connect to host k2 port 22: "
                              "Connection refused"), times=3)
    while rig.status.consecutive_failures < 3:
        await run_for(rig.clock, 1)
    while rig.status.consecutive_failures:
        await run_for(rig.clock, 1)
    lines = [r.getMessage() for r in caplog.records if r.name == "runfleet.core.poller"]
    failed = [x for x in lines if "connection refused" in x]
    assert len(failed) == 1 and "retrying, attempt 1: refused" in failed[0] and "port 22" in failed[0]
    assert any(x.startswith("k2: reachable again after") and "(3 failed attempts)" in x for x in lines)


@pytest.mark.parametrize("mux", ["user", "session"])
async def test_check_master_failure_ensures_and_skips_the_tick(rig_factory: Callable[..., Rig], mux: str) -> None:
    rig = rig_factory(mux=mux)                                         # a session (§4.8) is checked like a master
    await settle()
    polls = rig.t.count("poll")
    rig.t.master_ok = False
    await run_for(rig.clock, 18)
    assert rig.t.count("poll") == polls                                # no probe while (re)making the master
    assert rig.t.calls.count("prepare") == 2


async def test_two_timeouts_reset_a_managed_master(rig_factory: Callable[..., Rig]) -> None:
    rig = rig_factory(mux="managed")
    await settle()
    rig.t.fail_next(ErrorKind.TIMEOUT, times=2)
    await run_for(rig.clock, 60)
    assert "reset_master" in rig.t.calls


async def test_two_probe_timeouts_keep_a_session_that_answers(rig_factory: Callable[..., Rig]) -> None:
    """A section stuck remotely (a hung NFS mount) times out tick after tick while the agent answers its pings:
    resetting would end a healthy Duo login that the BatchMode restart cannot redo (review: integration 7)."""
    rig = rig_factory(mux="session")
    await settle()
    rig.t.fail_next(ErrorKind.TIMEOUT, times=3)
    await run_for(rig.clock, 90)
    assert rig.t.count("poll") >= 4 and "reset_master" not in rig.t.calls


async def test_two_timeouts_reset_a_session_that_does_not_answer(rig_factory: Callable[..., Rig]) -> None:
    rig = rig_factory(mux="session")                                   # ended and started anew
    await settle()
    rig.t.master_ok = False
    rig.t.prepare_errors.extend([HostError(ErrorKind.TIMEOUT, "ssh session not answering")] * 2)
    await run_for(rig.clock, 120)
    assert "reset_master" in rig.t.calls


async def test_two_timeouts_on_user_master_suggest_restart(rig_factory: Callable[..., Rig]) -> None:
    rig = rig_factory(mux="user")
    await settle()
    rig.t.fail_next(ErrorKind.TIMEOUT, times=3)
    while rig.status.consecutive_failures < 2:
        await run_for(rig.clock, 1)
    assert "reset_master" not in rig.t.calls
    assert rig.status.error is not None and "press c to restart it" in rig.status.error.summary


async def test_session_refused_degrades_lanes(rig_factory: Callable[..., Rig]) -> None:
    rig = rig_factory(mux="managed")
    await settle()
    assert rig.lanes.on_demand.limit == 2
    rig.t.fail_next(HostError(ErrorKind.MUX, "ssh master trouble", "Session open refused by peer"))
    await run_for(rig.clock, 20)
    assert rig.lanes.on_demand.limit == 1 and rig.lanes.stream_limit == 1


async def test_collector_exception_is_internal_error(rig_factory: Callable[..., Rig]) -> None:
    rig = rig_factory()
    await settle()
    sched = rig.p.scheduler
    assert isinstance(sched, StubSlurm)
    sched.raise_on_ingest = True
    await run_for(rig.clock, 18)
    st = rig.status
    assert st.state is ConnState.DEGRADED and st.error is not None and st.error.kind is ErrorKind.INTERNAL
    assert "log id" in st.error.summary
    sched.raise_on_ingest = False
    await run_for(rig.clock, 70)
    assert rig.status.state is ConnState.OK


async def test_parse_error_from_collector_keeps_jobs(rig_factory: Callable[..., Rig]) -> None:
    rig = rig_factory()
    rig.t.set_result("slurm.squeue", "101 R")
    await settle()
    rig.t.set_result("slurm.squeue", "garbage")
    await run_for(rig.clock, 18)
    assert rig.status.state is ConnState.DEGRADED
    assert rig.status.sections["slurm.squeue"].error.kind is ErrorKind.PARSE   # type: ignore[union-attr]
    assert [j.key.id for j in rig.store.jobs()] == ["101"]


# ---------------------------------------------------------------- monitors and merge (§3.6)
async def test_persistent_monitor_view_with_ages(rig_factory: Callable[..., Rig]) -> None:
    StubProcess.views.clear()
    rig = rig_factory(WS)
    rig.t.set_result("nvidia.gpu", "0 50\n1 10")
    rig.t.set_result("process.ps", "642229 0")
    await settle()
    t_first = rig.clock.now()
    rig.t.set_result("nvidia.gpu", "", None, outcome=SectionOutcome.TIMEOUT)   # hung nvidia-smi
    await run_for(rig.clock, 12)
    view = StubProcess.views[-1]
    assert view.gpus_at == t_first and len(view.gpus) == 2
    assert view.gpus_age(rig.clock.now()) is not None and view.gpus_age(rig.clock.now()) >= 4   # type: ignore[operator]
    gpus = list(rig.store.gpus())
    assert [g.name for g in gpus] == ["annotated", "annotated"]        # scheduler output wins (monitors first)
    assert rig.status.state is ConnState.DEGRADED


def test_merge_rule_last_non_none_wins() -> None:
    a = CollectorOutput(gpus=(), metrics=None, caps_patch={"x": 1}, followups=frozenset({"a"}))
    b = CollectorOutput(gpus=None, procs=(), caps_patch={"y": 2}, followups=frozenset({"b"}))
    m = merge_outputs([a, b])
    assert m.gpus == () and m.procs == () and m.metrics is None
    assert m.caps_patch == {"x": 1, "y": 2} and m.followups == {"a", "b"}


def test_monitor_view_updates_only_returned_fields() -> None:
    v = MonitorView()
    v2 = update_monitor_view(v, CollectorOutput(), CLOCK_START)
    assert v2 is v
    v3 = update_monitor_view(v, CollectorOutput(gpus=()), CLOCK_START)
    assert v3.gpus_at == CLOCK_START and v3.metrics is None


async def test_ingest_every_collector_every_tick(rig_factory: Callable[..., Rig]) -> None:
    StubSlurm.ingests.clear()
    rig = rig_factory()
    await run_for(rig.clock, 60)
    assert len(StubSlurm.ingests) == rig.t.count("poll")


# ---------------------------------------------------------------- cached profile and redetect
async def test_cached_profile_polls_first_and_redetects_in_background(rig_factory: Callable[..., Rig]) -> None:
    rig = rig_factory(cached=True)
    await settle()
    assert [p.script.purpose for p in rig.t.probes][:1] == ["poll"]
    await run_for(rig.clock, 70)
    assert rig.t.count("detect") == 0                                  # caps fresh (detected "now")
    rig2 = Rig(SLURM, cached=True)
    rig2.p.caps_at = CLOCK_START - timedelta(hours=7)
    task = asyncio.ensure_future(rig2.p.run())
    await run_for(rig2.clock, 20)
    assert rig2.t.probes[0].script.purpose == "poll" and rig2.t.count("detect") == 1
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_redetect_keeps_known_usage_factors() -> None:
    """§5.1 / §5.2.11: a re-detection whose `slurm.qos` came back unreadable keeps the UsageFactors of the same
    cluster (job cost would otherwise show `×1?` until the next detection); another cluster's never carry over."""
    rig = Rig(SLURM, cached=True)
    rig.p.caps = replace(rig.p.caps, qos_usage_factor={"low": 0.0})   # type: ignore[arg-type]
    rig.p.caps_at = CLOCK_START - timedelta(hours=7)
    task = asyncio.ensure_future(rig.p.run())
    await run_for(rig.clock, 20)
    assert rig.t.count("detect") == 1
    assert rig.p.caps is not None and rig.p.caps.qos_usage_factor == {"low": 0.0}
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    new, old = stub_caps(SLURM), stub_caps(SLURM, qos_usage_factor={"low": 0.0})
    assert _keep_sticky(new, None) is new and _keep_sticky(new, replace(old, cluster_name="other")) is new
    assert _keep_sticky(replace(new, qos_usage_factor={"normal": 1.0}), old).qos_usage_factor == {"normal": 1.0}


def test_redetect_can_clear_removed_memory_reservations() -> None:
    old = stub_caps(SLURM, node_mem_spec_limits={"node-1": 4000})
    unread = replace(old, node_mem_spec_limits=None)
    assert _keep_sticky(unread, old).node_mem_spec_limits == {"node-1": 4000}
    assert _keep_sticky(replace(unread, cluster_name="other"), old).node_mem_spec_limits is None
    assert _keep_sticky(replace(unread, node_mem_spec_limits={}), old).node_mem_spec_limits == {}


async def test_idle_pause_stops_all_polling(rig_factory: Callable[..., Rig]) -> None:
    rig = rig_factory()
    await settle()
    rig.p.set_paused(True)
    n = len(rig.t.probes)
    await run_for(rig.clock, 600)
    assert len(rig.t.probes) == n
    rig.p.set_paused(False)
    await settle()
    assert len(rig.t.probes) == n + 1                                  # immediate refresh on resume


async def test_custom_poll_settings_change_the_tick(rig_factory: Callable[..., Rig]) -> None:
    host = replace(SLURM, slurm=SlurmSettings(poll_jobs=30))
    rig = rig_factory(host)
    await run_for(rig.clock, 5)
    assert rig.status.tick_interval == 30


async def test_detection_failure_is_retried_not_paused(rig_factory: Callable[..., Rig]) -> None:
    rig = rig_factory()
    rig.t.queue("detect.id", result("detect.id", "", 1, "id: cannot find name"))
    await settle()
    assert rig.status.error is not None and "detection failed" in rig.status.error.summary
    assert rig.status.next_poll_at is not None                         # backoff scheduled, not paused
    await run_for(rig.clock, 40)
    assert rig.t.count("detect") == 2 and rig.status.state is ConnState.OK


async def test_remote_shell_failure_pauses(rig_factory: Callable[..., Rig]) -> None:
    from runfleet.transport.classify import remote_shell_error

    rig = rig_factory()
    rig.t.fail_next(remote_shell_error(127, "sh: not found"))
    await settle()
    assert rig.status.state is ConnState.DEGRADED and rig.status.next_poll_at is None
    await run_for(rig.clock, 120)
    assert rig.t.count() == 1


async def test_collect_once_second_round_serves_groups_that_had_nothing_to_do() -> None:
    """M3 F9: logstat (and sstat/sinfo) had no paths/ids at the first snapshot tick and were marked served, so the
    snapshot never had log sizes. The follow-up round now also serves groups that produced no section."""
    from runfleet.backends.base import Cadence
    from runfleet.core.poller import BackendHooks
    from tests.unit import stubs

    class LogSlurm(stubs.StubSlurm):
        def cadences(self, ctx):  # type: ignore[no-untyped-def]
            return [*super().cadences(ctx), Cadence("slurm.logstat", 120.0, floor=60)]

        def sections(self, due, ctx):  # type: ignore[no-untyped-def]
            out = super().sections(due, ctx)
            if "slurm.logstat" in due and self.jobs:
                out.append(stubs.Section("slurm.logstat", "stat", timeout=10))
            return out

    hooks = BackendHooks(collectors=lambda: {**stubs.REGISTRY, "slurm": LogSlurm},
                         detect_sections=stubs.stub_detect_sections,
                         build_capabilities=stubs.stub_build_capabilities)
    clock = ManualClock(CLOCK_START)
    store = FleetStore([SLURM])
    t = FakeTransport(SLURM.name, clock=clock)
    t.set_result("detect.id", "user=me")
    t.set_result("slurm.squeue", "101 R")
    p = HostPoller(SLURM, t, store, clock, random.Random(1), HostLanes(asyncio.Semaphore(8), t.mux),
                   general=GeneralSettings(), hooks=hooks)
    assert await p.collect_once() is None
    polls = [r.names for r in t.probes if r.script.purpose == "poll"]
    assert len(polls) == 2 and "slurm.logstat" not in polls[0] and "slurm.logstat" in polls[1]


# ---------------------------------------------------------------- review regressions
@pytest.mark.parametrize("history_fails", [False, True])
async def test_finished_job_sstat_error_does_not_leave_idle_host_degraded(history_fails: bool) -> None:
    from runfleet.core.poller import BackendHooks
    from tests.backends.factories import ctx
    from tests.backends.slurm.test_collector import squeue

    cx = ctx("k2")
    clock = ManualClock(cx.now)
    store = FleetStore([cx.host])
    transport = FakeTransport(cx.host.name, clock=clock)
    transport.results["slurm.squeue"] = squeue()
    transport.queue("slurm.sstat", result("slurm.sstat", stderr="sstat: error: Unable to contact slurm controller "
                                                      "(connect failure)"))
    poller = HostPoller(cx.host, transport, store, clock, random.Random(1),
                        HostLanes(asyncio.Semaphore(8)), general=cx.general, hooks=BackendHooks.default(),
                        caps=replace(cx.caps, profile=("slurm",)), caps_at=cx.now)
    assert await poller.collect_once() is None
    assert poller.status.state is ConnState.DEGRADED
    assert not poller.status.sections["slurm.sstat"].ok

    # The next jobs tick sees an empty queue; usage is not due yet.
    transport.set_result("slurm.squeue")
    clock.advance(15)
    await poller.poll_tick()
    assert poller.status.state is ConnState.DEGRADED

    if history_fails:
        transport.set_result("slurm.sacct", rc=1, stderr="Problem talking to the database")
    clock.advance(120)
    await poller.poll_tick(force_all=True)
    usage = next(s for s in transport.probes[-1].script.sections if s.name == "slurm.sstat")
    assert usage.cmd == ":" and usage.meta["ids_raw"] == []   # no Slurm RPC on an idle host
    assert poller.status.sections["slurm.sstat"].ok
    assert poller.status.state is (ConnState.DEGRADED if history_fails else ConnState.OK)
    if history_fails:
        assert poller.status.error is not None and poller.status.error.section == "slurm.sacct"


async def test_logstat_timeout_does_not_outlive_the_last_running_job() -> None:
    """User report (a cluster stayed "degraded · slurm.logstat timed out" for hours): a logstat timed out while a job
    ran; the job ended, no log was left to stat, the section was no longer planned and its old timeout was kept
    forever. With nothing to stat the group now runs a no-op that replaces it, and no Slurm or stat command runs.
    (Since 0.9.3 a logstat failure no longer makes the host DEGRADED at all; the section's own status still has to
    clear.)"""
    from runfleet.core.poller import BackendHooks
    from tests.backends.factories import ctx
    from tests.backends.factories import result as section_result
    from tests.backends.slurm.test_collector import squeue

    cx = ctx("k2")
    clock = ManualClock(cx.now)
    store = FleetStore([cx.host])
    transport = FakeTransport(cx.host.name, clock=clock)
    transport.results["slurm.squeue"] = squeue()
    transport.results["slurm.logstat"] = section_result("slurm.logstat", rc=None, outcome=SectionOutcome.TIMEOUT)
    poller = HostPoller(cx.host, transport, store, clock, random.Random(1),
                        HostLanes(asyncio.Semaphore(8)), general=cx.general, hooks=BackendHooks.default(),
                        caps=replace(cx.caps, profile=("slurm",)), caps_at=cx.now)
    assert await poller.collect_once() is None
    assert not poller.status.sections["slurm.logstat"].ok
    assert poller.status.state is ConnState.OK                 # log sizes are advisory: the host is not DEGRADED

    transport.set_result("slurm.squeue")                       # the last running job ended
    del transport.results["slurm.logstat"]                     # (the fake answers by name, whatever the command)
    for _ in range(3):                                         # jobs, then logstat (and the rest) come due
        clock.advance(300)
        await poller.poll_tick(force_all=True)
    stat = [s for r in transport.probes for s in r.script.sections if s.name == "slurm.logstat"][-1]
    assert stat.cmd == ":" and stat.meta["paths"] == []        # nothing ran on the cluster for it
    assert poller.status.sections["slurm.logstat"].ok
    assert poller.status.state is ConnState.OK, poller.status.error


async def test_slow_successful_probe_is_fresh_when_it_lands(rig_factory: Callable[..., Rig]) -> None:
    rig = rig_factory(latency=12.0)                                    # detect 0..12 s, first poll 12..24 s
    await run_for(rig.clock, 24)
    assert rig.t.count("poll") == 1
    assert rig.status.last_ok == CLOCK_START + timedelta(seconds=24)   # receipt time, not the 12 s sample time
    assert not rig.store.hosts["k2"].stale(rig.clock.now())


async def test_backoff_never_overflows_after_days_of_failures(rig_factory: Callable[..., Rig]) -> None:
    rig = rig_factory()
    await settle()
    rig.p._consecutive = 2000
    await rig.p._on_transport_failure(HostError(ErrorKind.TIMEOUT, "timed out"))
    assert rig.status.next_poll_at is not None
    from runfleet.backends.base import Cadence
    rig.p._group_fail["slurm.jobs"] = 5000
    assert rig.p.effective_period(Cadence("slurm.jobs", 15.0, floor=10)) <= 15.0 * 2 ** 16


async def test_profile_rebuild_drops_sections_of_departed_collectors(rig_factory: Callable[..., Rig]) -> None:
    from runfleet.models import SectionStatus
    rig = rig_factory()
    await settle()
    gone = SectionStatus("nvidia.gpu", "failed", ok=False, rc=9, ms=3, last_ok=None,
                         error=HostError(ErrorKind.REMOTE, "nvidia.gpu: failed (rc 9)", section="nvidia.gpu"))
    rig.store.set_status("k2", replace(rig.status, sections={**rig.status.sections, "nvidia.gpu": gone}))
    rig.p._rebuild_profile(stub_caps(SLURM))                           # slurm + procfs: no nvidia any more
    assert "nvidia.gpu" not in rig.status.sections and "slurm.squeue" in rig.status.sections
    rig.p.wake("manual")
    await run_for(rig.clock, 4)
    assert rig.status.state is ConnState.OK


async def test_unchanged_jobmeta_is_touched_hourly() -> None:
    class RecCache:
        def __init__(self) -> None:
            self.jobmeta: list[float] = []

        def put_jobmeta(self, host: str, metas: list) -> None:  # type: ignore[type-arg]
            self.jobmeta.extend(m.last_seen for m in metas)

        def __getattr__(self, name: str):  # type: ignore[no-untyped-def]
            return lambda *a, **k: None

    clock = ManualClock(CLOCK_START)
    store = FleetStore([SLURM])
    t = FakeTransport(SLURM.name, clock=clock)
    t.set_result("detect.id", "user=me")
    t.set_result("slurm.squeue", "101 R")
    cache = RecCache()
    p = HostPoller(SLURM, t, store, clock, random.Random(1), HostLanes(asyncio.Semaphore(8), t.mux),
                   general=GeneralSettings(), hooks=STUB_HOOKS, cache=cache)  # type: ignore[arg-type]
    task = asyncio.ensure_future(p.run())
    try:
        await run_for(clock, 2 * 3600 + 60, step=5.0)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert 2 <= len(cache.jobmeta) <= 4, cache.jobmeta                 # first sighting + ~hourly touches


# ---------------------------------------------------------------- advisory sections, retiring stale failures
class _ExtraSlurm(StubSlurm):
    """StubSlurm plus the shapes of the real collector's conditional groups: `slurm.priority` exists only while
    `pending` (sprio), `slurm.account` plans sbank only while `want_bank`, the `slurm.vanished` event plans sacct_ids
    when fired, and `slurm.logstat` is advisory."""

    pending = True
    want_bank = True
    broken_cadences = False
    occupants_sinfo = False

    def cadences(self, ctx):  # type: ignore[no-untyped-def]
        from runfleet.backends.base import Cadence
        if type(self).broken_cadences:
            raise ValueError("cadence bug")
        extra = [Cadence("slurm.account", 600.0, floor=60), Cadence("slurm.vanished", 0.0, mode="event"),
                 Cadence("slurm.logstat", 120.0, floor=60)]
        if type(self).pending:
            extra.append(Cadence("slurm.priority", 600.0, floor=60))
        return [*super().cadences(ctx), *extra]

    def sections(self, due, ctx):  # type: ignore[no-untyped-def]
        from tests.unit import stubs
        out = super().sections(due, ctx)
        if "slurm.priority" in due:
            out.append(stubs.Section("slurm.sprio", "sprio", timeout=15))
        if "slurm.account" in due:
            out.append(stubs.Section("slurm.acct_share", "sshare -A x", timeout=15))
            if type(self).want_bank:
                out.append(stubs.Section("slurm.acct_sbank", "sbank", timeout=20))
        if "slurm.vanished" in due:
            out.append(stubs.Section("slurm.sacct_ids", "sacct -j 7", timeout=30))
        if "slurm.logstat" in due:
            out.append(stubs.Section("slurm.logstat", "stat x", timeout=10, advisory=True, late=True))
        if "slurm.occupants" in due and type(self).occupants_sinfo and "slurm.sinfo" not in {x.name for x in out}:
            out.insert(0, stubs.Section("slurm.sinfo", "sinfo", timeout=20))   # like the real occupants group
        return out


def _extra_rig(**flags: bool) -> tuple[HostPoller, FakeTransport, ManualClock]:
    from runfleet.core.poller import BackendHooks
    from tests.unit import stubs

    cls = type("ExtraSlurm", (_ExtraSlurm,), dict(flags))
    hooks = BackendHooks(collectors=lambda: {**stubs.REGISTRY, "slurm": cls},
                         detect_sections=stubs.stub_detect_sections,
                         build_capabilities=stubs.stub_build_capabilities)
    clock = ManualClock(CLOCK_START)
    t = FakeTransport(SLURM.name, clock=clock)
    t.set_result("detect.id", "user=me")
    t.set_result("slurm.squeue", "101 R")
    p = HostPoller(SLURM, t, FleetStore([SLURM]), clock, random.Random(1), HostLanes(asyncio.Semaphore(8), t.mux),
                   general=GeneralSettings(), hooks=hooks)
    p._cls = cls  # type: ignore[attr-defined]
    return p, t, clock


def _timeout(t: FakeTransport, name: str) -> None:
    t.set_result(name, rc=124)


async def test_an_advisory_section_failing_never_makes_the_host_degraded() -> None:
    """A stalled file system held the log `stat` for minutes; log sizes are extra information, not the jobs. The failure is
    kept on the section (host detail, `e`) and its group still backs off, but the host stays OK."""
    p, t, clock = _extra_rig()
    _timeout(t, "slurm.logstat")
    assert await p.collect_once() is None
    sec = p.status.sections["slurm.logstat"]
    assert not sec.ok and sec.outcome == "timeout"
    assert p.status.state is ConnState.OK and p.status.error is None
    assert p._group_fail.get("slurm.logstat") == 1                      # it still backs off


async def test_a_failure_of_a_group_that_left_the_cadences_is_retired() -> None:
    """sprio timed out while a job was pending; the job started, `slurm.priority` left the cadences and sprio was
    never planned again: the host stayed DEGRADED until a restart."""
    p, t, clock = _extra_rig()
    _timeout(t, "slurm.sprio")
    assert await p.collect_once() is None
    assert p.status.state is ConnState.DEGRADED and not p.status.sections["slurm.sprio"].ok
    p._cls.pending = False                                              # type: ignore[attr-defined]
    clock.advance(30)
    await p.poll_tick()
    assert "slurm.sprio" not in p.status.sections
    assert p.status.state is ConnState.OK, p.status.error


async def test_a_group_that_is_due_but_plans_nothing_keeps_its_failure() -> None:
    """Review: a collector may hold a failing section back on purpose (nvidia-smi hung 3 times: GPU polling paused
    for 5 min). "Due but nothing planned" is not "nothing left to look up": the failure stays."""
    p, t, clock = _extra_rig()
    _timeout(t, "slurm.acct_sbank")
    assert await p.collect_once() is None
    assert p.status.state is ConnState.DEGRADED
    p._cls.want_bank = False                                            # type: ignore[attr-defined]
    clock.advance(1300)                                                 # backed off ×2: the group is due again
    await p.poll_tick()
    assert p.status.sections["slurm.acct_share"].ok and not p.status.sections["slurm.acct_sbank"].ok
    assert p.status.state is ConnState.DEGRADED


async def test_a_section_two_groups_plan_stays_failed_while_one_of_them_is_left() -> None:
    """Review: slurm.sinfo is planned by slurm.nodes and by the host detail's slurm.occupants. Closing the detail
    must retire the occupants failure, not sinfo's: slurm.nodes still runs it."""
    p, t, clock = _extra_rig(occupants_sinfo=True)
    _timeout(t, "slurm.sinfo")
    _timeout(t, "slurm.occupants")
    assert await p.collect_once() is None
    p.set_visibility(Visibility.FOCUSED)
    clock.advance(15)
    await p.poll_tick(force_all=True)
    clock.advance(30)                                                   # an occupants-only tick plans sinfo
    p._forced.add("slurm.occupants")
    await p.poll_tick()
    assert not p.status.sections["slurm.occupants"].ok and not p.status.sections["slurm.sinfo"].ok
    p.set_visibility(Visibility.VISIBLE)
    clock.advance(15)
    await p.poll_tick()
    assert "slurm.occupants" not in p.status.sections                  # the detail is closed: gone
    assert not p.status.sections["slurm.sinfo"].ok and p.status.state is ConnState.DEGRADED


async def test_a_retired_failure_that_comes_back_keeps_its_last_success() -> None:
    """Review: retiring dropped last_ok, so the same failure coming back later read as "never worked"."""
    p, t, clock = _extra_rig()
    assert await p.collect_once() is None
    worked = p.status.sections["slurm.sprio"].last_ok
    assert worked is not None
    _timeout(t, "slurm.sprio")
    clock.advance(1300)
    await p.poll_tick()
    assert not p.status.sections["slurm.sprio"].ok
    p._cls.pending = False                                              # type: ignore[attr-defined]
    clock.advance(15)
    await p.poll_tick()
    assert "slurm.sprio" not in p.status.sections
    p._cls.pending = True                                               # type: ignore[attr-defined]
    clock.advance(15)
    await p.poll_tick(force_all=True)
    assert not p.status.sections["slurm.sprio"].ok and p.status.sections["slurm.sprio"].last_ok == worked


async def test_an_event_section_not_run_again_is_retired_after_a_while() -> None:
    """sacct -j for a vanished job timed out; the accounting window then resolved the job, so the lookup was never
    retried. The failure counts for EVENT_RETIRE_S (the retries of a still-vanished job refresh it), then goes."""
    from runfleet.core.poller import EVENT_RETIRE_S

    p, t, clock = _extra_rig()
    assert await p.collect_once() is None
    _timeout(t, "slurm.sacct_ids")
    p._events.add("slurm.vanished")
    clock.advance(15)
    await p.poll_tick(force_all=True)
    assert p.status.state is ConnState.DEGRADED and not p.status.sections["slurm.sacct_ids"].ok
    clock.advance(EVENT_RETIRE_S / 2)
    await p.poll_tick()
    assert p.status.state is ConnState.DEGRADED                         # not yet: a retry may still come
    clock.advance(EVENT_RETIRE_S / 2 + 15)
    await p.poll_tick()
    assert "slurm.sacct_ids" not in p.status.sections
    assert p.status.state is ConnState.OK, p.status.error


async def test_nothing_is_retired_while_the_collector_cannot_say_its_groups() -> None:
    p, t, clock = _extra_rig()
    _timeout(t, "slurm.sprio")
    assert await p.collect_once() is None
    assert p.status.state is ConnState.DEGRADED
    p._cls.broken_cadences = True                                       # type: ignore[attr-defined]
    p._update_sections({}, p._plan({}, p.context(), p._cadences(p.context())), [], clock.now())
    assert not p.status.sections["slurm.sprio"].ok                      # unknown groups: kept, not "gone"
