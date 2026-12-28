"""[WP2] Registry (builtins + entry points) and detection: detect sections, capability merge, profile choice (§5.1)."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest

from runfleet import config
from runfleet.backends import registry
from runfleet.backends.base import Collector
from runfleet.backends.common.nvidia import NvidiaMonitor
from runfleet.backends.common.procfs import ProcfsMonitor
from runfleet.backends.detect import build_capabilities, choose_profile, detect_sections, parse_tz
from runfleet.backends.process.collector import ProcessCollector
from runfleet.backends.slurm.collector import SlurmCollector
from runfleet.errors import ConfigError, RunFleetError
from runfleet.models import DETECT_REV
from runfleet.probe.section import Section, SectionResult
from tests.backends.factories import NOW, caps, fixture_result, host_config, result
from tests.conftest import sample


def tools_from_commands_fixture(host: str) -> str:
    """`commands` fixture (`name /path` or `name MISSING`) → what detect.tools prints (present names only)."""
    out = []
    for line in sample(host, "commands").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].startswith("/"):
            out.append(parts[0])
    return "\n".join(out)


def id_result(user: str, tz: str = "-0500", epoch: int | None = None) -> SectionResult:
    e = int(NOW.timestamp()) + 3 if epoch is None else epoch
    return result("detect.id", f"user={user}\nuid=610001\nhost=login02\ntz={tz}\nepoch={e}")


def test_builtin_registry() -> None:
    reg = registry.collectors()
    assert reg["slurm"] is SlurmCollector and reg["process"] is ProcessCollector
    assert reg["nvidia"] is NvidiaMonitor and reg["procfs"] is ProcfsMonitor
    assert all(cls.name == name for name, cls in reg.items())


class _EP:
    def __init__(self, name: str, target: Any, fail: bool = False) -> None:
        self.name, self.value, self._target, self._fail = name, f"pkg:{name}", target, fail

    def load(self) -> Any:
        if self._fail:
            raise ImportError("boom")
        return self._target


class PbsCollector(ProcessCollector):
    name = "pbs"

    @classmethod
    def capability_sections(cls, host: config.HostConfig) -> list[Section]:
        return [Section("pbs.info", "qstat --version")]

    @classmethod
    def ingest_capabilities(cls, results: Any) -> dict[str, object]:
        return {"cluster_name": "pbs-cluster"}


def test_entry_points_and_broken_plugins(monkeypatch: pytest.MonkeyPatch) -> None:
    eps = [_EP("pbs", PbsCollector), _EP("broken", None, fail=True), _EP("notacollector", object),
           _EP("wrongname", PbsCollector), _EP("slurm", PbsCollector)]
    monkeypatch.setattr(registry, "entry_points", lambda group: eps if group == registry.ENTRY_POINT_GROUP else [])
    reg = registry.collectors()
    assert reg["pbs"] is PbsCollector
    assert "broken" not in reg and "notacollector" not in reg and "wrongname" not in reg
    assert reg["slurm"] is SlurmCollector                 # builtins cannot be shadowed


def test_detect_sections() -> None:
    secs = detect_sections(host_config("k2"), registry.collectors())
    names = [s.name for s in secs]
    assert names[:2] == ["detect.id", "detect.tools"]
    assert set(names) == {"detect.id", "detect.tools", "slurm.version", "slurm.config", "slurm.assoc",
                          "slurm.parts", "slurm.memspec", "slurm.qos", "slurm.sacctfmt", "slurm.gputres", "nvidia.version"}
    by = {s.name: s for s in secs}
    assert by["slurm.version"].requires == ("sinfo",) and by["nvidia.version"].requires == ("nvidia-smi",)
    assert "date +%z" in by["detect.id"].cmd and "command -v" in by["detect.tools"].cmd
    assert "-E now" in by["slurm.gputres"].cmd
    assert " sshare sreport sbank;" in by["detect.tools"].cmd and by["slurm.qos"].requires == ("sacctmgr",)


class _BadCaps(Collector):
    name = "bad"

    @classmethod
    def applicable(cls, caps: Any, host: Any) -> bool:
        return False

    @classmethod
    def capability_sections(cls, host: Any) -> list[Any]:
        raise RuntimeError("plugin bug")

    @classmethod
    def ingest_capabilities(cls, results: Any) -> Any:
        raise RuntimeError("plugin bug")

    def cadences(self, ctx: Any) -> list[Any]:
        return []

    def sections(self, due: Any, ctx: Any) -> list[Any]:
        return []

    def ingest(self, results: Any, ctx: Any, monitors: Any) -> Any:
        raise NotImplementedError


def test_k2_capabilities_and_profile() -> None:
    reg = {**registry.collectors(), "bad": _BadCaps}
    assert [s.name for s in detect_sections(host_config("k2"), reg)][:2] == ["detect.id", "detect.tools"]
    results = {
        "detect.id": id_result("alice0001"),
        "detect.tools": result("detect.tools", tools_from_commands_fixture("k2")),
        "slurm.version": fixture_result("slurm.version", "k2", "sinfo_version"),
        "slurm.config": fixture_result("slurm.config", "k2", "slurm_config"),
        "slurm.memspec": result("slurm.memspec", "n-31-01 4000"),
        "slurm.assoc": fixture_result("slurm.assoc", "k2", "sacctmgr_assoc"),
        "slurm.gputres": fixture_result("slurm.gputres", "k2", "sacct_completed_gpu_tres"),
        "nvidia.version": result("nvidia.version", "", 127, "missing:nvidia-smi"),
    }
    c = build_capabilities(results, host_config("k2"), NOW, reg)
    assert c.remote_user == "alice0001" and c.uid == 610001 and c.login_host == "login02"
    assert c.tz_offset == timedelta(hours=-5) and c.clock_skew == timedelta(seconds=3)
    assert {"squeue", "sacct", "sstat", "timeout"} <= c.tools and "nvidia-smi" not in c.tools
    assert c.profile == ("slurm", "procfs")
    assert c.slurm_version == "25.05.8" and c.cluster_name == "k2" and c.gpu_tres is True
    assert c.slurm_config["PreemptMode"] == "REQUEUE" and c.acct_gather_freq_s == 30
    assert c.driver_version is None
    assert c.qos_usage_factor == {} and c.partition_charges == ()       # no slurm.qos / slurm.parts here
    assert c.detect_rev == DETECT_REV == 5
    assert c.node_mem_spec_limits == {"n-31-01": 4000}


def test_charging_rules_reach_capabilities() -> None:
    """Account (§5.2.11): slurm.qos and the partition lines become Capabilities fields that pass _check_types."""
    results = {
        "detect.id": id_result("alice07", "-0700"),
        "detect.tools": result("detect.tools", "squeue\nsinfo\nsacctmgr\nscontrol\nsreport\nsbank"),
        "slurm.config": fixture_result("slurm.config", "lyra", "slurm_config"),
        "slurm.assoc": fixture_result("slurm.assoc", "lyra", "sacctmgr_assoc"),
        "slurm.parts": fixture_result("slurm.parts", "lyra", "scontrol_partitions_charges"),
        "slurm.qos": fixture_result("slurm.qos", "lyra", "sacctmgr_qos"),
    }
    c = build_capabilities(results, host_config("lyra"), NOW, registry.collectors())
    assert {"sreport", "sbank"} <= c.tools
    assert c.qos_usage_factor["low"] == 0.0 and c.qos_usage_factor["high"] == 2.0
    assert [p.partition for p in c.partition_charges if p.billing_weights] == ["gpu", "gpu-highmem", "gpuxl"]


class _WrongCharges(ProcessCollector):
    name = "wrong"

    @classmethod
    def capability_sections(cls, host: Any) -> list[Any]:
        return []

    @classmethod
    def ingest_capabilities(cls, results: Any) -> Any:
        return {"partition_charges": ["gpu"]}            # a list, not a tuple


def test_check_types_rejects_wrong_charging_rules() -> None:
    detected = {"detect.id": id_result("x")}
    collectors = {"wrong": _WrongCharges}
    assert build_capabilities(detected, host_config("k2"), NOW, collectors).partition_charges == ()
    with pytest.raises(RunFleetError, match="partition_charges"):
        build_capabilities(detected, host_config("k2", backend="wrong"), NOW, collectors)


def test_workstation_capabilities() -> None:
    results = {"detect.id": id_result("alice07", "-0700"),
               "detect.tools": result("detect.tools", tools_from_commands_fixture("lynx")),
               "nvidia.version": result("nvidia.version", sample("lynx", "nvidia_smi_version"))}
    c = build_capabilities(results, host_config("lynx"), NOW, registry.collectors())
    assert c.profile == ("process", "nvidia", "procfs") and c.driver_version == "610.43.02"
    assert c.tz_offset == timedelta(hours=-7) and c.gpu_tres is None


def test_detect_id_failures() -> None:
    reg = registry.collectors()
    with pytest.raises(RunFleetError):
        build_capabilities({}, host_config("k2"), NOW, reg)
    with pytest.raises(RunFleetError):
        build_capabilities({"detect.id": result("detect.id", "", 1, "sh: id: not found")}, host_config("k2"), NOW, reg)
    with pytest.raises(RunFleetError):
        build_capabilities({"detect.id": result("detect.id", "user=x\ntz=CEST\nepoch=1")}, host_config("k2"), NOW,
                           reg)


def test_choose_profile_rules() -> None:
    slurm_tools = frozenset({"squeue", "sinfo"})
    assert choose_profile(caps("k2", tools=slurm_tools), host_config("k2")) == ("slurm", "procfs")
    assert choose_profile(caps("k2", tools=slurm_tools | {"nvidia-smi"}), host_config("k2")) == \
        ("slurm", "procfs", "nvidia")
    assert choose_profile(caps("lynx", tools=frozenset({"nvidia-smi"})), host_config("lynx")) == \
        ("process", "nvidia", "procfs")
    assert choose_profile(caps("lynx", tools=frozenset({"ps"})), host_config("lynx")) == ("process", "procfs")
    assert choose_profile(caps("lynx", tools=frozenset()), host_config("lynx", backend="slurm")) == \
        ("slurm", "procfs")
    assert choose_profile(caps("k2", tools=slurm_tools), host_config("k2", backend="workstation")) == \
        ("process", "procfs")
    assert SlurmCollector.applicable(caps("k2", tools=slurm_tools), host_config("k2"))
    assert not ProcessCollector.applicable(caps("k2", tools=slurm_tools), host_config("k2"))
    assert NvidiaMonitor.applicable(caps("lynx"), host_config("lynx"))
    assert ProcfsMonitor.applicable(caps("lynx"), host_config("lynx"))


def test_scheduler_plugin_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    class Monitor(NvidiaMonitor):
        name = "mon"

    eps = [_EP("pbs", PbsCollector), _EP("mon", Monitor)]
    for module in (registry, config):
        monkeypatch.setattr(module, "entry_points", lambda group: eps)
    cfg, _ = config.parse_config({"host": [{"name": "lynx", "backend": "pbs"}]})
    host = cfg.hosts[0]
    detected = {"detect.id": id_result("me"), "detect.tools": result("detect.tools", "ps\nnvidia-smi")}
    reg = registry.collectors()
    assert reg["mon"] is Monitor
    assert "pbs.info" in {s.name for s in detect_sections(host, reg)}
    selected = build_capabilities(detected, host, NOW, reg)
    assert selected.profile == ("pbs", "nvidia", "procfs") and selected.cluster_name == "pbs-cluster"
    assert build_capabilities({"detect.id": id_result("me")}, host, NOW, reg).profile == ("pbs", "procfs")
    for backend in ("auto", "slurm", "workstation"):
        other = config.HostConfig("lynx", "lynx", backend=backend)
        assert "pbs.info" not in {s.name for s in detect_sections(other, reg)}
        assert build_capabilities(detected, other, NOW, reg) == build_capabilities(detected, other, NOW, registry.BUILTIN)
    with pytest.raises(ConfigError, match="workstation, mon, pbs"):          # a typo is still an error at once
        config.parse_config({"host": [{"name": "lynx", "backend": "pbz"}]})
    with pytest.raises(RunFleetError, match="not an installed scheduler plugin"):
        build_capabilities(detected, host, NOW, registry.BUILTIN)
    with pytest.raises(RunFleetError, match="not an installed scheduler plugin"):
        build_capabilities(detected, config.HostConfig("lynx", "lynx", backend="mon"), NOW, reg)


def test_parse_tz() -> None:
    assert parse_tz("+0530") == timedelta(hours=5, minutes=30)
    assert parse_tz("-07:00") == timedelta(hours=-7)
    with pytest.raises(ValueError):
        parse_tz("EST")
