import dataclasses
import numpy as np
import pandas as pd
import pytest

from src.evaluation.world import World, CsvCarbon, scale_workloads
from src.evaluation.policies import (ASOPolicy, Ctx, LeastLoadedPolicy, CarbonGreedyLoadAware, StayPolicy)
from src.evaluation.sensitivity import make_pod
from src.layer4_digital_twin.runtime_model_v3 import RuntimeModelV3, sample_log_durations, QS


def test_tradeoff_profile_makes_eu_slowest_but_default_does_not():
    d, t = World(0), World(0, profile="tradeoff")
    assert d.rep_node["DC_EU"].mips_rating > d.rep_node["DC_ASIA"].mips_rating
    assert t.rep_node["DC_EU"].mips_rating < min(t.rep_node["DC_ASIA"].mips_rating, t.rep_node["DC_US"].mips_rating)


def test_congestion_inflates_runtime_only_above_threshold_and_forks_are_independent():
    w = World(0, congestion=True, slots_per_node=2)            # 6 slots per region
    assert w.inflation("DC_EU", 0.0) == 1.0
    for _ in range(12):
        w.add_job("DC_EU", 0.0, 1000.0)
    assert w.inflation("DC_EU", 10.0) > 1.5
    assert w.inflation("DC_EU", 2000.0) == 1.0                  # jobs finished
    assert w.fork().load("DC_EU", 10.0) == 0.0
    assert World(0).inflation("DC_EU", 10.0) == 1.0              # off by default


def test_realise_registers_load_and_slows_the_next_job():
    w = World(0, congestion=True, slots_per_node=1)
    pod = make_pod(3600.0)
    src = w.node_by_id[pod.source_node]
    first = w.realise(pod, src, src, 0.0)
    for k in range(6):
        w.realise(dataclasses.replace(pod, pod_id=f"p{k}"), src, src, 0.0)
    later = w.realise(dataclasses.replace(pod, pod_id="late"), src, src, 10.0)
    assert later.finish_sec > first.finish_sec * 1.2


def test_least_loaded_and_load_filter_avoid_busy_region():
    w = World(0, congestion=True, slots_per_node=2)
    for _ in range(10):
        w.add_job("DC_EU", 0.0, 1e6)
    ctx = Ctx(make_pod(600.0), 5.0, 600.0, 60.0)
    assert w.node_by_id[LeastLoadedPolicy().decide(w, ctx).node_id].region != "DC_EU"
    assert w.node_by_id[CarbonGreedyLoadAware().decide(w, ctx).node_id].region != "DC_EU"   # EU is cleanest but full


def test_aso_headroom_guard_refuses_to_overload_target_region():
    w = World(0, congestion=True, slots_per_node=2)
    for _ in range(5):
        w.add_job("DC_EU", 0.0, 1e6)                              # EU at 83% already
    pod = make_pod(8 * 3600.0)
    ctx = Ctx(pod, 0.0, pod.duration_sec, 0.1 * pod.duration_sec)
    d = ASOPolicy(n_mc=100).decide(w, ctx)
    assert w.node_by_id[d.node_id].region != "DC_EU"


def test_v3_quantiles_are_monotone_and_calibrated_on_toy_data():
    rng = np.random.default_rng(0)
    base = make_pod(100.0)
    pods = []
    for i in range(900):
        long = rng.random() < 0.5
        p = dataclasses.replace(base, pod_id=f"p{i}", cpu_request=0.5 if long else 0.05, priority=200 if long else 10,
                                duration_sec=float(rng.lognormal(np.log(3000 if long else 100), 0.2)), start_time_micro=i)
        pods.append(p)
    m = RuntimeModelV3(random_state=1)
    m.train_time_split(pods, train_ratio=0.8)
    q = m.quantiles_log(pods[-1])
    assert np.all(np.diff(q) >= 0)
    met = m.get_metrics()
    assert 80 <= met["interval_coverage_pct"] <= 100
    assert met["sigma_log"] < 0.6                                 # separable classes -> narrow, informative intervals
    s = sample_log_durations(q, 1000, np.random.default_rng(0))
    assert q[0] - 1 <= s.min() and s.max() <= q[-1] + 1


def test_v3_refuses_constant_targets():
    base = make_pod(5.0)
    pods = [dataclasses.replace(base, pod_id=f"p{i}", start_time_micro=i) for i in range(100)]
    with pytest.raises(ValueError):
        RuntimeModelV3().train_time_split(pods)


def test_csv_carbon_uses_profile_as_forecast_and_series_as_truth(tmp_path):
    rows = []
    idx = pd.date_range("2026-01-01", periods=72, freq="h", tz="UTC")
    for r, base in (("DC_EU", 200), ("DC_US", 400), ("DC_ASIA", 500)):
        for k, ts in enumerate(idx):
            rows.append((r, ts.isoformat(), base + 50 * np.sin(2 * np.pi * ts.hour / 24) + (30 if k >= 48 else 0)))
    f = tmp_path / "ci.csv"
    pd.DataFrame(rows, columns=["region", "timestamp", "carbon_intensity"]).to_csv(f, index=False)
    w = World(0, carbon_csv=str(f))
    t = 60 * 3600.0                                               # day 3, which has the +30 deviation
    assert w.ci_truth("DC_EU", t)[0] > w.ci_forecast("DC_EU", t)[0] + 5
    assert w.ci_forecast("DC_EU", t)[0] < w.ci_forecast("DC_US", t)[0]
    with pytest.raises(ValueError):
        pd.DataFrame(rows[:72], columns=["region", "timestamp", "carbon_intensity"]).to_csv(f, index=False)
        CsvCarbon(str(f))                                         # missing regions