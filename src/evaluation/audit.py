"""
Pre-flight audit: run this BEFORE any experiment or live run.

    python -m src.evaluation.audit --csv-path data/borg_traces_data.csv

Checks (PASS / WARN / FAIL):
  data      file, row count, duplicate pod ids, DURATION DISTRIBUTION (catches a wrong compression factor)
  leakage   share of test jobs whose Borg collection also appears in training
  model     runtime-model error and whether its uncertainty interval is calibrated / usably narrow
  units     J <-> kWh conversion sanity
  carbon    which carbon-intensity source is in use (simulated vs real)
  k8s       cluster reachable, labelled nodes, pods and scheduler name
  kepler    /metrics reachable, which metric families exist, whether per-container series exist
Also writes results/audit/manifest.json (git hash, package versions, data checksum) for reproducibility.
"""
import argparse
import hashlib
import json
import platform
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ROWS = []


def rec(area, status, msg):
    ROWS.append((area, status, msg))
    icon = {"PASS": "[ OK ]", "WARN": "[WARN]", "FAIL": "[FAIL]"}[status]
    print(f"{icon} {area:8s} {msg}")


def check_data(csv: Path):
    if not csv.exists():
        rec("data", "FAIL", f"{csv} not found (run from the project root)")
        return None
    from src.layer1_infra.trace_loader import TraceLoader
    pods = TraceLoader(str(csv)).load_trace_batch(limit=2000, compression_factor=10.0)
    rec("data", "PASS" if len(pods) >= 500 else "WARN", f"{len(pods)} workloads loaded (compression_factor=10)")
    ids = [p.pod_id for p in pods]
    d = len(ids) - len(set(ids))
    rec("data", "PASS" if d == 0 else "WARN", f"{d} duplicate pod ids")
    dur = np.array([p.duration_sec for p in pods])
    uniq, floor = len(np.unique(dur)), float(np.mean(dur <= 5.0))
    if np.ptp(dur) < 1e-6:
        rec("data", "FAIL", "all durations identical -> a runtime model cannot learn (check compression_factor)")
    elif floor > 0.8:
        rec("data", "WARN", f"{100 * floor:.0f}% of durations sit at the 5 s floor ({uniq} distinct values)")
    else:
        rec("data", "PASS", f"durations: {uniq} distinct values, median {np.median(dur):.0f}s, "
                            f"{100 * floor:.0f}% at the 5 s floor, p90 {np.percentile(dur, 90):.0f}s")
    return pods


def check_leakage_and_model(pods):
    from src.evaluation.world import scale_workloads
    ps = sorted(scale_workloads(pods, 120, "mixed"), key=lambda p: p.start_time_micro)
    cut = int(0.7 * len(ps))
    coll = lambda p: p.pod_id.split("-")[1] if p.pod_id.count("-") >= 2 else p.pod_id
    train_c = {coll(p) for p in ps[:cut]}
    ov = np.mean([coll(p) in train_c for p in ps[cut:]])
    rec("leakage", "PASS" if ov < 0.10 else "WARN",
        f"{100 * ov:.0f}% of test jobs belong to a collection also seen in training (time split)"
        + ("" if ov < 0.10 else " -> use a grouped split by collection id for the final numbers"))
    from src.layer4_digital_twin.runtime_model_v2 import RuntimeModelV2
    from src.layer4_digital_twin.gbr_predictor import GBRRuntimePredictor
    m1, m2 = GBRRuntimePredictor(random_state=42), RuntimeModelV2(random_state=42)
    for m in (m1, m2):
        m.train_time_split(ps[:cut], train_ratio=0.8)
    a, b = m1.get_metrics(), m2.get_metrics()
    rec("model", "PASS" if b["mae"] <= a["mae"] else "WARN",
        f"MAE v1 {a['mae']:.1f}s vs v2 {b['mae']:.1f}s; R2 v1 {a['r2']:.2f} v2 {b['r2']:.2f}")
    cov = b["interval_coverage_pct"]
    rec("model", "PASS" if abs(cov - 90) <= 8 else "WARN", f"v2 90% interval covers {cov:.0f}% of held-out jobs")
    sg = b["sigma_log"]
    rec("model", "PASS" if sg < 0.5 else "WARN",
        f"relative uncertainty sigma_log={sg:.2f}" + ("" if sg < 0.5 else
        " -> too wide: the risk gate will block most migrations; improve features / split short vs long jobs"))


def check_units():
    kwh = 100.0 * 3600.0 / 3.6e6
    rec("units", "PASS" if abs(kwh - 0.1) < 1e-12 else "FAIL", "100 W for 1 h = 0.1 kWh (J/3.6e6) converts correctly")


def check_carbon():
    import os
    if os.environ.get("ELECTRICITYMAP_API_KEY"):
        rec("carbon", "WARN", "API key set, but the benchmark/dashboard still use the SIMULATED diurnal curves; "
                              "the live API only returns 'now' values and may be sandbox data")
    else:
        rec("carbon", "WARN", "carbon intensity is SIMULATED (diurnal curves) - label results accordingly")


def check_k8s():
    try:
        from src.layer1_infra import k8s_deployer
        if not k8s_deployer.is_cluster_reachable(timeout_sec=2.0):
            rec("k8s", "WARN", "cluster not reachable (start Docker Desktop; kubectl config use-context kind-aso)")
            return
        from kubernetes import client
        v1 = client.CoreV1Api()
        labelled = [n for n in v1.list_node().items if (n.metadata.labels or {}).get("node-id")]
        rec("k8s", "PASS" if len(labelled) == 9 else "WARN", f"{len(labelled)}/9 worker nodes carry a node-id label")
        pods = v1.list_namespaced_pod(k8s_deployer.DEFAULT_NAMESPACE).items
        ours = [p for p in pods if p.spec.scheduler_name == "sustainability-scheduler"]
        phases = {}
        for p in ours:
            phases[p.status.phase] = phases.get(p.status.phase, 0) + 1
        rec("k8s", "PASS", f"{len(ours)} pods use sustainability-scheduler {phases}")
    except Exception as e:
        rec("k8s", "WARN", f"could not inspect cluster: {e}")


def check_kepler(endpoint="http://localhost:9102/metrics"):
    try:
        import requests
        text = requests.get(endpoint, timeout=3).text
    except Exception:
        rec("kepler", "WARN", f"{endpoint} unreachable. In another terminal run: "
                              "kubectl -n kepler port-forward svc/kepler 9102:28282   (Kepler listens on 28282)")
        return
    fams = sorted(set(re.findall(r"^(kepler_[a-z_]+)", text, flags=re.M)))
    rec("kepler", "PASS" if fams else "FAIL", f"{len(fams)} kepler metric families, e.g. {fams[:4]}")
    cont = [f for f in fams if "container" in f or "pod" in f]
    series = len(re.findall(r'^kepler_(container|pod)_[a-z_]*joules_total\{[^}]*sustainability-sim', text, flags=re.M))
    rec("kepler", "PASS" if series else "WARN",
        f"{series} per-container energy series for namespace sustainability-sim"
        + ("" if series else " -> node-level only. In kepler-manifest.yaml set kube.enabled: true, then "
                             "`kubectl -n kepler rollout restart ds/kepler`"))
    names = [f for f in cont if f.endswith("joules_total")]
    rec("kepler", "PASS" if names else "WARN", f"container energy counters exposed: {names or 'none'}")


def manifest(csv: Path):
    out = ROOT / "results" / "audit"
    out.mkdir(parents=True, exist_ok=True)

    def sh(*a):
        try:
            return subprocess.check_output(a, cwd=ROOT, stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return None
    vers = {}
    for pkg in ("numpy", "pandas", "scikit-learn", "scipy", "pymoo", "stable-baselines3", "kubernetes", "streamlit"):
        try:
            from importlib.metadata import version
            vers[pkg] = version(pkg)
        except Exception:
            vers[pkg] = None
    h = hashlib.sha256(csv.read_bytes()).hexdigest() if csv.exists() else None
    json.dump({"git_commit": sh("git", "rev-parse", "HEAD"), "python": platform.python_version(),
               "packages": vers, "data_sha256": h, "data_file": str(csv.name),
               "results": [dict(area=a, status=s, message=m) for a, s, m in ROWS]},
              open(out / "manifest.json", "w"), indent=2)
    print(f"\nmanifest -> {out / 'manifest.json'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-path", default=str(ROOT / "data" / "borg_traces_data.csv"))
    ap.add_argument("--kepler-endpoint", default="http://localhost:9102/metrics")
    a = ap.parse_args()
    csv = Path(a.csv_path)
    pods = check_data(csv)
    if pods and len(pods) >= 100:
        try:
            check_leakage_and_model(pods)
        except Exception as e:
            rec("model", "FAIL", f"{type(e).__name__}: {e}")
    check_units(); check_carbon(); check_k8s(); check_kepler(a.kepler_endpoint)
    manifest(csv)
    bad = sum(1 for r in ROWS if r[1] == "FAIL")
    print(f"\n{len(ROWS)} checks: {sum(r[1] == 'PASS' for r in ROWS)} pass, {sum(r[1] == 'WARN' for r in ROWS)} warn, {bad} fail")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()