"""Matplotlib figures for the report, generated from results/benchmark/*.csv."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ASO_MAIN = "ASO (proposed)"
ABL = ["ASO (proposed)", "- no migration-cost model", "- no SLA gate", "- no uncertainty (point estimate)",
       "- no temporal shifting", "- no spatial migration", "- no load awareness", "ASO, report gate (SLA<=0.80)"]
BASE = ["Random", "K8s default (least-loaded)", "Fastest node", "Greedy lowest-CI", "CI-gap threshold (100)",
        "Carbon-aware + load filter", "Spatio-temporal greedy (no overhead/risk model)", "ASO (proposed)"]
SWEEP = ["ASO SLA limit 0.02", "ASO SLA limit 0.05", "ASO (proposed)", "ASO SLA limit 0.20", "ASO SLA limit 0.30",
         "ASO SLA limit 0.50", "ASO, report gate (SLA<=0.80)"]


def _scen(s):
    return f"x{s.scale:g}\n{s.slack}"


def make_all_plots(out: Path):
    """One set of figures per migration mode (suffix _live / _new)."""
    out = Path(out)
    pdir = out / "plots"
    pdir.mkdir(exist_ok=True)
    s_all = pd.read_csv(out / "summary.csv")
    runs_all = pd.read_csv(out / "benchmark_runs.csv")
    for mode in s_all["mode"].unique():
        _plots_for_mode(s_all[s_all["mode"] == mode].copy(), runs_all[runs_all["mode"] == mode], pdir, mode)


def _plots_for_mode(s, runs, pdir, sfx):
    s["scen"] = s.apply(_scen, axis=1)
    scens = list(dict.fromkeys(s.scen))

    # 1. carbon saving per policy, per scenario (with 95% CI)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    w = 0.8 / len(BASE)
    for i, p in enumerate(BASE):
        d = s[s.policy == p].set_index("scen").reindex(scens)
        y = d.carbon_saving_pct.values
        ax.bar(np.arange(len(scens)) + i * w, y, w, label=p.replace(" (no overhead/risk model)", "*"),
               yerr=[y - d.ci_lo.values, d.ci_hi.values - y], capsize=2)
    ax.axhline(0, color="k", lw=.8)
    ax.set_xticks(np.arange(len(scens)) + 0.4 - w / 2); ax.set_xticklabels(scens)
    ax.set_ylabel("Carbon saving vs Stay (%)"); ax.legend(fontsize=7, ncol=2)
    ax.set_title("Net carbon saving (execution + migration), bootstrap 95% CI\n(x = job-duration scale; tight/mixed = deadline slack)")
    fig.tight_layout(); fig.savefig(pdir / f"policy_carbon_saving_{sfx}.png", dpi=160); plt.close(fig)

    # 2. Pareto: carbon saving vs extra SLA violations (pooled over scenarios)
    fig, ax = plt.subplots(figsize=(7, 5))
    pool = s[s.scale > 1].groupby("policy")[["carbon_saving_pct", "extra_sla_violation_pct"]].mean()
    pool = pool[pool.index.isin(BASE + ABL)]
    for p, r in pool.iterrows():
        ax.scatter(r.extra_sla_violation_pct, r.carbon_saving_pct, s=80 if p == ASO_MAIN else 40,
                   marker="*" if p == ASO_MAIN else "o", zorder=3)
        ax.annotate(p[:28], (r.extra_sla_violation_pct, r.carbon_saving_pct), fontsize=6, xytext=(3, 3),
                    textcoords="offset points")
    ax.set_xlabel("Extra SLA violations vs Stay (percentage points)"); ax.set_ylabel("Carbon saving vs Stay (%)")
    ax.set_title("Carbon / SLA trade-off, job scales > 1 (top-left is best)"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(pdir / f"pareto_carbon_vs_sla_{sfx}.png", dpi=160); plt.close(fig)

    # 3. Ablation
    fig, ax = plt.subplots(figsize=(9, 4.5))
    a = s[s.policy.isin(ABL)].groupby("policy")[["carbon_saving_pct", "extra_sla_violation_pct"]].mean().reindex(ABL)
    x = np.arange(len(a))
    ax.bar(x - .2, a.carbon_saving_pct, .4, label="Carbon saving (%)")
    ax.bar(x + .2, a.extra_sla_violation_pct, .4, label="Extra SLA violations (pp)", color="tab:red")
    ax.set_xticks(x); ax.set_xticklabels([n.replace("- ", "-\n") for n in a.index], fontsize=6.5)
    ax.axhline(0, color="k", lw=.8); ax.legend(); ax.set_title("Ablation: contribution of each component (mean over scenarios)")
    fig.tight_layout(); fig.savefig(pdir / f"ablation_{sfx}.png", dpi=160); plt.close(fig)

    # 4. Saving by arrival hour for ASO at the largest scale
    big = runs[runs.scale == runs.scale.max()]
    st = big[big.policy == "Stay (no orchestration)"].set_index(["slack", "mode", "seed", "pod_id"])
    aso = big[big.policy == ASO_MAIN].set_index(["slack", "mode", "seed", "pod_id"]).loc[st.index]
    h = pd.DataFrame({"hour": (st.hour // 2 * 2).values, "stay": st.carbon_g.values, "aso": aso.carbon_g.values})
    h = h.groupby("hour").sum()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(h.index, 100 * (1 - h.aso / h.stay), width=1.6)
    ax.set_xlabel("Job arrival hour"); ax.set_ylabel("ASO saving vs Stay (%)")
    ax.set_title(f"Time-of-day effect (duration scale x{runs.scale.max():g})"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(pdir / f"saving_by_hour_{sfx}.png", dpi=160); plt.close(fig)

    # 5. SLA-limit sweep: the carbon / SLA frontier (report it, do not just pick the best-looking threshold)
    sw = s[s.scale > 1].groupby("policy")[["carbon_saving_pct", "extra_sla_violation_pct"]].mean().reindex(SWEEP).dropna()
    if len(sw):
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        ax.plot(sw.extra_sla_violation_pct, sw.carbon_saving_pct, "-o")
        for name, r in sw.iterrows():
            ax.annotate(name.replace("ASO SLA limit ", "limit ").replace("ASO, report gate (SLA<=0.80)", "0.80 (report)"),
                        (r.extra_sla_violation_pct, r.carbon_saving_pct), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("Extra SLA violations vs Stay (pp)"); ax.set_ylabel("Carbon saving (%)")
        ax.set_title("ASO: SLA-risk limit sweep"); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(pdir / f"sla_sweep_{sfx}.png", dpi=160); plt.close(fig)

    # 6. Reliability of the planner's SLA-risk estimate
    cal_f = Path(pdir).parent / "risk_calibration.csv"
    if cal_f.exists():
        cal = pd.read_csv(cal_f)
        if len(cal):
            fig, ax = plt.subplots(figsize=(5, 4.5))
            ax.plot([0, 0.3], [0, 0.3], "k--", lw=.8, label="perfect")
            ax.scatter(cal.predicted_risk, cal.observed_violation_rate, s=20 + cal.n)
            ax.set_xlabel("Predicted SLA risk"); ax.set_ylabel("Observed violation rate")
            ax.set_title("Risk calibration of ASO decisions"); ax.legend(); ax.grid(alpha=.3)
            fig.tight_layout(); fig.savefig(pdir / "risk_calibration.png", dpi=160); plt.close(fig)