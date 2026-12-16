"""Turns run logs into every table, statistic and figure in the paper.

Usage: python analyze.py <runs_dir> <goiener-2019.npz> <out_dir>
Outputs: tables/*.csv, stats.json, figures/*.pdf|png
"""
import glob, json, math, os, sys
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import energy as E
import flsim as F

OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "verm": "#D55E00", "purple": "#CC79A7",
      "grey": "#6B6B6B", "ink": "#222222", "grid": "#DDDDDD"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": OI["grey"],
                     "axes.linewidth": 0.6, "xtick.color": OI["ink"], "ytick.color": OI["ink"],
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"})

LABEL = {"local": "Local-only (tier width)", "local_full": "Local-only (full width)", "central": "Centralised",
         "fedavg_full": "FedAvg (full model)", "fedavg_small": "FedAvg (Tier-1 model)", "fedavg_excl": "FedAvg (Tier 3 only)",
         "fedprox": "FedProx", "fedavg_q8": "FedAvg + 8-bit", "heterofl": "HeteroFL", "ours": "Proposed",
         "ours_no_q8": "Proposed w/o 8-bit", "ours_no_sel": "Proposed w/o budget sel.", "ours_no_tier": "Proposed w/o tiers"}
FL_METHODS = ["fedavg_full", "fedavg_small", "fedavg_excl", "fedprox", "fedavg_q8", "heterofl", "ours",
              "ours_no_q8", "ours_no_sel", "ours_no_tier"]


def load(runs):
    rows = []
    for p in glob.glob(os.path.join(runs, "*.json")):
        with open(p) as f:
            d = json.load(f)
        rows.append(d)
    return rows


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()), float("nan")
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x)))


def client_energy(pc, method, bits, P, radio_override=None):
    """Device energy (J) per client for one run: FL training + communication + fine-tuning,
    or local training, or raw-data upload for centralised training."""
    tiers = np.array(pc["tier"]); out = np.zeros(len(tiers)); comp = np.zeros(len(tiers)); comm = np.zeros(len(tiers))
    for i, t in enumerate(tiers):
        ef = P["e_flop"][t]
        radio = (radio_override or P["radio_of_tier"])[t]
        if method in ("local", "local_full"):
            comp[i] = pc["samples_processed"][i] * pc["train_flops_per_sample"][i] * ef
        elif method == "central":
            comm[i] = E.radio_energy(8760 * 4, radio, P)          # one year of hourly float32 readings
        else:
            comp[i] = (pc["samples_processed"][i] + pc["ft_samples"][i]) * pc["train_flops_per_sample"][i] * ef
            up, down = E.round_bytes(pc["params"][i], bits)
            comm[i] = pc["rounds_participated"][i] * (E.radio_energy(up, radio, P) + E.radio_energy(down, radio, P))
        out[i] = comp[i] + comm[i]
    return out, comp, comm


def seasonal_naive(npz, user_index):
    d = np.load(npz); X, I = d["X"], d["imputed"]
    maes = []
    for u in user_index:
        x, imp = X[u], I[u]
        errs, w = [], []
        for day in range(F.VAL_END_DAY, 365):
            o = day * 24 - 1
            if o + 24 >= len(x):
                break
            y = x[o + 1:o + 25]; yhat = x[o + 1 - 168:o + 25 - 168]
            errs.append(np.abs(y - yhat)); w.append(1 - imp[o + 1:o + 25])
        errs, w = np.concatenate(errs), np.concatenate(w)
        maes.append((errs * w).sum() / w.sum())
    return np.array(maes)


def savefig(fig, out, name):
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, "figures", f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main(runs, npz, out):
    os.makedirs(os.path.join(out, "tables"), exist_ok=True)
    R = load(runs)
    S = pd.DataFrame([r["summary"] for r in R])
    S.to_csv(os.path.join(out, "tables", "all_runs_summary.csv"), index=False)
    res = {}
    main_runs = [r for r in R if r["summary"]["tag"] == "main"]
    by = {}
    for r in main_runs:
        by.setdefault(r["summary"]["method"], {})[r["summary"]["seed"]] = r
    seeds = sorted(by["local"].keys())
    res["seeds"] = seeds
    users = by["local"][seeds[0]]["per_client"]["user_index"]
    naive = seasonal_naive(npz, users)
    res["seasonal_naive_mae"] = float(naive.mean())

    # ---------------- Table 3: accuracy
    rows = []
    for m in ["local", "local_full", "central"] + FL_METHODS:
        if m not in by:
            continue
        g = [by[m][s]["summary"] for s in seeds if s in by[m]]
        row = {"method": LABEL[m], "key": m, "n_seeds": len(g)}
        for k in ("mae", "rmse", "mae_worst10", "mae_finetuned", "rmse_finetuned", "mae_worst10_finetuned"):
            if k in g[0]:
                mu, ci = ci95([x[k] for x in g]); row[k] = mu; row[k + "_ci"] = ci
        rows.append(row)
    acc = pd.DataFrame(rows)
    acc.to_csv(os.path.join(out, "tables", "table_accuracy.csv"), index=False)

    # ---------------- per-household paired tests (seed-averaged MAE)
    def hh_mae(m, ft):
        key = "ft_test_mae_kwh" if ft else "test_mae_kwh"
        return np.mean([by[m][s]["per_client"][key] for s in seeds], axis=0)
    loc = hh_mae("local", False)
    tests = []
    pairs = [("ours", True, "local", False), ("fedavg_full", True, "local", False), ("heterofl", True, "local", False),
             ("ours", True, "heterofl", True), ("ours", True, "fedavg_full", True), ("ours", False, "heterofl", False),
             ("ours", False, "fedavg_full", False), ("ours", True, "ours_no_q8", True), ("ours", True, "ours_no_sel", True),
             ("ours", True, "ours_no_tier", True)]
    for a, fa, b, fb in pairs:
        xa, xb = hh_mae(a, fa), hh_mae(b, fb)
        w = stats.wilcoxon(xa, xb)
        tests.append({"a": a + ("+FT" if fa else ""), "b": b + ("+FT" if fb else ""), "median_diff_kwh": float(np.median(xa - xb)),
                      "mean_diff_kwh": float(np.mean(xa - xb)), "frac_a_better": float(np.mean(xa < xb)), "p": float(w.pvalue)})
    T = pd.DataFrame(tests)
    order = np.argsort(T.p.values); m_ = len(T); adj = np.empty(m_); run = 0
    for rank, j in enumerate(order):
        run = max(run, min(1.0, (m_ - rank) * T.p.values[j])); adj[j] = run
    T["p_holm"] = adj
    T.to_csv(os.path.join(out, "tables", "table_wilcoxon.csv"), index=False)

    # ---------------- energy per run at nominal parameters
    P = E.NOMINAL
    erows = []
    for m in ["local", "central"] + FL_METHODS:
        for s in seeds:
            r = by[m][s]; pc = r["per_client"]; bits = r["summary"]["uplink_bits"] or 32
            tot, comp, comm = client_energy(pc, m, bits, P)
            tiers = np.array(pc["tier"])
            for t in (1, 2, 3):
                sel = tiers == t
                erows.append({"method": m, "seed": s, "tier": t, "mean_J": tot[sel].mean(), "comp_J": comp[sel].mean(),
                              "comm_J": comm[sel].mean(), "params": int(np.array(pc["params"])[sel][0]) if sel.any() else 0,
                              "rounds": float(np.array(pc["rounds_participated"])[sel].mean())})
    EN = pd.DataFrame(erows)
    ENs = EN.groupby(["method", "tier"]).agg(mean_J=("mean_J", "mean"), comp_J=("comp_J", "mean"), comm_J=("comm_J", "mean"),
                                             params=("params", "first"), rounds=("rounds", "mean")).reset_index()
    ENs.to_csv(os.path.join(out, "tables", "table_energy_nominal.csv"), index=False)

    # ---------------- payback vs local-only, per household, nominal
    def payback(m, P, retrain=1.0):
        kst, dE, dC = [], [], []
        for s in seeds:
            rf, rl = by[m][s], by["local"][s]
            ef, _, _ = client_energy(rf["per_client"], m, rf["summary"]["uplink_bits"], P)
            el, _, _ = client_energy(rl["per_client"], "local", 32, P)
            de = np.array(rl["per_client"]["test_mae_kwh"]) - np.array(rf["per_client"]["ft_test_mae_kwh"])  # kWh per hour
            dc = (ef - el) * retrain / 3.6e6                                                                     # kWh per year
            dE.append(de); dC.append(dc)
        return np.concatenate(dE), np.concatenate(dC)
    pay = {}
    for m in ["ours", "fedavg_full", "heterofl"]:
        de, dc = payback(m, P)
        benefit_per_kappa = de * 24 * 365                                      # kWh/yr per unit kappa
        pos = de > 0
        kstar = np.where(pos & (dc > 0), dc / np.where(benefit_per_kappa == 0, np.nan, benefit_per_kappa), np.nan)
        pay[m] = {"frac_households_improved": float(pos.mean()), "mean_delta_mae_kwh": float(de.mean()),
                  "median_extra_device_kWh_per_year": float(np.median(dc)), "mean_extra_device_kWh_per_year": float(dc.mean()),
                  "frac_fl_cheaper_than_local": float((dc <= 0).mean()),
                  "population_kappa_star": float(dc.sum() / (de.sum() * 24 * 365)) if de.sum() > 0 else None,
                  "median_household_kappa_star": float(np.nanmedian(kstar)) if np.isfinite(kstar).any() else None,
                  "mean_device_J_FL": None}
        pay[m]["_de"], pay[m]["_dc"], pay[m]["_kstar"] = de, dc, kstar
    res["payback_nominal"] = {m: {k: v for k, v in d.items() if not k.startswith("_")} for m, d in pay.items()}

    # ---------------- sensitivity: Latin hypercube over log-uniform ranges
    rng = np.random.default_rng(2027)
    names = list(E.RANGES) + ["retrain_per_year", "tier1_radio_lora"]
    n = 2000
    U = (rng.permutation(n)[:, None] + rng.random((n, len(names)))) / n
    for j in range(len(names)):
        U[:, j] = U[rng.permutation(n), j]
    samples, ks = [], []
    rf0 = {s: by["ours"][s] for s in seeds}; rl0 = {s: by["local"][s] for s in seeds}
    de_all = np.concatenate([np.array(rl0[s]["per_client"]["test_mae_kwh"]) - np.array(rf0[s]["per_client"]["ft_test_mae_kwh"]) for s in seeds])
    for row in U:
        v = {}
        for j, k in enumerate(names):
            if k in E.RANGES:
                lo, hi = E.RANGES[k]
                v[k] = row[j] * hi if lo == 0 else math.exp(math.log(lo) + row[j] * (math.log(hi) - math.log(lo)))
        v["retrain_per_year"] = 1 + int(row[names.index("retrain_per_year")] * 12)   # 1..12 campaigns per year
        v["tier1_radio_lora"] = float(row[names.index("tier1_radio_lora")] > 0.5)
        Pm = dict(E.NOMINAL); Pm["e_flop"] = {1: v["e_flop_1"], 2: v["e_flop_2"], 3: v["e_flop_3"]}
        Pm["nbiot_J_per_msg"], Pm["wifi_J_per_kB"], Pm["wifi_J_fixed"] = v["nbiot_J_per_msg"], v["wifi_J_per_kB"], v["wifi_J_fixed"]
        radios = {1: "lora" if v["tier1_radio_lora"] else "nbiot", 2: "wifi", 3: "wifi"}
        dc = []
        for s in seeds:
            ef, _, _ = client_energy(rf0[s]["per_client"], "ours", 8, Pm, radios)
            el, _, _ = client_energy(rl0[s]["per_client"], "local", 32, Pm, radios)
            dc.append((ef - el) * v["retrain_per_year"] / 3.6e6)
        dc = np.concatenate(dc)
        ks.append(dc.sum() / (de_all.sum() * 24 * 365) if de_all.sum() > 0 else np.nan)
        samples.append(v)
    SV = pd.DataFrame(samples); SV["kappa_star"] = ks
    SV.to_csv(os.path.join(out, "tables", "sensitivity_samples.csv"), index=False)
    rho = {k: float(stats.spearmanr(SV[k], SV["kappa_star"]).correlation) for k in names}
    res["sensitivity"] = {"n_samples": n, "spearman_vs_population_kappa_star": rho,
                          "kappa_star_quantiles": {q: float(np.nanquantile(SV.kappa_star, q)) for q in (0.0, 0.05, 0.5, 0.95, 1.0)},
                          "frac_kappa_star_le_0": float(np.mean(SV.kappa_star <= 0))}

    # ---------------- LoRaWAN feasibility (analytical)
    lrows = []
    for t, w in F.WIDTH.items():
        h = F.hidden_for(w); p = F.n_params(h)
        for bits in (8, 32):
            hours, frames = E.lora_upload_hours(p * bits / 8)
            lrows.append({"tier_width": t, "hidden": h, "params": p, "bits": bits, "bytes": p * bits / 8, "frames_DR5": frames,
                          "hours_per_upload_1pct_duty": hours, "J_per_upload": frames * E.LORA_J_PER_FRAME})
    pd.DataFrame(lrows).to_csv(os.path.join(out, "tables", "table_lorawan.csv"), index=False)
    res["central_raw_upload_bytes_per_year"] = 8760 * 4

    # ---------------- scale and dropout
    sc = S[S.tag == "scale"].copy()
    m500 = S[(S.tag == "main") & S.method.isin(["fedavg_full", "ours", "local"]) & (S.seed <= 2)]
    sc = pd.concat([sc, m500])
    scale = sc.groupby(["method", "n_clients"]).agg(mae=("mae", "mean"), mae_ft=("mae_finetuned", "mean"), n=("seed", "count")).reset_index()
    scale.to_csv(os.path.join(out, "tables", "table_scale.csv"), index=False)
    # relative improvement over local-only on the same households and seed (samples differ across N)
    piv = sc.pivot_table(index=["n_clients", "seed"], columns="method", values=["mae", "mae_finetuned"])
    rel = []
    for m in ("fedavg_full", "ours"):
        for (n_, s_), row in piv.iterrows():
            if pd.notna(row.get(("mae_finetuned", m))) and pd.notna(row.get(("mae", "local"))):
                rel.append({"method": m, "n_clients": n_, "seed": s_, "rel": 100 * (row[("mae", "local")] - row[("mae_finetuned", m)]) / row[("mae", "local")]})
    rel = pd.DataFrame(rel)
    scale_rel = rel.groupby(["method", "n_clients"]).rel.agg(lambda x: ci95(x)[0]).rename("rel_mean").to_frame()
    scale_rel["rel_ci"] = rel.groupby(["method", "n_clients"]).rel.agg(lambda x: ci95(x)[1])
    scale_rel["n_seeds"] = rel.groupby(["method", "n_clients"]).rel.count()
    scale_rel = scale_rel.reset_index()
    scale_rel.to_csv(os.path.join(out, "tables", "table_scale_relative.csv"), index=False)
    dr = S[(S.tag == "dropout")]
    d0 = S[(S.tag == "main") & S.method.isin(["fedavg_full", "ours"])]
    dr = pd.concat([dr, d0])
    drop = dr.groupby(["method", "unavail"]).agg(mae=("mae", "mean"), mae_ft=("mae_finetuned", "mean"), n=("seed", "count")).reset_index()
    drop.to_csv(os.path.join(out, "tables", "table_dropout.csv"), index=False)

    with open(os.path.join(out, "stats.json"), "w") as f:
        json.dump(res, f, indent=2)

    # =============================== figures
    # Fig 2: accuracy (dot + 95% CI), global vs fine-tuned
    A = acc.set_index("key")
    order = [m for m in ["central", "local_full", "local"] + FL_METHODS if m in A.index]
    fig, ax = plt.subplots(figsize=(6.3, 3.6))
    y = np.arange(len(order))[::-1]
    for yi, m in zip(y, order):
        ax.errorbar(A.loc[m, "mae"], yi + 0.15, xerr=A.loc[m, "mae_ci"], fmt="o", ms=4, color=OI["blue"], lw=1, capsize=0)
        if not pd.isna(A.loc[m].get("mae_finetuned", np.nan)):
            ax.errorbar(A.loc[m, "mae_finetuned"], yi - 0.15, xerr=A.loc[m, "mae_finetuned_ci"], fmt="s", ms=4,
                        color=OI["verm"], lw=1, capsize=0)
    ax.axvline(A.loc["local", "mae"], color=OI["grey"], lw=0.6, ls="--")
    ax.axvline(naive.mean(), color=OI["grey"], lw=0.6, ls=":")
    ax.set_ylim(y.min() - 0.6, y.max() + 0.9)
    ax.text(naive.mean() - 0.0002, y.max() + 0.55, "seasonal naive", fontsize=6.5, color=OI["ink"], ha="right", va="center")
    ax.text(A.loc["local", "mae"] + 0.0002, y.max() + 0.55, "local-only", fontsize=6.5, color=OI["ink"], ha="left", va="center")
    ax.set_yticks(y); ax.set_yticklabels([LABEL[m] for m in order])
    ax.set_xlabel("Test MAE (kWh per hour), mean over households; bars: 95% CI over seeds")
    ax.grid(axis="x", color=OI["grid"], lw=0.5)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", color=OI["blue"], ls="", label="Global model"),
                       Line2D([], [], marker="s", color=OI["verm"], ls="", label="After local fine-tuning")],
              loc="lower center", frameon=False, bbox_to_anchor=(0.5, 1.0), ncol=2)
    savefig(fig, out, "fig2_accuracy")

    # Fig 3: energy per device (log scale), stacked compute/communication per tier for selected methods
    sel = ["local", "fedavg_full", "fedavg_q8", "heterofl", "ours"]
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.4), sharey=True)
    for k, t in enumerate((1, 2, 3)):
        ax = axs[k]; d = ENs[(ENs.tier == t)].set_index("method")
        xs = np.arange(len(sel))
        ax.bar(xs, d.loc[sel, "comp_J"], width=0.6, color=OI["blue"], label="Computation", edgecolor="white", lw=0.8)
        ax.bar(xs, d.loc[sel, "comm_J"], bottom=d.loc[sel, "comp_J"], width=0.6, color=OI["orange"], label="Communication",
               edgecolor="white", lw=0.8)
        ax.set_xticks(xs); ax.set_xticklabels(["Local-only", "FedAvg", "FedAvg 8-bit", "HeteroFL", "Proposed"], rotation=35, ha="right", fontsize=6.5)
        ax.set_title(f"Tier {t} ({ {1:'NB-IoT',2:'Wi-Fi',3:'Wi-Fi'}[t] })")
        ax.grid(axis="y", color=OI["grid"], lw=0.5)
    axs[0].set_ylabel("Device energy per campaign (J)")
    axs[1].legend(frameon=False, loc="upper right")
    savefig(fig, out, "fig3_energy")

    # Fig 4: payback - per-household accuracy gain and extra device energy
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.5))
    for m, c in (("ours", OI["verm"]), ("fedavg_full", OI["blue"])):
        de = np.sort(pay[m]["_de"]); axs[0].plot(de, np.linspace(0, 1, len(de)), color=c, lw=1.4, label=LABEL[m] + " + FT")
        dc = np.sort(pay[m]["_dc"] * 1000); axs[1].plot(dc, np.linspace(0, 1, len(dc)), color=c, lw=1.4, label=LABEL[m] + " + FT")
    allde = np.concatenate([pay[m]["_de"] for m in ("ours", "fedavg_full")])
    axs[0].set_xlim(np.quantile(allde, 0.01), np.quantile(allde, 0.99))
    axs[0].axvline(0, color=OI["grey"], lw=0.6); axs[1].axvline(0, color=OI["grey"], lw=0.6)
    axs[0].set_xlabel("MAE reduction vs local-only (kWh per hour)\n(1st to 99th percentile shown)"); axs[0].set_ylabel("Cumulative share of households")
    axs[1].set_xlabel("Extra device energy vs local-only (Wh per year)")
    for ax in axs: ax.grid(color=OI["grid"], lw=0.5)
    axs[0].legend(frameon=False, loc="lower right")
    savefig(fig, out, "fig4_payback")

    # Fig 5: sensitivity - Spearman correlations
    rr = pd.Series(rho).sort_values()
    nice = {"e_flop_1": "Tier-1 energy/FLOP", "e_flop_2": "Tier-2 energy/FLOP", "e_flop_3": "Tier-3 energy/FLOP",
            "nbiot_J_per_msg": "NB-IoT energy/message", "wifi_J_per_kB": "Wi-Fi energy/kB", "wifi_J_fixed": "Wi-Fi fixed energy",
            "retrain_per_year": "Campaigns per year", "tier1_radio_lora": "Tier-1 radio = LoRaWAN"}
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.5), gridspec_kw={"width_ratios": [1.1, 1]})
    axs[0].barh(range(len(rr)), rr.values, color=OI["blue"], height=0.6)
    axs[0].set_yticks(range(len(rr))); axs[0].set_yticklabels([nice[k] for k in rr.index])
    axs[0].axvline(0, color=OI["grey"], lw=0.6); axs[0].set_xlabel("Spearman correlation with break-even $\\kappa^*$")
    axs[0].grid(axis="x", color=OI["grid"], lw=0.5)
    kk = np.sort(SV.kappa_star.values)
    pos = kk[kk > 0]
    axs[1].plot(np.sort(np.abs(kk)) if (kk <= 0).all() else pos, np.linspace(0, 1, len(pos) if (kk > 0).any() else len(kk)), color=OI["verm"], lw=1.4)
    axs[1].set_xscale("log"); axs[1].set_xlabel("Population break-even $\\kappa^*$ (log scale)")
    axs[1].set_ylabel("Cumulative share of samples"); axs[1].grid(color=OI["grid"], lw=0.5)
    savefig(fig, out, "fig5_sensitivity")

    # Fig 6: scale (relative to local-only on the same household sample) and dropout
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.4))
    for m, c, mk in (("fedavg_full", OI["blue"], "o"), ("ours", OI["verm"], "s")):
        d = scale_rel[scale_rel.method == m].sort_values("n_clients")
        axs[0].errorbar(d.n_clients, d.rel_mean, yerr=d.rel_ci, marker=mk, color=c, lw=1.4, ms=4, capsize=0, label=LABEL[m] + " + FT")
        d2 = drop[drop.method == m].sort_values("unavail")
        axs[1].plot(d2.unavail * 100, d2.mae_ft, marker=mk, color=c, lw=1.4, ms=4, label=LABEL[m] + " + FT")
        axs[1].plot(d2.unavail * 100, d2.mae, marker=mk, color=c, lw=1.0, ms=3, ls="--", mfc="white", label=LABEL[m] + " (global)")
    axs[0].axhline(0, color=OI["grey"], lw=0.6)
    axs[0].set_xscale("log"); axs[0].set_xlabel("Number of clients"); axs[0].set_ylabel("MAE reduction vs local-only (%)")
    axs[1].set_xlabel("Selected clients unavailable per round (%)"); axs[1].set_ylabel("Test MAE (kWh per hour)")
    for ax in axs: ax.grid(color=OI["grid"], lw=0.5)
    axs[0].legend(frameon=False, fontsize=6, loc="lower left")
    axs[1].legend(frameon=False, fontsize=6, loc="center left", bbox_to_anchor=(0.02, 0.42))
    savefig(fig, out, "fig6_scale_dropout")
    print(json.dumps({k: v for k, v in res.items()}, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main(*sys.argv[1:4])
