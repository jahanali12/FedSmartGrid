"""Writes the LaTeX table rows used in the manuscript from analyze.py outputs.
Usage: python make-tables.py <analysis_dir>"""
import sys, os, json
import pandas as pd

d = sys.argv[1]; T = os.path.join(d, "tables")
acc = pd.read_csv(os.path.join(T, "table_accuracy.csv")).set_index("key")
LAB = {"local": "Local-only (tier width)", "local_full": "Local-only (full width)", "central": "Centralised (reference)",
       "fedavg_full": "FedAvg (full model)", "fedavg_small": "FedAvg (Tier-1 model)", "fedavg_excl": "FedAvg (Tier 3 only)",
       "fedprox": "FedProx", "fedavg_q8": "FedAvg + 8-bit", "heterofl": "HeteroFL", "ours": "Proposed",
       "ours_no_q8": "\\quad w/o 8-bit", "ours_no_sel": "\\quad w/o budgeted selection", "ours_no_tier": "\\quad w/o tiers"}
f = lambda m, k: f"{acc.loc[m, k]:.4f} $\\pm$ {acc.loc[m, k + '_ci']:.4f}" if k in acc.columns and pd.notna(acc.loc[m, k]) else "--"
rows = []
for m in LAB:
    if m in ("local", "local_full", "central"):
        rows.append(f"{LAB[m]} & {f(m,'mae')} & -- & {f(m,'rmse')} & {f(m,'mae_worst10')}\\\\")
    else:
        rows.append(f"{LAB[m]} & {f(m,'mae')} & {f(m,'mae_finetuned')} & {f(m,'rmse_finetuned')} & {f(m,'mae_worst10_finetuned')}\\\\")
open(os.path.join(T, "rows_accuracy.tex"), "w").write("\n".join(rows))

w = pd.read_csv(os.path.join(T, "table_wilcoxon.csv"))
def nm(x):
    base = x.replace("+FT", "")
    lab = LAB[base].replace("\\quad ", "Proposed ")
    if base in ("local", "local_full", "central"):
        return lab
    return lab + (" + FT" if x.endswith("+FT") else " (global)")
def pfmt(p):
    return "$<10^{-10}$" if p < 1e-10 else (f"{p:.1e}".replace("e-0", "e-").replace("e-", "$\\times10^{-") + "}$" if p < 0.001 else f"{p:.3f}")
rows = [f"{nm(r.a)} & {nm(r.b)} & {r.median_diff_kwh:+.4f} & {100*r.frac_a_better:.1f}\\% & {pfmt(r.p_holm)}\\\\" for r in w.itertuples()]
open(os.path.join(T, "rows_wilcoxon.tex"), "w").write("\n".join(rows))

e = pd.read_csv(os.path.join(T, "table_energy_nominal.csv"))
rows = []
for m in ["local", "central", "fedavg_full", "fedavg_q8", "fedavg_small", "fedavg_excl", "fedprox", "heterofl", "ours", "ours_no_q8", "ours_no_sel", "ours_no_tier"]:
    cells = []
    for t in (1, 2, 3):
        r = e[(e.method == m) & (e.tier == t)].iloc[0]
        cells += [f"{r.mean_J:.0f}" if r.mean_J >= 10 else f"{r.mean_J:.1f}", "--" if m in ("local", "central") else f"{r.rounds:.1f}"]
    rows.append(f"{LAB[m]} & " + " & ".join(cells) + "\\\\")
open(os.path.join(T, "rows_energy.tex"), "w").write("\n".join(rows))

l = pd.read_csv(os.path.join(T, "table_lorawan.csv"))
rows = [f"{r.hidden} & {r.params} & {r.bits} & {r.frames_DR5} & {r.hours_per_upload_1pct_duty:.2f} & {r.J_per_upload:.1f}\\\\" for r in l.itertuples()]
open(os.path.join(T, "rows_lorawan.tex"), "w").write("\n".join(rows))
print("ok")
