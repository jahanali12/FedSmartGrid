"""Writes the scale-study paragraph from table_scale_relative.csv. Usage: python scale-text.py <analysis_dir>"""
import sys, os, pandas as pd
d = pd.read_csv(os.path.join(sys.argv[1], "tables", "table_scale_relative.csv"))
o = d[d.method == "ours"].sort_values("n_clients").set_index("n_clients")
f = d[d.method == "fedavg_full"].sort_values("n_clients").set_index("n_clients")
p = lambda t, n: f"{t.loc[n, 'rel_mean']:.1f}\\% $\\pm$ {t.loc[n, 'rel_ci']:.1f}"
txt = (f"Because each population size draws a different household sample, absolute errors are not comparable across sizes; "
       f"Figure~\\ref{{fig:scale}} (left) therefore shows the MAE reduction of fine-tuned FL relative to local-only training on the same households "
       f"(three seeds per point). For full-model FedAvg the reduction grew from {p(f,100)} at 100 clients to {p(f,1000)} at 1000 clients "
       f"and was {p(f,2000)} at 2000 clients. For the proposed framework it stayed between {o.rel_mean.min():.1f}\\% and {o.rel_mean.max():.1f}\\% "
       f"across all sizes, with overlapping confidence intervals. A plausible reason, which we did not test, is that the energy budget limits how often "
       f"each client contributes, so that a larger population adds less information per client to the global model.")
open(os.path.join(sys.argv[1], "tables", "scale_text.tex"), "w").write(txt); print(txt)
