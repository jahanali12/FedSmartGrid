"""Build the GoiEner household sample used in the paper.

Inputs (from https://doi.org/10.5281/zenodo.7362094, v1): metadata.csv, imp-pre.tzst
Output: goiener-2019.npz with
  X       float32 [n_households, 8760]  hourly kWh, 2019-01-01 01:00 .. 2020-01-01 00:00
  imputed uint8   [n_households, 8760]  1 where the dataset flags the value as imputed
  users   str     [n_households]        anonymised user ids
Selection rules (all documented in the manuscript):
  * CNAE code 9820 (activities of households for own use), i.e. residential supply points
  * contracted tariff starting with "2.0" (low-voltage domestic tariffs)
  * no self-consumption type recorded (no on-site generation)
  * series in imp-pre covering the whole of 2019 (8760 hourly values)
  * at most MAX_IMPUTED_FRAC of 2019 values imputed
Usage: python prepare-goiener.py <data_dir> <out_npz>
"""
import sys, io, tarfile
import numpy as np, pandas as pd, zstandard

MAX_IMPUTED_FRAC = 0.05
START, END = pd.Timestamp("2019-01-01 01:00:00"), pd.Timestamp("2020-01-01 00:00:00")
HOURS = 8760

def main(data_dir, out):
    m = pd.read_csv(f"{data_dir}/metadata.csv", parse_dates=["start_date", "end_date"])
    sel = m[(m.cnae == 9820) & m.contracted_tariff.astype(str).str.startswith("2.0")
            & m.self_consumption_type.isna()]
    eligible = set(sel.user)
    stats = {"metadata_rows": len(m), "residential_filter": len(sel)}
    X, F, U = [], [], []
    n_seen = n_short = n_imp = 0
    with open(f"{data_dir}/imp-pre.tzst", "rb") as fh:
        tar = tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(fh), mode="r|")
        for mem in tar:
            if not mem.isfile():
                continue
            uid = mem.name.rsplit("/", 1)[-1][:-4]
            if uid not in eligible:
                continue
            n_seen += 1
            df = pd.read_csv(io.BytesIO(tar.extractfile(mem).read()), parse_dates=["timestamp"])
            df = df[(df.timestamp >= START) & (df.timestamp <= END)].drop_duplicates("timestamp")
            if len(df) != HOURS:
                n_short += 1
                continue
            if df.imputed.mean() > MAX_IMPUTED_FRAC:
                n_imp += 1
                continue
            df = df.sort_values("timestamp")
            X.append(df.kWh.to_numpy(np.float32)); F.append(df.imputed.to_numpy(np.uint8)); U.append(uid)
    stats.update(in_imp_pre=n_seen, dropped_incomplete_2019=n_short, dropped_imputed=n_imp, kept=len(U))
    np.savez_compressed(out, X=np.stack(X), imputed=np.stack(F), users=np.array(U))
    print(stats)
    pd.Series(stats).to_csv(out.replace(".npz", "-selection.csv"))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
