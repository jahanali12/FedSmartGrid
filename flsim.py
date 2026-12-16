"""Resource-aware federated learning simulation for household load forecasting.

Single-file implementation used for every result in the paper. Training is simulated
sequentially in one process (no Flower); device energy is NOT simulated here, only the
quantities it depends on (operation counts and bytes per client per round) are logged.
energy.py turns those logs into joules.

Usage:
  python flsim.py --data goiener-2019.npz --method ours --n_clients 500 --seed 0 --out results/
"""
import argparse, json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)

L_IN, H_OUT = 168, 24                  # look-back hours, horizon hours
N_IN = L_IN + 7                        # lags + one-hot day of week
HIDDEN = 64                            # full-width hidden size (Tier 3)
WIDTH = {1: 0.25, 2: 0.5, 3: 1.0}      # HeteroFL width fraction per tier
TIER_MIX = (0.5, 0.3, 0.2)             # default share of Tier 1/2/3 devices
TRAIN_END_DAY, VAL_END_DAY = 243, 273  # 2019: Jan-Aug train, Sep val, Oct-Dec test


# ----------------------------------------------------------------------------- data
def make_client_data(x, imp):
    """x: [8760] hourly kWh for 2019 (index 0 = 01:00 on 1 Jan). Forecast origin: midnight before each
    target day. Inputs: previous 168 standardised hourly values + one-hot day of week of the target day.
    Targets: the 24 hourly values of the target day (standardised). Imputed targets are masked out of
    evaluation. Scaling uses training-period statistics only."""
    tr_hours = TRAIN_END_DAY * 24
    mu, sd = float(x[:tr_hours].mean()), float(x[:tr_hours].std() + 1e-6)
    z = ((x - mu) / sd).astype(np.float32)
    out = {"mu": mu, "sd": sd}
    for split, d0, d1 in (("train", 7, TRAIN_END_DAY), ("val", TRAIN_END_DAY, VAL_END_DAY),
                          ("test", VAL_END_DAY, 365)):
        X, Y, M = [], [], []
        for day in range(d0, d1):
            o = day * 24 - 1                     # index of 00:00 at the start of target day
            if o + H_OUT >= len(x):
                break
            dow = np.zeros(7, np.float32); dow[(1 + day) % 7] = 1.0   # 1 Jan 2019 = Tuesday (Mon=0)
            X.append(np.concatenate([z[o - L_IN + 1:o + 1], dow])); Y.append(z[o + 1:o + 1 + H_OUT])
            M.append(1 - imp[o + 1:o + 1 + H_OUT])
        out[split] = (torch.tensor(np.array(X)), torch.tensor(np.array(Y)),
                      torch.tensor(np.array(M), dtype=torch.float32))
    return out


# ---------------------------------------------------------------------------- model
class MLPForecaster(nn.Module):
    """Two-hidden-layer MLP; small enough for microcontroller-class training at reduced width."""
    def __init__(self, hidden):
        super().__init__()
        self.fc1 = nn.Linear(N_IN, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, H_OUT)

    def forward(self, x):
        return self.out(torch.relu(self.fc2(torch.relu(self.fc1(x)))))


GRUForecaster = MLPForecaster   # name kept for call sites


def hidden_for(width):
    return max(1, int(round(HIDDEN * width)))


def n_params(h):
    return N_IN * h + h + h * h + h + h * H_OUT + H_OUT


def train_flops_per_sample(h):
    """Forward MACs (one per weight) x 2 FLOP/MAC x 3 (backward ~= 2 x forward)."""
    return 6 * (N_IN * h + h * h + h * H_OUT)


def _sub_index(k, h):
    if k == "fc1.weight": return (slice(0, h), slice(None))
    if k in ("fc1.bias", "fc2.bias"): return (slice(0, h),)
    if k == "fc2.weight": return (slice(0, h), slice(0, h))
    if k == "out.weight": return (slice(None), slice(0, h))
    if k == "out.bias": return (slice(None),)
    raise KeyError(k)


def slice_state(global_sd, h):
    return {k: v[_sub_index(k, h)].clone() for k, v in global_sd.items()}


def embed(sub_sd, h, like):
    out, mask = {}, {}
    for k, v in like.items():
        o = torch.zeros_like(v); m = torch.zeros_like(v)
        o[_sub_index(k, h)] = sub_sd[k]; m[_sub_index(k, h)] = 1
        out[k], mask[k] = o, m
    return out, mask


# --------------------------------------------------------------------- quantisation
def quantize_dequantize(t, bits, gen):
    """Unbiased stochastic uniform quantisation (per tensor min/max), as in FedPAQ-style schemes."""
    if bits >= 32:
        return t
    lo, hi = t.min(), t.max()
    if float(hi - lo) == 0.0:
        return t
    levels = 2 ** bits - 1
    s = (t - lo) / (hi - lo) * levels
    fl = torch.floor(s)
    q = fl + (torch.rand(s.shape, generator=gen) < (s - fl)).float()
    return q / levels * (hi - lo) + lo


# ------------------------------------------------------------------------- training
def local_train(model, data, epochs, lr, batch, gen, prox_mu=0.0, ref=None):
    X, Y, M = data
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(X)
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            loss = ((model(X[idx]) - Y[idx]) ** 2).mean()
            if prox_mu > 0:
                loss = loss + prox_mu / 2 * sum(((p - r) ** 2).sum() for p, r in zip(model.parameters(), ref))
            opt.zero_grad(); loss.backward(); opt.step()
    return n * epochs


@torch.no_grad()
def evaluate(model, data, mu, sd):
    X, Y, M = data
    P = model(X)
    err = (P - Y) * sd                       # kWh
    w = M
    mae = float((err.abs() * w).sum() / w.sum())
    rmse = float(math.sqrt(((err ** 2) * w).sum() / w.sum()))
    mse_z = float((((P - Y) ** 2) * w).sum() / w.sum())
    return mae, rmse, mse_z


# ------------------------------------------------------------------------- methods
METHODS = {
    # name: (width rule, uplink bits, selection, prox_mu, participation rule)
    "fedavg_full":   dict(width="full", bits=32, select="uniform"),
    "fedavg_small":  dict(width="tier1", bits=32, select="uniform"),
    "fedavg_excl":   dict(width="full", bits=32, select="uniform", only_tier3=True),
    "fedprox":       dict(width="full", bits=32, select="uniform", prox_mu=0.01),
    "fedavg_q8":     dict(width="full", bits=8, select="uniform"),
    "heterofl":      dict(width="tier", bits=32, select="uniform"),
    "ours":          dict(width="tier", bits=8, select="budget"),
    "ours_no_q8":    dict(width="tier", bits=32, select="budget"),
    "ours_no_sel":   dict(width="tier", bits=8, select="uniform"),
    "ours_no_tier":  dict(width="tier1", bits=8, select="budget"),
}


def client_width(rule, tier):
    return {"full": 1.0, "tier1": WIDTH[1], "tier": WIDTH[tier]}[rule]


def run_fl(clients, tiers, method, rounds, frac, epochs, lr, batch, seed, unavail=0.0, budget_rounds=None):
    cfg = METHODS[method]
    g = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    gmodel = GRUForecaster(HIDDEN)
    gsd = {k: v.clone() for k, v in gmodel.state_dict().items()}
    N = len(clients)
    eligible = np.array([(not cfg.get("only_tier3")) or tiers[i] == 3 for i in range(N)])
    widths = np.array([client_width(cfg["width"], tiers[i]) for i in range(N)])
    hid = np.array([hidden_for(w) for w in widths])
    K = max(1, int(round(frac * N)))
    # Energy-budgeted selection: every device has the same absolute energy budget for the training
    # campaign (budget_rounds x the median nominal per-round cost). The server excludes clients whose
    # remaining budget cannot cover one more round and samples the rest in proportion to remaining budget.
    from energy import NOMINAL, round_energy
    cost = np.array([round_energy(train_flops_per_sample(hid[i]) * len(clients[i]["train"][0]) * epochs,
                                  n_params(hid[i]), cfg["bits"], tiers[i], NOMINAL) for i in range(N)])
    budget = np.full(N, budget_rounds * np.median(cost)) if cfg["select"] == "budget" else None
    log = {"participation": np.zeros(N, int), "samples": np.zeros(N, int), "history": []}
    for r in range(rounds):
        cand = np.where(eligible)[0]
        if budget is not None:
            cand = cand[cost[cand] <= budget[cand]]
            if len(cand) == 0:
                log["history"].append({"round": r, "selected": 0}); continue
            p = budget[cand] / budget[cand].sum()
            sel = rng.choice(cand, size=min(K, len(cand)), replace=False, p=p)
        else:
            sel = rng.choice(cand, size=min(K, len(cand)), replace=False)
        if unavail > 0:
            sel = sel[rng.random(len(sel)) >= unavail]
        acc = {k: torch.zeros_like(v) for k, v in gsd.items()}
        cnt = {k: torch.zeros_like(v) for k, v in gsd.items()}
        for i in sel:
            h = int(hid[i])
            m = GRUForecaster(h)
            sub = slice_state(gsd, h) if h < HIDDEN else {k: v.clone() for k, v in gsd.items()}
            m.load_state_dict(sub)
            ref = [p.detach().clone() for p in m.parameters()] if cfg.get("prox_mu") else None
            ns = local_train(m, clients[i]["train"], epochs, lr, batch, g, cfg.get("prox_mu", 0.0), ref)
            new = m.state_dict()
            delta = {k: quantize_dequantize(new[k] - sub[k], cfg["bits"], g) for k in new}
            upd = {k: sub[k] + delta[k] for k in new}
            nw = len(clients[i]["train"][0])
            if h < HIDDEN:
                full, mask = embed(upd, h, gsd)
            else:
                full, mask = upd, {k: torch.ones_like(v) for k, v in gsd.items()}
            for k in acc:
                acc[k] += full[k] * mask[k] * nw
                cnt[k] += mask[k] * nw
            log["participation"][i] += 1
            log["samples"][i] += ns
            if budget is not None:
                budget[i] -= cost[i]
        for k in gsd:
            upd_mask = cnt[k] > 0
            gsd[k][upd_mask] = acc[k][upd_mask] / cnt[k][upd_mask]
        log["history"].append({"round": r, "selected": int(len(sel))})
    return gsd, hid, log


def eval_global(gsd, hid, clients, split):
    res = []
    cache = {}
    for i, c in enumerate(clients):
        h = int(hid[i])
        if h not in cache:
            m = GRUForecaster(h)
            m.load_state_dict(slice_state(gsd, h) if h < HIDDEN else gsd)
            cache[h] = m
        res.append(evaluate(cache[h], c[split], c["mu"], c["sd"]))
    return np.array(res)


def finetune_eval(gsd, hid, clients, lr, batch, seed, epochs_max=20, patience=3):
    """Personalisation: each client fine-tunes its (sub-)model from the global weights on its own
    training data, with early stopping on its validation data. Returns test metrics and samples used."""
    g = torch.Generator().manual_seed(seed + 777)
    res, samples = [], []
    for i, c in enumerate(clients):
        h = int(hid[i])
        m = GRUForecaster(h)
        m.load_state_dict(slice_state(gsd, h) if h < HIDDEN else gsd)
        best = evaluate(m, c["val"], c["mu"], c["sd"])[2]
        best_sd, bad, ns = {k: t.clone() for k, t in m.state_dict().items()}, 0, 0
        for ep in range(epochs_max):
            ns += local_train(m, c["train"], 1, lr, batch, g)
            v = evaluate(m, c["val"], c["mu"], c["sd"])[2]
            if v < best - 1e-5:
                best, best_sd, bad = v, {k: t.clone() for k, t in m.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= patience:
                    break
        m.load_state_dict(best_sd)
        res.append(evaluate(m, c["test"], c["mu"], c["sd"])); samples.append(ns)
    return np.array(res), np.array(samples)


def run_local(clients, tiers, epochs_max, lr, batch, seed, patience=5, width_rule="tier"):
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    res, samples, hid = [], [], []
    for i, c in enumerate(clients):
        h = hidden_for(client_width(width_rule, tiers[i]))
        m = GRUForecaster(h)
        best, best_sd, bad, ns = 1e9, None, 0, 0
        for ep in range(epochs_max):
            ns += local_train(m, c["train"], 1, lr, batch, g)
            v = evaluate(m, c["val"], c["mu"], c["sd"])[2]
            if v < best - 1e-5:
                best, best_sd, bad = v, {k: t.clone() for k, t in m.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= patience:
                    break
        m.load_state_dict(best_sd)
        res.append(evaluate(m, c["test"], c["mu"], c["sd"]))
        samples.append(ns); hid.append(h)
    return np.array(res), np.array(samples), np.array(hid)


def run_central(clients, epochs_max, lr, batch, seed, patience=5):
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    X = torch.cat([c["train"][0] for c in clients]); Y = torch.cat([c["train"][1] for c in clients])
    M = torch.cat([c["train"][2] for c in clients])
    m = GRUForecaster(HIDDEN)
    best, best_sd, bad = 1e9, None, 0
    for ep in range(epochs_max):
        local_train(m, (X, Y, M), 1, lr, 256, g)
        v = np.mean([evaluate(m, c["val"], c["mu"], c["sd"])[2] for c in clients])
        if v < best - 1e-5:
            best, best_sd, bad = v, {k: t.clone() for k, t in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(best_sd)
    return np.array([evaluate(m, c["test"], c["mu"], c["sd"]) for c in clients]), ep + 1


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--n_clients", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--frac", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--unavail", type=float, default=0.0)
    ap.add_argument("--budget_rounds", type=float, default=3.0)
    ap.add_argument("--tag", default="main")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    d = np.load(a.data)
    # household sample: fixed across methods (sample seed 12345), clients differ only by --n_clients
    rng = np.random.default_rng(12345)
    Xall, Iall = d["X"], d["imputed"]          # decompress once
    idx = np.sort(rng.choice(len(Xall), size=a.n_clients, replace=False))
    clients = [make_client_data(Xall[i], Iall[i]) for i in idx]
    trng = np.random.default_rng(1000 + a.seed)
    tiers = trng.choice([1, 2, 3], size=a.n_clients, p=TIER_MIX)
    extra = {}
    if a.method in ("local", "local_full"):
        res, samples, hid = run_local(clients, tiers, 50, a.lr, a.batch, a.seed,
                                      width_rule="tier" if a.method == "local" else "full")
        part = np.zeros(len(clients), int)
    elif a.method == "central":
        res, ep = run_central(clients, 50, a.lr, a.batch, a.seed)
        samples = np.array([len(c["train"][0]) * ep for c in clients]); hid = np.full(len(clients), HIDDEN)
        part = np.zeros(len(clients), int); extra["epochs"] = ep
    else:
        gsd, hid, log = run_fl(clients, tiers, a.method, a.rounds, a.frac, a.epochs, a.lr, a.batch, a.seed,
                               a.unavail, a.budget_rounds)
        res = eval_global(gsd, hid, clients, "test")
        samples, part = log["samples"], log["participation"]
        res_ft, samples_ft = finetune_eval(gsd, hid, clients, a.lr, a.batch, a.seed)
        extra["mae_finetuned"] = float(res_ft[:, 0].mean()); extra["rmse_finetuned"] = float(res_ft[:, 1].mean())
        extra["mae_worst10_finetuned"] = float(np.sort(res_ft[:, 0])[-max(1, len(res_ft) // 10):].mean())
        extra["selected_per_round"] = [h["selected"] for h in log["history"]]
    name = f"{a.tag}_{a.method}_n{a.n_clients}_s{a.seed}_u{a.unavail}"
    per_client = {
        "user_index": idx.tolist(), "tier": tiers.tolist(), "hidden": [int(x) for x in hid],
        "params": [n_params(int(x)) for x in hid], "train_flops_per_sample": [train_flops_per_sample(int(x)) for x in hid],
        "samples_processed": [int(x) for x in samples], "rounds_participated": [int(x) for x in part],
        "n_train": [len(c["train"][0]) for c in clients],
        "ft_samples": [int(x) for x in samples_ft] if a.method not in ("local", "local_full", "central") else None,
        "ft_test_mae_kwh": res_ft[:, 0].tolist() if a.method not in ("local", "local_full", "central") else None,
        "ft_test_rmse_kwh": res_ft[:, 1].tolist() if a.method not in ("local", "local_full", "central") else None,
        "test_mae_kwh": res[:, 0].tolist(), "test_rmse_kwh": res[:, 1].tolist(), "test_mse_z": res[:, 2].tolist(),
    }
    summary = {"method": a.method, "n_clients": a.n_clients, "seed": a.seed, "unavail": a.unavail, "tag": a.tag,
               "rounds": a.rounds, "frac": a.frac, "epochs": a.epochs, "budget_rounds": a.budget_rounds,
               "uplink_bits": METHODS.get(a.method, {}).get("bits", None),
               "mae": float(res[:, 0].mean()), "rmse": float(res[:, 1].mean()),
               "mae_worst10": float(np.sort(res[:, 0])[-max(1, len(res) // 10):].mean()),
               "wall_s": time.time() - t0, **extra}
    with open(os.path.join(a.out, name + ".json"), "w") as f:
        json.dump({"summary": summary, "per_client": per_client}, f)
    print(json.dumps({k: v for k, v in summary.items() if k != "selected_per_round"}))


if __name__ == "__main__":
    main()
