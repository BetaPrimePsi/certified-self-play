"""X3 (Section 9.3): regime coordinates, estimator resolution and race for a transformer on Markov-source programs. Writes results/x3_*.json."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from csp.markov import MarkovCertified, MarkovPaper, MarkovPool, MarkovRun, sequence_ce

OUT = Path(__file__).resolve().parents[1] / "results"

B, LR, STEPS, SEEDS, REFRESH = 32, 3e-3, 4000, 3, 10
BUDGET = STEPS * B * 3.0
HELD_OUT = (0.05, 3.0)
REGIME_PROGRAMS, REGIME_EXECUTIONS, REGIME_AT = 16, 32, (0, 500)


def type_weights(pool, chosen):
    """Weights on the sampled programs that give each type its prior mass."""
    lab = pool.labels[chosen]
    return np.array([pool.g0[pool.labels == c].sum() / np.sum(lab == c) for c in lab])


def regimes_transformer(pool, R, rng):
    """Value, transfer coefficient, noise ratio and noise dimension of sampled programs of each type."""
    P = R.precondition()
    types = np.unique(pool.labels)
    chosen = np.concatenate([rng.choice(np.flatnonzero(pool.labels == c), REGIME_PROGRAMS, replace=False) for c in types])
    means, trace, dim = [], [], []
    fisher = torch.zeros_like(P)
    for x in chosen:
        G = R.per_sequence_grads(torch.as_tensor(pool.sample(np.full(REGIME_EXECUTIONS, x), rng)))
        fisher += (G * G).mean(0) / len(chosen)
        mu = G.mean(0)
        C = (G - mu) * P.sqrt()
        gram = C @ C.T / (REGIME_EXECUTIONS - 1)
        means.append(mu)
        trace.append(C)
        dim.append(float(torch.trace(gram) ** 2 / (gram * gram).sum()))
    M = torch.stack(means)
    Kmat = (M * P) @ M.T
    w = torch.as_tensor(type_weights(pool, chosen), dtype=M.dtype)
    V = Kmat @ w
    out = []
    for i, x in enumerate(chosen):
        others = np.delete(np.arange(len(chosen)), i)
        kappa = float((Kmat[i, others] * w[others]).sum() / w[others].sum() / Kmat[i, i])
        noise = float(((trace[i] * trace[i]) * (P * fisher)).sum() / (REGIME_EXECUTIONS - 1))
        nu = R.lr * noise / (2 * B * float(V[i])) if V[i] > 0 else float("inf")
        out.append(dict(type=str(pool.labels[x]), value=float(V[i]), kappa=kappa, nu=nu, dim=dim[i]))
    return out


def bigram_gradients(x, V):
    """Per-sequence gradients of the cross-entropy of a bigram logit table at zero."""
    n, L = x.shape
    G = np.zeros((n, V, V))
    for t in range(1, L):
        G[np.arange(n), x[:, t - 1]] += 1.0 / V
        G[np.arange(n), x[:, t - 1], x[:, t]] -= 1.0
    return G.reshape(n, -1) / (L - 1)


def regimes_bigram(pool, rng):
    types = np.unique(pool.labels)
    chosen = np.concatenate([rng.choice(np.flatnonzero(pool.labels == c), REGIME_PROGRAMS, replace=False) for c in types])
    Gs = [bigram_gradients(pool.sample(np.full(REGIME_EXECUTIONS, x), rng), pool.V) for x in chosen]
    fisher = np.mean([np.mean(G * G, 0) for G in Gs], 0)
    M = np.array([G.mean(0) for G in Gs])
    Kmat = M @ M.T
    w = type_weights(pool, chosen)
    V = Kmat @ w
    out = []
    for i, x in enumerate(chosen):
        C = Gs[i] - M[i]
        gram = C @ C.T / (REGIME_EXECUTIONS - 1)
        others = np.delete(np.arange(len(chosen)), i)
        noise = float(np.sum(C * C * fisher) / (REGIME_EXECUTIONS - 1))
        kappa = float(np.sum(Kmat[i, others] * w[others]) / w[others].sum() / Kmat[i, i])
        out.append(dict(type=str(pool.labels[x]), value=float(V[i]), kappa=kappa,
                        nu=0.1 * noise / (2 * B * V[i]) if V[i] > 0 else float("inf"),
                        dim=float(np.trace(gram) ** 2 / np.sum(gram * gram))))
    return out


def held_out(pool, R, seed):
    rng = np.random.default_rng(20_000 + seed)
    out = {}
    for a in HELD_OUT:
        P = rng.gamma(np.full((256, pool.V, pool.V), a))
        P /= P.sum(2, keepdims=True)
        x = pool.sample(np.zeros(256, int), rng, P=P)
        with torch.no_grad():
            ce = sequence_ce(R.model, torch.as_tensor(x)).numpy()
        out[str(a)] = float(np.mean(ce - pool.icl_bayes_ce(x, a)))
    return out


def regimes(seed):
    torch.manual_seed(seed)
    pool = MarkovPool(seed)
    rng = np.random.default_rng(30_000 + seed)
    R = MarkovRun(pool, seed, budget=REGIME_AT[-1] * B * 3.0, B=B, lr=LR)
    res = {"bigram": regimes_bigram(pool, rng)}
    for t in REGIME_AT:
        while R.t < t:
            R.train_step(pool.g0)
        res[f"transformer_t{t}"] = regimes_transformer(pool, R, rng)
    return res


def snr(seed, at=500, refreshes=6):
    """Mean and spread of single-refresh certificate estimates by program type, after `at` prior steps."""
    pool = MarkovPool(seed)
    R = MarkovRun(pool, seed, budget=at * B * 3.0, B=B, lr=LR)
    while R.t < at:
        R.train_step(pool.g0)
    est = []
    for _ in range(refreshes):
        sc = MarkovCertified(frac=1.0, lcb=0.0, smoothing=0.0)
        sc(R)
        est.append(sc.scores.avg.copy())
    E = np.array(est)
    out = {}
    for t in np.unique(pool.labels):
        sel = pool.labels == t
        out[str(t)] = dict(mean=float(E[:, sel].mean()), sd_single=float(E[:, sel].std(0, ddof=1).mean()),
                           sd_programs=float(E[:, sel].mean(0).std(ddof=1)))
    return out


def race(seed, method):
    pool = MarkovPool(seed)
    R = MarkovRun(pool, seed, BUDGET, B=B, lr=LR)
    if method == "prior":
        R.run(None)
    elif method == "paper":
        R.run(MarkovPaper(), REFRESH)
    elif method == "certified":
        R.run(MarkovCertified(), REFRESH)
    elif method == "certified-avg":
        R.run(MarkovCertified(smoothing=0.9), REFRESH)
    elif method == "ledger(certified)":
        R.run_ledger(MarkovCertified(), REFRESH, alpha=0.1)
    elif method == "ledger(paper)":
        R.run_ledger(MarkovPaper(), REFRESH, alpha=0.1)
    rec = dict(seed=seed, method=method, log=R.log, held_out=held_out(pool, R, seed))
    if R.mass:
        keys = R.mass[0].keys()
        rec["mass"] = [{k: float(np.mean([m[k] for m in R.mass[i:i + 50]])) for k in keys} for i in range(0, len(R.mass), 50)]
    if hasattr(R, "trials"):
        rec["trials"] = R.trials
    return rec


def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    part = sys.argv[1]
    if part == "regimes":
        json.dump({str(s): regimes(s) for s in range(SEEDS)}, open(OUT / "x3_regimes.json", "w"))
        return
    if part == "snr":
        json.dump({str(s): snr(s) for s in range(SEEDS)}, open(OUT / "x3_snr.json", "w"))
        return
    methods = part.split(",")
    res = []
    for seed in range(SEEDS):
        for m in methods:
            rec = race(seed, m)
            res.append(rec)
            print(seed, m, round(rec["log"][-1]["excess"], 4), rec["log"][-1]["by_type"], rec["held_out"], flush=True)
    json.dump(dict(config=dict(B=B, lr=LR, steps=STEPS, seeds=SEEDS, refresh=REFRESH, budget=BUDGET, held_out=HELD_OUT), runs=res),
              open(OUT / f"x3_{part.replace(',', '_').replace('(', '').replace(')', '')}.json", "w"))


if __name__ == "__main__":
    main()
