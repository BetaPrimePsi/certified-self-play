"""X1 (Section 9.1): the learning-progress reward, its factorial variants and the certificate in the two-program model. Writes results/x1.json."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from csp.env import two_program
from csp.rewards import certified_reward, gibbs, progress_reward

OUT = Path(__file__).resolve().parents[1] / "results"

ALPHA, LAM, ETA, BETA, ROUNDS, SEEDS, PRIOR_BATCH = 0.1, 1.0, 0.1, 0.3, 3000, 4, 64
BS = (8, 32, 128)
PS = (1, 4, 16, 64, 256)
SS = (0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2)
VARIANTS = [("D", "abs1"), ("G", "abs1"), ("D", "sq2"), ("G", "sq2"), ("D", "sgn1"), ("G", "sgn1"), ("cert", "")]
FACTORIAL_CELLS = [(32, 64, 1.0), (32, 64, 0.2), (32, 4, 0.2)]
TRACE_CELLS = [(32, 64, 0.2), (32, 64, 1.0), (32, 256, 3.2)]


def kappa(B, p, s):
    return LAM * B / (ETA * s ** 2 * np.sqrt(p))


def run(p, s, B, ref, transform, seed):
    env = two_program(p, s, ALPHA, LAM)
    rng = np.random.default_rng(seed)
    th = np.zeros(env.p)
    history = [th.copy()]
    won, struct_mass, bound = [], [], []
    n_noise_prev, t_struct, first_struct = 0, None, None
    for e in range(1, ROUNDS + 1):
        if ref == "cert":
            r = certified_reward(env, th, rng, ETA, B, "exact", PRIOR_BATCH)[0]
        else:
            r, _ = progress_reward(env, th, rng, ref, transform, prior_batch=PRIOR_BATCH, history=history, t=e - 1)
        q = gibbs(env.g0, r, BETA)
        won.append(r[1] > r[0])
        struct_mass.append(q[0])
        if ref == "D" and transform == "abs1" and n_noise_prev >= 1:
            w_ref = history[(e - 1) // 2][0]
            rho = LAM * (1 - w_ref) ** 2 * B / (2 * np.sqrt(np.pi) * ETA * s ** 2 * np.sqrt(p * n_noise_prev))
            bound.append((max(0.0, 1 - np.exp(-p / 16) - rho), r[1] > r[0]))
        idx = rng.choice(2, size=B, p=q)
        if first_struct is None and np.any(idx == 0):
            first_struct = e
        n_noise_prev = int(np.sum(idx == 1))
        th = th - ETA * env.exec_gradients(th, idx, rng).mean(0)
        history.append(th.copy())
        if t_struct is None and (1 - th[0]) ** 2 <= 1e-2:
            t_struct = e
    won = np.array(won, float)
    return dict(t_struct=t_struct, first_struct=first_struct, win_early=float(won[:200].mean()),
                win_late=float(won[-500:].mean()), final_struct=float((1 - th[0]) ** 2),
                final_noise=float(0.5 * (1 - ALPHA) * np.sum(th[1:] ** 2)), struct_mass=np.array(struct_mass), bound=bound)


def trace(m, k=10):
    return m[: len(m) // k * k].reshape(-1, k).mean(1).tolist()


def main():
    OUT.mkdir(exist_ok=True)
    sweep, calib = [], []
    for B in BS:
        for p in PS:
            for s in SS:
                runs = [run(p, s, B, "D", "abs1", seed) for seed in range(SEEDS)]
                for r in runs:
                    calib.extend(r.pop("bound"))
                    r.pop("struct_mass")
                sweep.append(dict(B=B, p=p, s=s, kappa=kappa(B, p, s), runs=runs))
                print(B, p, s, round(kappa(B, p, s), 2), [r["t_struct"] for r in runs], flush=True)
    factorial = []
    for B, p, s in FACTORIAL_CELLS:
        for ref, tr in VARIANTS:
            runs = [run(p, s, B, ref, tr, seed) for seed in range(SEEDS)]
            for r in runs:
                r.pop("bound")
                r["struct_mass"] = trace(r["struct_mass"]) if (B, p, s) in TRACE_CELLS else None
            factorial.append(dict(B=B, p=p, s=s, kappa=kappa(B, p, s), ref=ref, transform=tr, runs=runs))
            print("factorial", B, p, s, ref, tr, [r["t_struct"] for r in runs], [round(r["win_late"], 2) for r in runs], flush=True)
    traces = []
    for B, p, s in TRACE_CELLS:
        if (B, p, s) in FACTORIAL_CELLS:
            continue
        for ref, tr in [("D", "abs1"), ("cert", "")]:
            runs = [run(p, s, B, ref, tr, seed) for seed in range(SEEDS)]
            traces.append(dict(B=B, p=p, s=s, kappa=kappa(B, p, s), ref=ref, transform=tr,
                               struct_mass=[trace(r["struct_mass"]) for r in runs], t_struct=[r["t_struct"] for r in runs]))
    calib = np.array(calib, float)
    edges = np.linspace(0, 1, 11)
    which = np.clip(np.digitize(calib[:, 0], edges) - 1, 0, 9)
    calibration = []
    for k in range(10):
        sel = which == k
        calibration.append(dict(lo=float(edges[k]), hi=float(edges[k + 1]), n=int(sel.sum()),
                                mean_bound=float(calib[sel, 0].mean()) if sel.any() else None,
                                freq=float(calib[sel, 1].mean()) if sel.any() else None))
    prior_t = int(np.ceil(np.log(1e-2) / (2 * np.log(1 - ETA * LAM * ALPHA))))
    escape = {B: float((1 - ALPHA) / ALPHA * np.exp(2 / BETA) / B) for B in BS}
    json.dump(dict(config=dict(alpha=ALPHA, lam=LAM, eta=ETA, beta=BETA, rounds=ROUNDS, seeds=SEEDS, prior_batch=PRIOR_BATCH),
                   prior_t_struct=prior_t, predicted_escape=escape, sweep=sweep, factorial=factorial, traces=traces,
                   calibration=calibration), open(OUT / "x1.json", "w"), indent=1)


if __name__ == "__main__":
    main()
