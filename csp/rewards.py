import numpy as np


def gibbs(g0, r, beta):
    """KL-regularized generator with batch z-scored rewards, as in the base paper."""
    sd = np.std(r)
    z = (r - np.mean(r)) / (sd if sd > 0 else 1.0)
    w = g0 * np.exp(np.clip(z / beta, -60, 60))
    return w / w.sum()


class LCBScores:
    """Per-program exponential averages of reward estimates, lowered by lcb standard errors.

    update(xs, reps) takes estimates of shape (replicates, len(xs)) for programs xs.  Programs never
    scored get 0.  A program scored from fewer than two estimates gets the pooled variance of the
    programs that have more.
    """

    def __init__(self, K, smoothing, lcb):
        self.smoothing, self.lcb = smoothing, lcb
        self.avg, self.sq, self.n = np.zeros(K), np.zeros(K), np.zeros(K)

    def update(self, xs, reps):
        lam = self.smoothing
        m, m2 = reps.mean(0), (reps ** 2).mean(0)
        fresh = self.n[xs] == 0
        self.avg[xs] = np.where(fresh, m, lam * self.avg[xs] + (1 - lam) * m)
        self.sq[xs] = np.where(fresh, m2, lam * self.sq[xs] + (1 - lam) * m2)
        self.n[xs] = lam * self.n[xs] + reps.shape[0]
        return self.scores()

    def scores(self):
        if self.lcb <= 0:
            return self.avg
        seen, many = self.n > 0, self.n > 1
        var = np.where(many, np.maximum(self.sq - self.avg ** 2, 0.0) * self.n / np.maximum(self.n - 1, 1e-12), 0.0)
        pooled = var[many].mean() if np.any(many) else np.var(self.avg[seen])
        var = np.where(many, var, pooled)
        return np.where(seen, self.avg - self.lcb * np.sqrt(var / np.maximum(self.n, 1.0)), 0.0)


def displacement(history, t):
    return history[t // 2] - history[t]


def progress_reward(env, th, rng, ref, transform, state=None, prior_batch=64, history=None, t=None):
    """Learning-progress rewards of the form T(<g, v>) for every program.

    ref: 'D' uses the displacement theta_{t/2} - theta_t, 'G' an independent prior-batch gradient.
    transform: 'abs1' |<g,v>|, 'sq2' <g1,v><g2,v>, 'sgn1' <g,v>.
    Returns rewards and the number of executions per program used.
    """
    state = state if state is not None else env.state(th)
    if ref == "D":
        v = displacement(history, t)
    else:
        idx = rng.choice(env.K, size=prior_batch, p=env.g0)
        v = env.exec_gradients(th, idx, rng, state).mean(0)
    all_x = np.arange(env.K)
    g1 = env.exec_gradients(th, all_x, rng, state)
    if transform == "abs1":
        return np.abs(g1 @ v), 1
    if transform == "sgn1":
        return g1 @ v, 1
    g2 = env.exec_gradients(th, all_x, rng, state)
    return (g1 @ v) * (g2 @ v), 2


def paper_reward(env, th, rng, history, t, state=None):
    return progress_reward(env, th, rng, "D", "abs1", state=state, history=history, t=t)


def certified_reward(env, th, rng, eta, B, curvature="exact", prior_batch=64, state=None, replicates=1, programs=None, probes=8):
    """Unbiased estimate of the one-step certificate r(x) from split executions.

    r(x) = eta <grad R, g_x> - eta^2/2 (<g_x, H g_x> + tr(H Sigma_x)/B), with P = I.
    curvature: 'exact' (Gauss-Newton of R), 'diag' (Hutchinson estimate of its diagonal from
    `probes` products) or 'none'.  programs: indices to score, all by default.
    The transfer term <grad R, g_x> is split into the self part g0(x) <g_x, g_x>, estimated from
    the two executions of x, and the part from other programs, estimated from the prior batch
    with the executions of x removed.  Both parts are unbiased.
    Returns an array of shape (replicates, len(programs)).
    """
    state = state if state is not None else env.state(th)
    if curvature == "exact":
        H = env.gn_curvature(th)
        Hm = lambda a, b: np.sum((a @ H) * b, axis=1)
    elif curvature == "diag":
        H = env.gn_curvature(th)
        z = rng.choice([-1.0, 1.0], size=(probes, env.p))
        h = np.mean(z * (z @ H), axis=0)
        Hm = lambda a, b: np.sum(a * h * b, axis=1)
    else:
        Hm = lambda a, b: np.zeros(len(a))
    xs = np.arange(env.K) if programs is None else np.asarray(programs, int)
    out = []
    for _ in range(replicates):
        idx = rng.choice(env.K, size=prior_batch, p=env.g0)
        gb = env.exec_gradients(th, idx, rng, state)
        own = np.zeros((env.K, env.p))
        np.add.at(own, idx, gb)
        others = (gb.sum(0)[None, :] - own[xs]) / prior_batch
        g1 = env.exec_gradients(th, xs, rng, state)
        g2 = env.exec_gradients(th, xs, rng, state)
        value = eta * (0.5 * np.sum((g1 + g2) * others, axis=1) + env.g0[xs] * np.sum(g1 * g2, axis=1))
        d = g1 - g2
        out.append(value - 0.5 * eta ** 2 * (Hm(g1, g2) + Hm(d, d) / (2 * B)))
    return np.array(out)


def exact_certificate(env, th, eta, B):
    """The certificate r(x) of every program computed from the environment's exact statistics (P = I)."""
    r, J, G = env.state(th)
    H = env.gn_curvature(th)
    gR = env.prior_gradient(th)
    noise = np.array([env.s[x] ** 2 * np.trace(J[env.rows_of[x]] @ H @ J[env.rows_of[x]].T) for x in range(env.K)])
    return eta * G @ gR - 0.5 * eta ** 2 * (np.sum((G @ H) * G, axis=1) + noise / B)


def unlock_bonus(env, th, rng, eta, horizon, n_targets=8, state=None, programs=None):
    """Order-2 lookahead of the self-value of other programs.

    Moving a flow time T = eta * horizon along program x changes the self-value
    g0(b) ||g_b||^2 of program b to g0(b) ||g_b - T H_b g_x||^2 to second order.
    The bonus is eta times the change, averaged over b ~ g0, estimated from
    independent executions of x and b so that it is unbiased (Theorem 5, item 3).
    """
    state = state if state is not None else env.state(th)
    xs = np.arange(env.K) if programs is None else np.asarray(programs, int)
    g1 = env.exec_gradients(th, xs, rng, state)
    g2 = env.exec_gradients(th, xs, rng, state)
    targets = rng.choice(env.K, size=n_targets, p=env.g0)
    gb = env.exec_gradients(th, targets, rng, state)
    T = eta * horizon
    bonus = np.zeros(len(xs))
    for b, g_b in zip(targets, gb):
        Hb = env.program_hessian(th, b)
        bonus += T ** 2 * np.einsum("kp,kp->k", g1 @ Hb, g2 @ Hb) - 2 * T * (g1 @ Hb) @ g_b
    return eta * bonus / n_targets
