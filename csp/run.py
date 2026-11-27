import numpy as np
from scipy.stats import norm, t as student_t

from .cost import CostModel
from .rewards import LCBScores, certified_reward, exact_certificate, gibbs, progress_reward, unlock_bonus


class Clock:
    """Tracks compute and logs the excess prior risk of the committed parameters."""

    def __init__(self, env, budget, every=1):
        self.env, self.budget, self.every = env, budget, every
        self.compute = 0.0
        self.log_c, self.log_e = [0.0], []
        self.n = 0

    def start(self, th):
        self.log_e.append(self.env.excess(th))

    def tick(self, cost, committed):
        self.compute += cost
        self.n += 1
        if self.n % self.every == 0:
            self.log_c.append(self.compute)
            self.log_e.append(self.env.excess(committed))

    @property
    def done(self):
        return self.compute >= self.budget

    def curve(self):
        return np.array(self.log_c), np.array(self.log_e)


class Proposal:
    """Scores programs and returns (q, cost).

    kind: 'paper', 'factorial:REF:TRANSFORM', 'certified', 'lookahead' or 'exact'.  'exact' tilts by the
    true certificate and is charged as 'certified'; it is a reference, not a method.
    For the certified kinds, each refresh scores a uniform subsample of a fraction `frac` of the
    pool.  Per-program scores are exponential averages with factor `smoothing`; with lcb > 0
    the score is the average minus lcb standard errors.
    """

    def __init__(self, kind, eta, B, beta, cost, curvature="exact", prior_batch=64, horizon=0, n_targets=8, probes=8,
                 replicates=1, smoothing=0.0, lcb=0.0, frac=1.0):
        self.kind, self.eta, self.B, self.beta, self.cm = kind, eta, B, beta, cost
        self.curvature, self.prior_batch, self.horizon, self.n_targets, self.probes = curvature, prior_batch, horizon, n_targets, probes
        self.replicates, self.smoothing, self.lcb, self.frac = replicates, smoothing, lcb, frac
        self.scores = None

    def score(self, xs, reps):
        if self.scores is None:
            self.scores = LCBScores(self.K, self.smoothing, self.lcb)
        return self.scores.update(xs, reps)

    def cost(self, m):
        c = self.replicates * (self.cm.score(m, 2) + self.cm.prior_batch(self.prior_batch))
        if self.curvature == "exact":
            c += m * self.cm.hvp
        elif self.curvature == "diag":
            c += self.probes * self.cm.hvp
        if self.kind == "lookahead":
            c += self.cm.score(m, 2) + self.n_targets * (self.cm.gradient + 2 * m * self.cm.hvp)
        return c

    def refresh_cost(self, K):
        if self.kind == "paper":
            return self.cm.score(K, 1)
        if self.kind.startswith("factorial"):
            _, ref, tr = self.kind.split(":")
            return self.cm.score(K, 1 if tr in ("abs1", "sgn1") else 2) + (self.cm.prior_batch(self.prior_batch) if ref == "G" else 0.0)
        return self.cost(max(1, min(K, int(round(self.frac * K)))))

    def __call__(self, env, th, rng, history, t):
        state = env.state(th)
        K = self.K = env.K
        if self.kind == "paper":
            r, ne = progress_reward(env, th, rng, "D", "abs1", state=state, history=history, t=t)
            return gibbs(env.g0, r, self.beta), self.cm.score(K, ne)
        if self.kind.startswith("factorial"):
            _, ref, tr = self.kind.split(":")
            r, ne = progress_reward(env, th, rng, ref, tr, state=state, prior_batch=self.prior_batch, history=history, t=t)
            c = self.cm.score(K, ne) + (self.cm.prior_batch(self.prior_batch) if ref == "G" else 0.0)
            return gibbs(env.g0, r, self.beta), c
        m = max(1, int(round(self.frac * K)))
        if self.kind == "exact":
            return gibbs(env.g0, exact_certificate(env, th, self.eta, self.B), self.beta), self.cost(m)
        xs = np.arange(K) if m >= K else np.sort(rng.choice(K, size=m, replace=False))
        r = certified_reward(env, th, rng, self.eta, self.B, self.curvature, self.prior_batch, state, self.replicates, xs, self.probes)
        if self.kind == "lookahead":
            r = r + unlock_bonus(env, th, rng, self.eta, self.horizon, self.n_targets, state, xs)[None, :]
        return gibbs(env.g0, self.score(xs, r), self.beta), self.cost(len(xs))


class Trainer:
    def __init__(self, env, seed, budget, eta=0.1, B=48, cost=None, log_every=1, stratify=True):
        self.env, self.eta, self.B, self.stratify = env, eta, B, stratify
        self.cm = cost or CostModel()
        self.rng = np.random.default_rng(seed)
        self.th = np.zeros(env.p)
        self.history = [self.th.copy()]
        self.clock = Clock(env, budget, log_every)
        self.clock.start(self.th)
        self.info = {}

    def step(self, th, q, committed, extra_cost=0.0):
        idx = self.rng.choice(self.env.K, size=self.B, p=q)
        g = self.env.exec_gradients(th, idx, self.rng).mean(0)
        th = th - self.eta * g
        self.history.append(th.copy())
        self.clock.tick(self.cm.learner_step(self.B) + extra_cost, th if committed is None else committed)
        return th

    def allocation(self, n_V):
        return np.maximum(2, np.round(n_V * self.env.g0).astype(int))

    def measure_size(self, n_V):
        return int(self.allocation(n_V).sum()) if self.stratify else n_V

    def measure(self, th0, th1, n_V, z):
        """Confidence interval for R(th0) - R(th1) from common-random-number executions.

        Stratified over programs: each program gets max(2, round(n_V g0(x))) executions and the
        estimate is sum_x g0(x) mean_j d_xj.  Without stratification, n_V programs are drawn from
        g0.  The cost counts every execution.
        """
        g0, K = self.env.g0, self.env.K
        if not self.stratify:
            idx = self.rng.choice(K, size=n_V, p=g0)
            l0, l1 = self.env.exec_losses([th0, th1], idx, self.rng)
            d = l0 - l1
            m, sd = float(d.mean()), float(d.std(ddof=1) / np.sqrt(n_V))
            return m - z * sd, m, m + z * sd, self.cm.validation(n_V)
        n = self.allocation(n_V)
        idx = np.repeat(np.arange(K), n)
        l0, l1 = self.env.exec_losses([th0, th1], idx, self.rng)
        d = l0 - l1
        starts = np.concatenate([[0], np.cumsum(n)[:-1]])
        mean_x = np.add.reduceat(d, starts) / n
        var_x = (np.add.reduceat(d * d, starts) - n * mean_x ** 2) / (n - 1)
        m = float(g0 @ mean_x)
        sd = float(np.sqrt(np.sum(g0 ** 2 * np.maximum(var_x, 0.0) / n)))
        return m - z * sd, m, m + z * sd, self.cm.validation(len(idx))

    def run_prior(self):
        while not self.clock.done:
            self.th = self.step(self.th, self.env.g0, None)
        return self

    def run_steered(self, proposal, refresh):
        q, t = self.env.g0, 0
        noise = self.env.labels == "noise"
        mass = []
        while not self.clock.done:
            extra = 0.0
            if t % refresh == 0:
                q, extra = proposal(self.env, self.th, self.rng, self.history, len(self.history) - 1)
            mass.append(q[noise].sum())
            self.th = self.step(self.th, q, None, extra)
            t += 1
        self.info["noise_mass"] = np.array(mass)
        return self

    def run_pertest(self, proposal, refresh, replicates=8, level=0.01):
        tcrit = student_t.ppf(1 - level, replicates - 1)
        q, t, acc, dec = self.env.g0, 0, 0, 0
        while not self.clock.done:
            extra = 0.0
            if t % refresh == 0:
                qh, extra = proposal(self.env, self.th, self.rng, self.history, len(self.history) - 1)
                reps = certified_reward(self.env, self.th, self.rng, self.eta, self.B, proposal.curvature, proposal.prior_batch, replicates=replicates, probes=proposal.probes)
                extra += replicates * (self.cm.score(self.env.K, 2) + self.cm.prior_batch(proposal.prior_batch))
                extra += self.env.K * self.cm.hvp if proposal.curvature == "exact" else (proposal.probes * self.cm.hvp if proposal.curvature == "diag" else 0.0)
                D = reps @ (qh - self.env.g0)
                ok = D.mean() - tcrit * D.std(ddof=1) / np.sqrt(replicates) > 0
                q = qh if ok else self.env.g0
                acc += ok; dec += 1
            self.th = self.step(self.th, q, None, extra)
            t += 1
        self.info["accept_rate"] = acc / max(dec, 1)
        return self

    def run_heuristic(self, proposal, refresh, h=50, n_V=256, decay=0.7, explore=4):
        est = {"prior": None, "steer": None}
        blocks = 0
        while not self.clock.done:
            if est["prior"] is None:
                arm = "prior"
            elif est["steer"] is None:
                arm = "steer"
            elif blocks % explore == explore - 1:
                arm = "prior" if est["steer"] >= est["prior"] else "steer"
            else:
                arm = "steer" if est["steer"] > est["prior"] else "prior"
            th0, cost, q = self.th.copy(), 0.0, self.env.g0
            for s in range(h):
                extra = 0.0
                if arm == "steer" and s % refresh == 0:
                    q, extra = proposal(self.env, self.th, self.rng, self.history, len(self.history) - 1)
                self.th = self.step(self.th, q, None, extra)
                cost += self.cm.learner_step(self.B) + extra
            _, m, _, cv = self.measure(th0, self.th, n_V, 0.0)
            self.clock.tick(cv, self.th)
            rate = m / (cost + cv)
            est[arm] = rate if est[arm] is None else decay * est[arm] + (1 - decay) * rate
            blocks += 1
        return self

    def run_ledger(self, proposal, refresh, alpha=0.1, h=50, h_trial=25, n_V=256, delta=0.05, trials_per_measure=4, n_rates=3,
                   max_backoff=64, audit=False):
        """Conservative self-play (Algorithm CSP).

        Prior blocks of h steps add alpha times their compute to the ledger L.  When L can pay for a
        measurement and a trial, a prior block is measured to refresh the upper bound on the prior's
        rate; then up to trials_per_measure steered trials of h_trial steps are run while L allows.
        A trial is kept iff the lower confidence bound on its progress is nonnegative, and adds that
        bound in units of prior compute.  A reverted trial doubles the wait before the next attempt.
        """
        cm, B, env = self.cm, self.B, self.env
        step_c = cm.learner_step(B)
        c_meas = cm.validation(self.measure_size(n_V))
        c_trial_bar = h_trial * step_c + int(np.ceil(h_trial / refresh)) * proposal.refresh_cost(env.K) + c_meas
        L, rates, wait, backoff, b = 0.0, [], 0, 1, 0
        trace, events, kept, tried, steer_compute = [], [], 0, 0, 0.0

        def z_of(k):
            return norm.ppf(1 - delta / (k * (k + 1)))

        def prior_block():
            c = 0.0
            for _ in range(h):
                self.th = self.step(self.th, env.g0, None)
                c += step_c
            return c

        while not self.clock.done:
            if wait > 0 or L - (1 - alpha) * (c_trial_bar + c_meas) < 0:
                c = prior_block()
                L += alpha * c
                wait -= 1
                trace.append((self.clock.compute, L))
                if audit:
                    events.append(dict(kind="prior", compute=self.clock.compute, equivalent=c))
                continue
            th0 = self.th.copy()
            c = prior_block()
            b += 1
            lo, m, hi, cv = self.measure(th0, self.th, n_V, z_of(b))
            self.clock.tick(cv, self.th)
            L += alpha * c - (1 - alpha) * cv
            rates.append((m, (hi - m) / z_of(b), c))
            pooled = np.array(rates[-n_rates:])
            pi_ucb = float((pooled[:, 0].sum() + z_of(b) * np.sqrt(np.sum(pooled[:, 1] ** 2))) / pooled[:, 2].sum())
            trace.append((self.clock.compute, L))
            if audit:
                events.append(dict(kind="prior", compute=self.clock.compute, equivalent=c, pi_ucb=pi_ucb))
            if pi_ucb <= 0:
                wait = backoff
                continue
            for _ in range(trials_per_measure):
                if self.clock.done or L - (1 - alpha) * c_trial_bar < 0:
                    break
                th0, n_hist, c = self.th.copy(), len(self.history), 0.0
                thw, q, mix = th0.copy(), env.g0, np.zeros(env.K)
                for s in range(h_trial):
                    extra = 0.0
                    if s % refresh == 0:
                        q, extra = proposal(env, thw, self.rng, self.history, len(self.history) - 1)
                    mix += q / h_trial
                    thw = self.step(thw, q, th0, extra)
                    c += step_c + extra
                b += 1
                lo, m, hi, cv = self.measure(th0, thw, n_V, z_of(b))
                c += cv
                tried += 1
                keep = lo >= 0
                if keep:
                    self.th = thw
                    credit = lo / pi_ucb
                    kept += 1
                    steer_compute += c
                else:
                    del self.history[n_hist:]
                    credit = 0.0
                self.clock.tick(cv, self.th)
                L += credit - (1 - alpha) * c
                trace.append((self.clock.compute, L))
                if audit:
                    events.append(dict(kind="trial", compute=self.clock.compute, cost=c, kept=bool(keep), credit=credit, lo=lo, se=(m - lo) / z_of(b), pi_ucb=pi_ucb,
                                       start=th0, delta=env.excess(th0) - env.excess(thw), mix=mix))
                if not keep:
                    backoff = min(max_backoff, 2 * backoff)
                    wait = backoff
                    break
                backoff = 1
        self.info.update(ledger=np.array(trace), kept=kept, tried=tried, steer_fraction=steer_compute / max(self.clock.compute, 1.0), events=events)
        return self
