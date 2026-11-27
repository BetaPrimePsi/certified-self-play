import copy

import numpy as np
import torch
from scipy.stats import norm
from torch import nn
from torch.func import functional_call, grad, vmap

from .rewards import LCBScores, gibbs


class MarkovPool:
    """Programs that emit token sequences of length L over V symbols.

    'icl' programs draw a fresh transition matrix with rows Dir(a_x) at every execution, so the
    sequence must be predicted in context; 'chain' programs use one fixed transition matrix;
    'noise' programs emit uniform tokens.  The first token is uniform.
    """

    def __init__(self, seed, V=8, L=64, n_icl=64, n_chain=64, n_noise=128, a_range=(0.1, 1.0), chain_a=0.3):
        rng = np.random.default_rng(seed)
        self.V, self.L = V, L
        self.a = np.exp(rng.uniform(np.log(a_range[0]), np.log(a_range[1]), n_icl))
        self.P = rng.dirichlet(chain_a * np.ones(V), size=(n_chain, V))
        self.labels = np.array(["icl"] * n_icl + ["chain"] * n_chain + ["noise"] * n_noise)
        self.K = len(self.labels)
        self.g0 = np.ones(self.K) / self.K
        self.n_icl, self.n_chain = n_icl, n_chain

    def transitions(self, js, rng):
        V = self.V
        P = np.full((len(js), V, V), 1.0 / V)
        icl = js < self.n_icl
        if icl.any():
            P[icl] = rng.gamma(np.repeat(self.a[js[icl]], V * V).reshape(-1, V, V))
            P[icl] /= P[icl].sum(2, keepdims=True)
        ch = (js >= self.n_icl) & (js < self.n_icl + self.n_chain)
        P[ch] = self.P[js[ch] - self.n_icl]
        return P

    def sample(self, js, rng, P=None):
        js = np.asarray(js)
        n, L = len(js), self.L
        P = self.transitions(js, rng) if P is None else P
        x = np.empty((n, L), dtype=np.int64)
        x[:, 0] = rng.integers(self.V, size=n)
        u = rng.random((n, L))
        for t in range(1, L):
            c = np.cumsum(P[np.arange(n), x[:, t - 1]], axis=1)
            x[:, t] = np.minimum((u[:, t:t + 1] > c).sum(1), self.V - 1)
        return x

    def bayes_ce(self, x, g0=None):
        """Per-sequence mean cross-entropy (nats) of the posterior predictive of the g0 mixture."""
        g0 = self.g0 if g0 is None else g0
        V, n = self.V, len(x)
        w_icl = g0[: self.n_icl]
        w_chain = g0[self.n_icl:self.n_icl + self.n_chain]
        w_noise = g0[self.n_icl + self.n_chain:].sum()
        logw = np.concatenate([np.log(np.maximum(w_icl, 1e-300)), np.log(np.maximum(w_chain, 1e-300)), [np.log(max(w_noise, 1e-300))]])
        loglik = np.zeros((n, len(logw)))
        cnt = np.zeros((n, V, V))
        ce = np.zeros(n)
        r = np.arange(n)
        for t in range(1, x.shape[1]):
            i, j = x[:, t - 1], x[:, t]
            row = cnt[r, i]
            p_icl = (row[:, None, :] + self.a[None, :, None]) / (row.sum(1)[:, None, None] + V * self.a[None, :, None])
            p_chain = self.P[:, i].transpose(1, 0, 2)
            p_all = np.concatenate([p_icl, p_chain, np.full((n, 1, V), 1.0 / V)], axis=1)
            post = loglik + logw
            post = np.exp(post - post.max(1, keepdims=True))
            post /= post.sum(1, keepdims=True)
            pred = np.einsum("nc,ncv->nv", post, p_all)
            ce -= np.log(pred[r, j])
            loglik += np.log(p_all[r, :, j])
            cnt[r, i, j] += 1
        return ce / (x.shape[1] - 1)

    def icl_bayes_ce(self, x, a):
        """Cross-entropy of the Dirichlet(a) count predictor, the Bayes predictor of an icl program with parameter a."""
        V, n = self.V, len(x)
        cnt = np.zeros((n, V, V))
        ce = np.zeros(n)
        r = np.arange(n)
        for t in range(1, x.shape[1]):
            i, j = x[:, t - 1], x[:, t]
            row = cnt[r, i]
            ce -= np.log((row[r, j] + a) / (row.sum(1) + V * a))
            cnt[r, i, j] += 1
        return ce / (x.shape[1] - 1)


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, z, mask):
        n, L, d = z.shape
        q, k, v = self.qkv(self.ln1(z)).split(d, dim=2)
        q, k, v = (t.reshape(n, L, self.h, d // self.h).transpose(1, 2) for t in (q, k, v))
        att = (q @ k.transpose(-1, -2)) / (d // self.h) ** 0.5 + mask
        y = (att.softmax(-1) @ v).transpose(1, 2).reshape(n, L, d)
        z = z + self.proj(y)
        return z + self.mlp(self.ln2(z))


class Transformer(nn.Module):
    def __init__(self, V, L, d=64, heads=2, layers=2):
        super().__init__()
        self.emb, self.pos = nn.Embedding(V, d), nn.Embedding(L, d)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln, self.out = nn.LayerNorm(d), nn.Linear(d, V)
        self.register_buffer("mask", torch.triu(torch.full((L, L), float("-inf")), 1))

    def forward(self, x):
        L = x.shape[1]
        z = self.emb(x) + self.pos(torch.arange(L))
        for b in self.blocks:
            z = b(z, self.mask[:L, :L])
        return self.out(self.ln(z))


def sequence_ce(model, x):
    logits = model(x[:, :-1])
    V = logits.shape[-1]
    return nn.functional.cross_entropy(logits.reshape(-1, V), x[:, 1:].reshape(-1), reduction="none").view(x.shape[0], -1).mean(1)


class MarkovRun:
    """Adam on executions from a generator.  Compute is counted in sequence forward passes."""

    FWD, BWD = 1.0, 2.0

    def __init__(self, pool, seed, budget, B=32, lr=3e-3, eval_per_program=4, log_every=25):
        self.pool, self.budget, self.B, self.lr = pool, budget, B, lr
        torch.manual_seed(seed)
        self.model = Transformer(pool.V, pool.L)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.names = [k for k, _ in self.model.named_parameters()]
        self.rng = np.random.default_rng(seed + 1)
        eval_rng = np.random.default_rng(10_000 + seed)
        ids = np.repeat(np.arange(pool.K), eval_per_program)
        self.eval_x = torch.as_tensor(pool.sample(ids, eval_rng))
        self.eval_ids = ids
        self.eval_bayes = pool.bayes_ce(self.eval_x.numpy())
        self.compute, self.t = 0.0, 0
        self.log_every = log_every
        self.log = []
        self.record()

    def excess(self, model=None):
        with torch.no_grad():
            ce = sequence_ce(model or self.model, self.eval_x).numpy()
        per = np.array([np.mean(ce[self.eval_ids == j] - self.eval_bayes[self.eval_ids == j]) for j in range(self.pool.K)])
        return per

    def record(self, model=None):
        per = self.excess(model)
        g0, lab = self.pool.g0, self.pool.labels
        self.log.append(dict(t=self.t, compute=self.compute, excess=float(g0 @ per),
                             by_type={c: float(g0[lab == c] @ per[lab == c] / g0[lab == c].sum()) for c in np.unique(lab)}))

    def train_step(self, q, extra=0.0, committed=None):
        js = self.rng.choice(self.pool.K, size=self.B, p=q)
        x = torch.as_tensor(self.pool.sample(js, self.rng))
        loss = sequence_ce(self.model, x).mean()
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.compute += self.B * (self.FWD + self.BWD) + extra
        self.t += 1
        if self.t % self.log_every == 0:
            self.record(committed)

    def precondition(self):
        """Adam's current diagonal preconditioner, flattened; ones before the first step."""
        out = []
        for p in self.model.parameters():
            st = self.opt.state.get(p, {})
            if "exp_avg_sq" in st:
                b2 = self.opt.param_groups[0]["betas"][1]
                vhat = st["exp_avg_sq"] / (1 - b2 ** int(st["step"]))
                out.append((1.0 / (vhat.sqrt() + self.opt.param_groups[0]["eps"])).reshape(-1))
            else:
                out.append(torch.ones(p.numel()))
        return torch.cat(out)

    def per_sequence_grads(self, x):
        params = {k: v.detach() for k, v in self.model.named_parameters()}
        buffers = {k: v for k, v in self.model.named_buffers()}

        def loss(p, xi):
            return sequence_ce(lambda z: functional_call(self.model, (p, buffers), (z,)), xi[None])[0]

        g = vmap(grad(loss), in_dims=(None, 0))(params, x)
        return torch.cat([g[k].reshape(x.shape[0], -1) for k in self.names], dim=1)

    def theta(self):
        return torch.cat([p.detach().reshape(-1) for p in self.model.parameters()])

    def run(self, scorer=None, refresh=10, warmup=10):
        q = self.pool.g0
        self.mass = []
        while self.compute < self.budget:
            extra = 0.0
            if scorer is not None and self.t >= warmup and self.t % refresh == 0:
                q, extra = scorer(self)
            self.mass.append({c: float(q[self.pool.labels == c].sum()) for c in np.unique(self.pool.labels)})
            self.train_step(q, extra)
        return self

    def measure(self, m0, m1, n_V, z):
        js = self.rng.choice(self.pool.K, size=n_V, p=self.pool.g0)
        x = torch.as_tensor(self.pool.sample(js, self.rng))
        with torch.no_grad():
            d = (sequence_ce(m0, x) - sequence_ce(m1, x)).numpy()
        m, se = d.mean(), d.std(ddof=1) / np.sqrt(n_V)
        return m - z * se, m, m + z * se, 2 * n_V * self.FWD

    def snapshot(self):
        return copy.deepcopy(self.model.state_dict()), copy.deepcopy(self.opt.state_dict())

    def restore(self, snap):
        self.model.load_state_dict(snap[0])
        self.opt.load_state_dict(snap[1])

    def frozen(self, snap):
        m = Transformer(self.pool.V, self.pool.L)
        m.load_state_dict(snap[0])
        return m

    def run_ledger(self, scorer, refresh=10, alpha=0.1, h=50, h_trial=25, n_V=256, delta=0.05, trials_per_measure=4, n_rates=3,
                   max_backoff=64, warmup=10):
        """Algorithm CSP with the same rules as Trainer.run_ledger."""
        g0 = self.pool.g0
        step_c = self.B * (self.FWD + self.BWD)
        c_meas = 2 * n_V * self.FWD
        c_trial_bar = h_trial * step_c + int(np.ceil(h_trial / refresh)) * scorer.refresh_cost(self) + c_meas
        L, rates, wait, backoff, b = 0.0, [], 0, 1, 0
        self.trials, self.mass = [], []

        def z_of(k):
            return norm.ppf(1 - delta / (k * (k + 1)))

        def prior_block():
            for _ in range(h):
                self.train_step(g0)
            return h * step_c

        for _ in range(warmup):
            self.train_step(g0)
        while self.compute < self.budget:
            if wait > 0 or L - (1 - alpha) * (c_trial_bar + c_meas) < 0:
                L += alpha * prior_block()
                wait -= 1
                continue
            snap0 = self.snapshot()
            c = prior_block()
            b += 1
            lo, m, hi, cv = self.measure(self.frozen(snap0), self.model, n_V, z_of(b))
            self.compute += cv
            L += alpha * c - (1 - alpha) * cv
            rates.append((m, (hi - m) / z_of(b), c))
            pooled = np.array(rates[-n_rates:])
            pi_ucb = float((pooled[:, 0].sum() + z_of(b) * np.sqrt(np.sum(pooled[:, 1] ** 2))) / pooled[:, 2].sum())
            if pi_ucb <= 0:
                wait = backoff
                continue
            for _ in range(trials_per_measure):
                if self.compute >= self.budget or L - (1 - alpha) * c_trial_bar < 0:
                    break
                snap0 = self.snapshot()
                committed = self.frozen(snap0)
                c0 = self.compute
                q = g0
                mix = {k: 0.0 for k in np.unique(self.pool.labels)}
                for s in range(h_trial):
                    extra = 0.0
                    if s % refresh == 0:
                        q, extra = scorer(self)
                    for k in mix:
                        mix[k] += q[self.pool.labels == k].sum() / h_trial
                    self.train_step(q, extra, committed)
                b += 1
                lo, m, hi, cv = self.measure(committed, self.model, n_V, z_of(b))
                self.compute += cv
                c = self.compute - c0
                keep = lo >= 0
                credit = lo / pi_ucb if keep else 0.0
                if not keep:
                    self.restore(snap0)
                L += credit - (1 - alpha) * c
                self.trials.append(dict(t=self.t, compute=self.compute, kept=bool(keep), lo=float(lo), mean=float(m), credit=float(credit),
                                        cost=float(c), mix={k: float(v) for k, v in mix.items()}))
                if not keep:
                    backoff = min(max_backoff, 2 * backoff)
                    wait = backoff
                    break
                backoff = 1
        return self


class MarkovCertified:
    """Certified reward for an Adam learner with diagonal curvature taken from Adam's second moments.

    r(x) = eta <grad R, P g_x> - eta^2/2 (<P g_x, H P g_x> + <P d, H P d>/(2B)), H = diag(v), P = (sqrt v + eps)^-1,
    with grad R split into the self part g0(x) <g1, P g2> and the other programs' part from a prior
    batch of sequences with the executions of x removed.
    """

    def __init__(self, beta=0.3, frac=0.25, prior_batch=16, smoothing=0.5, lcb=2.0):
        self.beta, self.frac, self.prior_batch, self.smoothing, self.lcb = beta, frac, prior_batch, smoothing, lcb
        self.scores = None

    def refresh_cost(self, R):
        m = max(2, int(round(self.frac * R.pool.K)))
        return (2 * m + self.prior_batch) * (R.FWD + R.BWD)

    def __call__(self, R):
        pool, K = R.pool, R.pool.K
        if self.scores is None:
            self.scores = LCBScores(K, self.smoothing, self.lcb)
        m = max(2, int(round(self.frac * K)))
        xs = np.sort(R.rng.choice(K, size=m, replace=False))
        jb = R.rng.choice(K, size=self.prior_batch, p=pool.g0)
        seqs = pool.sample(np.concatenate([xs, xs, jb]), R.rng)
        G = R.per_sequence_grads(torch.as_tensor(seqs))
        g1, g2, gb = G[:m], G[m:2 * m], G[2 * m:]
        P = R.precondition()
        vdiag = 1.0 / P ** 2
        PHP = P * P * vdiag
        own = torch.zeros(m, G.shape[1])
        for r, x in enumerate(xs):
            hit = jb == x
            if hit.any():
                own[r] = gb[torch.as_tensor(hit)].sum(0)
        others = (gb.sum(0)[None, :] - own) / self.prior_batch
        w = torch.as_tensor(pool.g0[xs], dtype=G.dtype)
        eta = R.lr
        value = eta * (0.5 * ((g1 + g2) * P * others).sum(1) + w * (g1 * P * g2).sum(1))
        d = g1 - g2
        curv = (g1 * PHP * g2).sum(1) + (d * PHP * d).sum(1) / (2 * R.B)
        est = (value - 0.5 * eta ** 2 * curv).numpy()
        score = self.scores.update(xs, est[None, :])
        return gibbs(pool.g0, score, self.beta), self.refresh_cost(R)


class MarkovPaper:
    """|<g_x, P (theta_{t/2} - theta_t)>| from one execution of every program."""

    def __init__(self, beta=0.3):
        self.beta = beta
        self.snap = []

    def refresh_cost(self, R):
        return R.pool.K * (R.FWD + R.BWD)

    def __call__(self, R):
        theta = R.theta()
        self.snap.append((R.t, theta))
        self.snap = [(t, th) for t, th in self.snap if t >= R.t // 2]
        v = R.precondition() * (self.snap[0][1] - theta)
        seqs = R.pool.sample(np.arange(R.pool.K), R.rng)
        G = R.per_sequence_grads(torch.as_tensor(seqs))
        r = (G @ v).abs().numpy()
        return gibbs(R.pool.g0, r, self.beta), self.refresh_cost(R)
