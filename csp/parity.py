import numpy as np
import torch

from .rewards import LCBScores, gibbs


class ParityPool:
    """Sparse parities on n bits: a staircase of prefixes of a hidden set S, distractors, label noise.

    Program j outputs y = prod_{i in S_j} x_i on a uniform input x in {-1, 1}^n.  The staircase
    members are the prefixes S[:1], ..., S[:k-1]; the target is S itself; distractors are other
    k-subsets; the noise program outputs a uniform sign independent of x.
    """

    def __init__(self, n, k, n_distractors, seed, staircase=True, mass_stair=None):
        rng = np.random.default_rng(seed)
        S = rng.permutation(n)[:k]
        sets = [S[:j] for j in range(1, k)] if staircase else []
        self.stair = list(range(len(sets)))
        sets.append(S)
        self.target = len(sets) - 1
        for _ in range(n_distractors):
            sets.append(rng.permutation(n)[:k])
        self.distractors = list(range(self.target + 1, len(sets)))
        self.noise = len(sets)
        self.K = len(sets) + 1
        self.n, self.k = n, k
        self.mask = torch.zeros(self.K, n)
        for j, s in enumerate(sets):
            self.mask[j, torch.as_tensor(s)] = 1.0
        g0 = np.ones(self.K)
        if staircase and mass_stair is not None:
            g0[self.stair] = mass_stair / len(self.stair) * (self.K - len(self.stair)) / (1 - mass_stair)
        self.g0 = g0 / g0.sum()
        self.labels = np.array(["stair"] * len(self.stair) + ["target"] + ["distractor"] * n_distractors + ["noise"])

    def sample(self, js, gen):
        js = torch.as_tensor(js)
        x = torch.randint(0, 2, (len(js), self.n), generator=gen).float() * 2 - 1
        m = self.mask[js]
        y = torch.where(m > 0, x, torch.ones_like(x)).prod(1)
        coin = torch.randint(0, 2, (len(js),), generator=gen).float() * 2 - 1
        y = torch.where(js == self.noise, coin, y)
        return x, js, y


class SharedNet(torch.nn.Module):
    """One shared ReLU layer with a linear head per program."""

    def __init__(self, n, K, width, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.W = torch.nn.Linear(n, width)
        self.H = torch.nn.Parameter(torch.zeros(K, width))
        self.width = width

    def forward(self, x, js):
        return (torch.relu(self.W(x)) * self.H[js]).sum(1) / self.width ** 0.5


class ParityRun:
    """SGD on executions drawn from a generator, with compute in example-forward units."""

    FWD, BWD = 1.0, 2.0

    def __init__(self, pool, seed, budget, width=256, lr=0.5, B=64, eval_every=50, n_test=2000):
        self.pool, self.budget, self.lr, self.B = pool, budget, lr, B
        self.net = SharedNet(pool.n, pool.K, width, seed)
        self.params = list(self.net.parameters())
        self.gen = torch.Generator().manual_seed(seed + 1)
        self.rng = np.random.default_rng(seed + 2)
        self.compute, self.t = 0.0, 0
        self.eval_every = eval_every
        self.test = pool.sample(np.repeat(np.arange(pool.K), n_test // pool.K), torch.Generator().manual_seed(10_000 + seed))
        self.log = []

    def grad(self, js, gen=None):
        x, js, y = self.pool.sample(js, self.gen if gen is None else gen)
        loss = 0.5 * ((self.net(x, js) - y) ** 2).mean()
        g = torch.autograd.grad(loss, self.params)
        return torch.cat([t.reshape(-1) for t in g])

    def apply(self, g):
        with torch.no_grad():
            off = 0
            for p in self.params:
                p -= self.lr * g[off:off + p.numel()].view_as(p)
                off += p.numel()

    def evaluate(self):
        """Per-program sign accuracy and excess squared loss over the Bayes predictor on the test set.

        The Bayes predictor outputs the label of a parity and 0 for the noise program, whose Bayes loss is 1/2.
        """
        x, js, y = self.test
        with torch.no_grad():
            out = self.net(x, js)
        right = (torch.sign(out) == y).float()
        bayes = torch.where(js == self.pool.noise, out.new_tensor(0.0), y)
        excess = 0.5 * (out - bayes) ** 2
        acc = np.array([right[js == j].mean().item() for j in range(self.pool.K)])
        exc = np.array([excess[js == j].mean().item() for j in range(self.pool.K)])
        return acc, exc

    def accuracy(self):
        return self.evaluate()[0]

    def step(self, q, extra):
        js = self.rng.choice(self.pool.K, size=self.B, p=q)
        self.apply(self.grad(js))
        self.compute += self.B * (self.FWD + self.BWD) + extra
        self.t += 1
        if self.t % self.eval_every == 0:
            acc, exc = self.evaluate()
            self.log.append(dict(t=self.t, compute=self.compute, acc=acc.tolist(), excess=float(self.pool.g0 @ exc),
                                 excess_by_program=exc.tolist(), q=q.tolist()))

    def run(self, scorer=None, refresh=10, probe=None, probe_every=100):
        """Train until the budget is spent.  probe(self), if given, is recorded every probe_every steps
        and is not charged."""
        q = self.pool.g0
        self.probes = []
        while self.compute < self.budget:
            extra = 0.0
            if scorer is not None and self.t % refresh == 0:
                q, extra = scorer(self)
            self.step(q, extra)
            if probe is not None and self.t % probe_every == 0:
                self.probes.append((self.t, probe(self)))
        return self


class CertifiedScorer:
    """First-order certificate eta <grad R, g_x> from split executions, scored on a subsample of the pool.

    Each scored program gets two independent minibatches of n_e executions.  The part of grad R from
    the other scored programs is weighted by (K - 1)/(m - 1), which makes it unbiased over the
    subsample; the self part is g0(x) <g1, g2>.  Scores are smoothed and lowered by lcb standard
    errors through LCBScores.
    """

    def __init__(self, beta=0.3, n_e=16, frac=1 / 3, smoothing=0.5, lcb=2.0):
        self.beta, self.n_e, self.frac, self.smoothing, self.lcb = beta, n_e, frac, smoothing, lcb
        self.scores = None
        self.history = []

    def __call__(self, R):
        pool, K = R.pool, R.pool.K
        if self.scores is None:
            self.scores = LCBScores(K, self.smoothing, self.lcb)
        m = max(2, int(round(self.frac * K)))
        xs = np.sort(R.rng.choice(K, size=m, replace=False))
        g1 = torch.stack([R.grad(np.full(self.n_e, x)) for x in xs])
        g2 = torch.stack([R.grad(np.full(self.n_e, x)) for x in xs])
        mean = 0.5 * (g1 + g2)
        w = torch.as_tensor(pool.g0[xs], dtype=mean.dtype)
        total = (w[:, None] * mean).sum(0)
        others = mean @ total - w * (mean * mean).sum(1)
        est = R.lr * ((K - 1) / (m - 1) * others + w * (g1 * g2).sum(1))
        score = self.scores.update(xs, est.numpy()[None, :])
        self.history.append((R.t, self.scores.avg.copy()))
        cost = 2 * m * self.n_e * (R.FWD + R.BWD)
        return gibbs(pool.g0, score, self.beta), cost


class PaperScorer:
    """|<g_x, theta_{t/2} - theta_t>| from one minibatch execution of every program."""

    def __init__(self, beta=0.3, n_e=16):
        self.beta, self.n_e = beta, n_e
        self.snap = []

    def __call__(self, R):
        theta = torch.cat([p.detach().reshape(-1) for p in R.params])
        self.snap.append((R.t, theta.clone()))
        self.snap = [(t, th) for t, th in self.snap if t >= R.t // 2]
        v = self.snap[0][1] - theta
        g = torch.stack([R.grad(np.full(self.n_e, x)) for x in range(R.pool.K)])
        r = (g @ v).abs().numpy()
        cost = R.pool.K * self.n_e * (R.FWD + R.BWD)
        return gibbs(R.pool.g0, r, self.beta), cost


class CurriculumScorer:
    """Reference schedule that uses the labels: all mass on the first staircase member not yet
    learned to the threshold, then on the target.  It is free and not a zero-data method."""

    def __init__(self, threshold=0.95):
        self.threshold = threshold

    def __call__(self, R):
        pool = R.pool
        acc = R.accuracy()
        order = pool.stair + [pool.target]
        j = next((j for j in order if acc[j] < self.threshold), pool.target)
        q = np.zeros(pool.K)
        q[j] = 1.0
        return q, 0.0
