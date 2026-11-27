import numpy as np
import torch

from csp.markov import MarkovPool, MarkovRun, sequence_ce
from csp.parity import ParityPool
from csp.rewards import LCBScores


def test_parity_labels_are_products_of_masked_bits():
    pool = ParityPool(10, 4, 3, seed=0)
    gen = torch.Generator().manual_seed(0)
    js = np.arange(pool.K - 1).repeat(50)
    x, j, y = pool.sample(js, gen)
    for r in range(len(js)):
        bits = torch.nonzero(pool.mask[j[r]]).flatten()
        assert y[r].item() == x[r, bits].prod().item()
    _, _, y_noise = pool.sample(np.full(4000, pool.noise), gen)
    assert abs(y_noise.mean().item()) < 0.1


def test_markov_bayes_matches_a_known_chain():
    pool = MarkovPool(0, n_icl=4, n_chain=4, n_noise=4)
    rng = np.random.default_rng(1)
    j = pool.n_icl + 2
    g0 = np.zeros(pool.K)
    g0[j] = 1.0
    x = pool.sample(np.full(16, j), rng)
    P = pool.P[2]
    direct = -np.mean(np.log(P[x[:, :-1], x[:, 1:]]), axis=1)
    assert np.allclose(pool.bayes_ce(x, g0), direct)


def test_markov_bayes_beats_uniform_on_average():
    pool = MarkovPool(0, n_icl=8, n_chain=8, n_noise=8)
    x = pool.sample(np.arange(pool.K).repeat(8), np.random.default_rng(2))
    assert pool.bayes_ce(x).mean() < np.log(pool.V)


def test_per_sequence_gradients_match_autograd():
    torch.manual_seed(0)
    pool = MarkovPool(0, n_icl=2, n_chain=2, n_noise=2)
    R = MarkovRun(pool, 0, budget=1.0, eval_per_program=1)
    x = torch.as_tensor(pool.sample(np.arange(3), np.random.default_rng(3)))
    G = R.per_sequence_grads(x)
    for i in range(3):
        R.model.zero_grad()
        sequence_ce(R.model, x[i:i + 1]).sum().backward()
        ref = torch.cat([p.grad.reshape(-1) for p in R.model.parameters()])
        assert torch.allclose(G[i], ref, atol=1e-5)


def test_lcb_scores_pool_variance_for_programs_seen_once():
    s = LCBScores(4, smoothing=0.5, lcb=2.0)
    s.update(np.array([0, 1]), np.array([[1.0, 2.0], [3.0, 2.0]]))
    out = s.update(np.array([2]), np.array([[5.0]]))
    assert out[3] == 0.0
    assert np.isclose(out[0], 2.0 - 2.0 * np.sqrt(2.0 / 2.0))
    assert out[2] < 5.0
