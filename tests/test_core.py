import numpy as np

from csp.env import multi_program, two_program
from csp.rewards import certified_reward, exact_certificate, gibbs
from csp.run import Trainer, Proposal
from csp.cost import CostModel


def linear_env(seed=0):
    return multi_program(np.random.default_rng(seed), (0.4, 0.3, 0.3), p_s=6, k_s=8, k_m=6, p_n=4, k_n=2)


def test_one_step_formula_is_exact_for_quadratic_risk():
    env = linear_env()
    rng = np.random.default_rng(1)
    th = rng.standard_normal(env.p) * 0.3
    eta, B = 0.1, 4
    q = gibbs(env.g0, rng.standard_normal(env.K), 1.0)
    r, J, G = env.state(th)
    H = env.gn_curvature(th)
    gR = env.prior_gradient(th)
    m = q @ G
    tr = np.array([env.s[x] ** 2 * np.trace(J[env.rows_of[x]] @ H @ J[env.rows_of[x]].T) for x in range(env.K)])
    second = q @ (np.sum((G @ H) * G, axis=1) + tr)
    predicted = env.excess(th) - eta * gR @ m + 0.5 * eta ** 2 * ((1 - 1 / B) * m @ H @ m + second / B)
    sims = []
    for _ in range(4000):
        ids = rng.choice(env.K, size=B, p=q)
        sims.append(env.excess(th - eta * env.exec_gradients(th, ids, rng).mean(0)))
    sims = np.array(sims)
    assert abs(sims.mean() - predicted) < 4 * sims.std() / np.sqrt(len(sims))


def test_certificate_estimate_is_unbiased():
    env = linear_env(2)
    rng = np.random.default_rng(3)
    th = rng.standard_normal(env.p) * 0.3
    eta, B = 0.1, 8
    est = certified_reward(env, th, rng, eta, B, "exact", prior_batch=16, replicates=6000)
    exact = exact_certificate(env, th, eta, B)
    se = est.std(0) / np.sqrt(est.shape[0])
    assert np.all(np.abs(est.mean(0) - exact) < 5 * se + 1e-12)


def test_certificate_is_a_lower_bound_on_progress():
    env = linear_env(4)
    rng = np.random.default_rng(5)
    th = rng.standard_normal(env.p) * 0.3
    eta, B = 0.1, 4
    q = gibbs(env.g0, rng.standard_normal(env.K), 1.0)
    cert = q @ exact_certificate(env, th, eta, B)
    sims = [env.excess(th) - env.excess(th - eta * env.exec_gradients(th, rng.choice(env.K, size=B, p=q), rng).mean(0)) for _ in range(4000)]
    assert np.mean(sims) >= cert - 4 * np.std(sims) / np.sqrt(len(sims))


def test_ledger_never_negative():
    env = linear_env(6)
    cm = CostModel()
    T = Trainer(env, 7, cm.learner_step(48) * 1500).run_ledger(Proposal("paper", 0.1, 48, 0.3, cm), 8, alpha=0.2, h=20)
    assert T.info["ledger"][:, 1].min() >= -1e-9


def test_two_program_layout():
    env = two_program(8, 1.0, 0.1)
    assert env.K == 2 and env.p == 9
    assert np.isclose(env.excess(np.zeros(env.p)), 0.5 * 0.1)
