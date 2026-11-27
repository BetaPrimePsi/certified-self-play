import numpy as np


class ResidualEnv:
    """Programs with Gaussian tape noise on residuals.

    Program x has residual rows r_x(theta) and tape scale s_x.  An execution with
    tape xi has loss 0.5 * ||r_x(theta) - s_x xi||^2.  Rows are linear,
    r = a . theta - y, or bilinear, r = theta_i theta_j - 1.
    """

    def __init__(self, p, g0, s, lin_rows, lin_A, lin_y, prod_rows, prod_i, prod_j, n_rows, prog_of_row, labels):
        self.p = p
        self.g0 = np.asarray(g0, float) / np.sum(g0)
        self.K = len(self.g0)
        self.s = np.asarray(s, float)
        self.lin_rows = np.asarray(lin_rows, int)
        self.lin_A = np.asarray(lin_A, float).reshape(len(self.lin_rows), p)
        self.lin_y = np.asarray(lin_y, float)
        self.prod_rows = np.asarray(prod_rows, int)
        self.prod_i = np.asarray(prod_i, int)
        self.prod_j = np.asarray(prod_j, int)
        self.M = n_rows
        self.prog_of_row = np.asarray(prog_of_row, int)
        self.rows_of = [np.flatnonzero(self.prog_of_row == x) for x in range(self.K)]
        self.m = np.array([len(r) for r in self.rows_of])
        self.labels = np.asarray(labels)
        self.row_weight = self.g0[self.prog_of_row]
        self.indicator = np.zeros((self.K, self.M))
        self.indicator[self.prog_of_row, np.arange(self.M)] = 1.0

    def residuals(self, th):
        r = np.empty(self.M)
        r[self.lin_rows] = self.lin_A @ th - self.lin_y
        r[self.prod_rows] = th[self.prod_i] * th[self.prod_j] - 1.0
        return r

    def jacobian(self, th):
        J = np.zeros((self.M, self.p))
        J[self.lin_rows] = self.lin_A
        k = np.arange(len(self.prod_rows))
        np.add.at(J, (self.prod_rows[k], self.prod_i), th[self.prod_j])
        np.add.at(J, (self.prod_rows[k], self.prod_j), th[self.prod_i])
        return J

    def state(self, th):
        r = self.residuals(th)
        J = self.jacobian(th)
        G = self.indicator @ (J * r[:, None])
        return r, J, G

    def excess(self, th):
        r = self.residuals(th)
        return 0.5 * float(np.sum(self.row_weight * r * r))

    def excess_by_label(self, th):
        r = self.residuals(th)
        per = np.zeros(self.K)
        np.add.at(per, self.prog_of_row, 0.5 * r * r)
        return {lab: float(np.sum(self.g0[self.labels == lab] * per[self.labels == lab])) for lab in np.unique(self.labels)}

    def prior_gradient(self, th):
        r, J, _ = self.state(th)
        return J.T @ (self.row_weight * r)

    def gn_curvature(self, th):
        J = self.jacobian(th)
        return J.T @ (self.row_weight[:, None] * J)

    def _expand_starts(self, idx):
        rows = np.concatenate([self.rows_of[x] for x in idx])
        starts = np.concatenate([[0], np.cumsum(self.m[idx])[:-1]])
        return rows, starts

    def exec_gradients(self, th, idx, rng, state=None):
        """Gradients of B executions: G[x] - J_x^T s_x xi, grouped by program."""
        r, J, G = state if state is not None else self.state(th)
        idx = np.asarray(idx, int)
        out = G[idx].copy()
        order = np.argsort(idx, kind="stable")
        xs, first, counts = np.unique(idx[order], return_index=True, return_counts=True)
        for x, f, n in zip(xs, first, counts):
            rows = self.rows_of[x]
            xi = rng.standard_normal((n, len(rows))) * self.s[x]
            out[order[f:f + n]] -= xi @ J[rows]
        return out

    def exec_losses(self, ths, idx, rng):
        idx = np.asarray(idx, int)
        rows, starts = self._expand_starts(idx)
        xi = rng.standard_normal(len(rows)) * self.s[self.prog_of_row[rows]]
        return [np.add.reduceat(0.5 * (self.residuals(th)[rows] - xi) ** 2, starts) for th in ths]

    def program_hessian(self, th, x):
        rows = self.rows_of[x]
        J = self.jacobian(th)[rows]
        H = J.T @ J
        r = self.residuals(th)
        for k, row in enumerate(self.prod_rows):
            if self.prog_of_row[row] == x:
                i, j = self.prod_i[k], self.prod_j[k]
                H[i, j] += r[row]
                H[j, i] += r[row]
        return H


class EnvBuilder:
    def __init__(self, p):
        self.p = p
        self.g0, self.s, self.labels = [], [], []
        self.lin_rows, self.lin_A, self.lin_y = [], [], []
        self.prod_rows, self.prod_i, self.prod_j = [], [], []
        self.prog_of_row = []

    def linear(self, A, y, s, mass, label):
        x = len(self.g0)
        A = np.atleast_2d(A)
        for a, yy in zip(A, np.atleast_1d(y)):
            self.lin_rows.append(len(self.prog_of_row))
            self.lin_A.append(a)
            self.lin_y.append(yy)
            self.prog_of_row.append(x)
        self.g0.append(mass); self.s.append(s); self.labels.append(label)
        return x

    def product(self, i, j, s, mass, label):
        x = len(self.g0)
        self.prod_rows.append(len(self.prog_of_row))
        self.prod_i.append(i); self.prod_j.append(j)
        self.prog_of_row.append(x)
        self.g0.append(mass); self.s.append(s); self.labels.append(label)
        return x

    def build(self):
        return ResidualEnv(self.p, self.g0, self.s, self.lin_rows, np.array(self.lin_A).reshape(-1, self.p),
                           self.lin_y, self.prod_rows, self.prod_i, self.prod_j, len(self.prog_of_row),
                           self.prog_of_row, self.labels)


def two_program(p, s, alpha, lam=1.0):
    b = EnvBuilder(1 + p)
    a = np.zeros(1 + p); a[0] = np.sqrt(lam)
    b.linear(a, np.sqrt(lam), 0.0, alpha, "structure")
    A = np.zeros((p, 1 + p)); A[:, 1:] = np.eye(p)
    b.linear(A, np.zeros(p), s, 1 - alpha, "noise")
    return b.build()


def multi_program(rng, mass, p_s=16, k_s=48, rows_s=4, k_m=48, p_n=32, k_n=8, s_noise=1.0, s_base=0.1,
                  n_stone=0, mass_stone=0.0, mass_target=0.0):
    """Structure, memorization and noise programs, optionally with stepping stones.

    mass = (structure, memorization, noise); each family's mass is split evenly.
    A stepping stone a_i has residual theta_a - 1; its target b_i has theta_a theta_b - 1.
    """
    p = p_s + k_m + p_n + 2 * n_stone
    b = EnvBuilder(p)
    theta_s = rng.standard_normal(p_s)
    for _ in range(k_s):
        A = np.zeros((rows_s, p))
        A[:, :p_s] = rng.standard_normal((rows_s, p_s)) / np.sqrt(p_s)
        A[:, :p_s] *= rng.uniform(0.3, 1.0, size=(rows_s, 1))
        b.linear(A, A[:, :p_s] @ theta_s, s_base, mass[0] / k_s, "structure")
    for i in range(k_m):
        a = np.zeros(p); c = rng.uniform(0.3, 1.0); a[p_s + i] = c
        b.linear(a, c * rng.uniform(-1, 1), s_base, mass[1] / k_m, "memorization")
    for _ in range(k_n):
        A = np.zeros((p_n, p)); A[:, p_s + k_m:p_s + k_m + p_n] = np.eye(p_n)
        b.linear(A, np.zeros(p_n), s_noise, mass[2] / k_n, "noise")
    off = p_s + k_m + p_n
    for i in range(n_stone):
        a = np.zeros(p); a[off + 2 * i] = 1.0
        b.linear(a, 1.0, s_base, mass_stone / n_stone, "stone")
        b.product(off + 2 * i, off + 2 * i + 1, s_base, mass_target / n_stone, "target")
    return b.build()
