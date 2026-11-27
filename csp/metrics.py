import numpy as np


def smoothed(curve, window):
    """Trailing moving average of the excess over the last `window` units of compute."""
    c, e = map(np.asarray, curve)
    cs = np.concatenate([[0.0], np.cumsum(e)])
    lo = np.searchsorted(c, c - window, side="left")
    k = np.arange(len(c))
    return c, (cs[k + 1] - cs[lo]) / (k + 1 - lo)


def crossing(c, e, target):
    """First compute at which the excess reaches target, by linear interpolation; inf if never."""
    c, e = np.asarray(c), np.asarray(e)
    hit = np.flatnonzero(e <= target)
    if len(hit) == 0:
        return np.inf
    k = hit[0]
    if k == 0:
        return c[0]
    e0, e1 = e[k - 1], e[k]
    w = (e0 - target) / (e0 - e1) if e0 > e1 else 1.0
    return c[k - 1] + w * (c[k] - c[k - 1])


def targets(prior_curve, checkpoints, window):
    """Risk levels the smoothed prior curve has reached by each checkpoint (in compute)."""
    c, e = smoothed(prior_curve, window)
    run_min = np.minimum.accumulate(e)
    return [float(run_min[np.searchsorted(c, x, side="right") - 1]) for x in checkpoints]


def efficiency(prior_curve, curve, levels, window, budget):
    """rho = prior compute to each level / method compute to it, on smoothed curves.

    A method that never reaches a level within the budget gets the upper bound
    prior/budget, flagged as censored.  A level the prior meets at the start gives nan.
    """
    pc = smoothed(prior_curve, window)
    mc = smoothed(curve, window)
    out = []
    for lv in levels:
        a, b = crossing(*pc, lv), crossing(*mc, lv)
        if a <= 0:
            out.append((np.nan, False))
        else:
            out.append((a / budget, True) if np.isinf(b) else (a / b, False))
    return out


def risk_weighted(rhos, lam):
    rhos = np.asarray(rhos, float)
    rhos = rhos[~np.isnan(rhos)]
    return float(rhos.mean() - lam * np.maximum(0.0, 1.0 - rhos).mean())
