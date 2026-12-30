"""Leave-one-chromosome-out diagnostics under a homogeneous Gaussian RSS model."""
import numpy as np
import pandas as pd


def moments(t, r, df, information=None):
    """Additive block statistics for LD-adjusted second and fourth moments."""
    if information is None:
        z2 = (df+1)*np.square(t)/(df+np.square(t))
        rr = np.square(r)
    else:
        # z_i has signal sum_j r_ij sqrt(I_j) beta_j. The common
        # reference n cancels when recovering q and the variance budget.
        z2 = np.square(t)
        rr = np.square(r)*(np.asarray(information)/(df+2))
    l2 = rr.sum(axis=1)
    return np.array([len(t), l2.sum(), l2@l2, (rr*rr).sum(),
                     (z2-1).sum(), (z2*z2-6*z2+3).sum()/3])


def solve_moments(stats, n):
    """Return variance budget and fourth cumulant / 3 in score units."""
    m, l2, l22, l4, s2, s4 = stats
    a = s2/l2
    # Scale to an average per-marker variance. Use the full marker count
    # only when reporting the total budget.
    return np.array([a/n, (s4-a*a*l22)/l4])


def cross_fit(by_chrom, df, *, fourth_ratio=1.):
    """Fit only on other chromosomes. Require stable interior estimates."""
    if not np.isfinite(fourth_ratio) or fourth_ratio < 1:
        raise ValueError('fourth moment factor must be finite and at least one')
    if len(by_chrom) < 4 or not np.isfinite(df) or df < 1:
        raise ValueError('need at least four chromosomes and common df')
    x = np.array(list(by_chrom.values()), dtype=float)
    if (x.shape != (len(by_chrom), 6) or not np.isfinite(x).all()
            or (x[:, :4] <= 0).any()):
        raise ValueError('invalid chromosome statistics')
    m, n = x[:, 0].sum(), df+2
    rows = []
    for i, chrom in enumerate(by_chrom):
        train = np.delete(x, i, axis=0)
        total = train.sum(axis=0)
        v, b = solve_moments(total, n)
        # Chromosome jackknife, recomputed without the target in every fold.
        jk = np.array([solve_moments(total-row, n) for row in train])
        se_v, se_b = jk.std(axis=0)*np.sqrt(len(jk)-1)
        ok = (3*se_v < v < 1/m and b > 3*se_b and (jk > 0).all()
              and (jk[:, 0]*m < 1).all())
        fraction = (n*v)**2 / ((n*v)**2+b) if ok else np.nan
        # Mixtures have b = (nv)^2 * (fourth_ratio / q - 1).
        # Keep all the original signal checks and require an interior
        # fraction on the training sample and all jackknife deletions.
        extra = {}
        if fourth_ratio > 1:
            delta = fourth_ratio-1
            ok = (ok and b > delta*(n*v)**2 and
                  (jk[:, 1] > delta*(n*jk[:, 0])**2).all())
            extra = dict(effective_fraction=fraction, fourth_ratio=fourth_ratio)
            fraction = fraction*fourth_ratio if ok else np.nan
        rows.append(dict(chrom=chrom, status='estimated' if ok else 'unresolved',
                         budget=m*v, budget_se=m*se_v, cumulant_scale=b,
                         cumulant_se=se_b, fraction=fraction, **extra))
    return pd.DataFrame(rows).set_index('chrom')
