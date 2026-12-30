"""Uncapped RSS spike-and-slab inference conditional on external architecture inputs."""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scripts.diffuse_move import refresh
from scripts.diffuse_mixture import Components, fourth_moment_ratio
from scripts.diffuse_moments import moments, cross_fit


def inclusion_prior(odds, fraction):
    """Keep the fitted log-odds contrasts, adjusting one genome-wide intercept."""
    x = np.asarray(odds, dtype=float)
    if (x.ndim != 1 or not x.size or not 0 < fraction < 1
            or not np.isfinite(x).all() or x.min() <= 0):
        raise ValueError('expected positive finite relative odds and fraction in (0,1)')
    return _intercept(np.log(x), fraction)


def _intercept(logw, fraction, inverse=None):
    if not 0 < fraction < 1:
        raise ValueError('expected fraction in (0,1)')
    target = np.log(fraction) - np.log1p(-fraction)
    lo, hi = target - logw.max(), target - logw.min()
    if lo == hi:
        return np.full(logw.shape if inverse is None else inverse.shape, fraction)
    for _ in range(58):
        mid = .5 * (lo + hi)
        probs = np.exp(-np.logaddexp(0., -mid - logw))
        # Expand before reducing. A weighted sum of unique values can
        # round differently near the final bisection steps.
        if inverse is not None:
            probs = probs[inverse]
        if probs.mean() < fraction:
            lo = mid
        else:
            hi = mid
    if probs.min() <= 0 or probs.max() >= 1:
        raise ValueError('odds exceed supported numerical range')
    return probs


def check_ld(ld):
    r = np.asarray(ld, dtype=float)
    if (r.ndim != 2 or len(r) == 0 or len(r) != r.shape[1]
            or not np.isfinite(r).all() or np.max(np.abs(r)) > 1 + 1e-7
            or not np.allclose(r, r.T, atol=1e-7, rtol=0)
            or not np.allclose(np.diag(r), 1., atol=1e-7, rtol=0)):
        raise ValueError('LD must be a finite correlation matrix')
    r = .5*(r+r.T)
    np.fill_diagonal(r, 1.)
    np.linalg.cholesky(r + np.eye(len(r))*1e-6)
    return r


def _relocate(u, residual, r, base, k, rng, components=None):
    """Refresh one uniformly chosen active effect per nonempty block.

    Augment the state with one marked active index. Given the remaining
    active effects the number K is fixed, so the marking probability 1/K
    cancels. The location distribution includes the old location, and
    integrates out the marked coefficient. Single-site sweeps change K.
    """
    block, active = np.nonzero(u)
    if not block.size:
        return
    rows, first, counts = np.unique(block, return_index=True, return_counts=True)
    old = active[first + rng.integers(counts)]
    residual[rows] += u[rows, old, None] * r[rows, old]
    u[rows, old] = 0.
    partial = residual[rows]
    occupied = u[rows] != 0
    if components is None:
        weights = base[rows] + .5*k[rows]*partial**2
        weights[occupied] = -np.inf
    else:
        # Forget labels before this final move. Conditioning on the old
        # labels would rarely allow a wide effect to move to a close proxy.
        # Each candidate location contributes two integrated likelihoods.
        weights = components.location_weights(rows, partial, occupied)
    weights -= weights.max(axis=1, keepdims=True)
    cdf = np.cumsum(np.exp(weights), axis=1)
    cdf /= cdf[:, -1:]
    new = (cdf <= rng.random((len(rows), 1))).sum(axis=1)
    if components is None:
        var = k[rows, new]
    else:
        label, new = np.divmod(new, u.shape[1])
        wide, narrow = components.k
        var = np.where(label == 0, wide[rows, new], narrow[rows, new])
    effect = var*residual[rows, new]+np.sqrt(var)*rng.normal(size=len(rows))
    u[rows, new] = effect
    residual[rows] -= effect[:, None]*r[rows, new]


def _python_sweep(order, u, residual, r, base, k, p_sum, b_sum, rng, collect):
    """Apply the single-site conditionals in order, updating the residual immediately."""
    for j in order:
        x = residual[:, j] + u[:, j]
        mu = k[:, j]*x
        logit = base[:, j]+.5*x*mu
        p = np.exp(-np.logaddexp(0., -logit))
        if collect:
            p_sum[:, j] += p
            b_sum[:, j] += p*mu
        # Most sites have no coefficient before or after the draw.
        # Keep the uniform stream and only draw normals for active rows.
        old = u[:, j]
        active = (rng.random(len(u)) < p).nonzero()[0]
        if not active.size:
            changed = old.nonzero()[0]
            if changed.size:
                residual[changed] += r[changed, j]*old[changed, None]
                old[changed] = 0.
            continue
        new = np.zeros(len(u))
        new[active] = mu[active]+np.sqrt(k[active, j])*rng.normal(size=active.size)
        delta = new-old
        changed = delta.nonzero()[0]
        if changed.size:
            residual[changed] -= r[changed, j]*delta[changed, None]
        old[:] = new


def _sweep_backend():
    name = os.environ.get('BEATRICE_SWEEP', 'python')
    if name == 'python':
        return _python_sweep
    if name == 'cython':
        try:
            from scripts._sweep import sweep_sites
        except ImportError as e:
            raise ImportError('Build the optional sampler with '
                              'python build_sweep.py build_ext --inplace') from e
        return sweep_sites
    raise ValueError('BEATRICE_SWEEP must be python or cython')


def fit_batch(t, ld, prior, df, slab, *, seed, chains=4, burn=60, draws=120, information=None,
              mixture=None):
    """Run independent chains over disjoint LD blocks in parallel.

    t and prior have shape (blocks, markers), with prior=0 only for zero
    padded entries. LD shape (blocks, markers, markers). slab is effect
    variance on standardized residual genotypes. df is one value per block.
    With information, t holds Gaussian score statistics, LD is the
    normalized information matrix and information holds its raw diagonal.
    Optional mixture=(wide_probability, variance_ratio) preserves slab
    as the mean effect variance conditional on inclusion.
    """
    t, prior = np.asarray(t, float), np.asarray(prior, float)
    df, ld = np.asarray(df, float), np.asarray(ld)
    slab = np.asarray(slab, float)
    if (t.ndim != 2 or not t.size or t.shape != prior.shape
            or ld.shape != (*t.shape, t.shape[1]) or df.shape != (len(t),)
            or not np.isfinite(df).all() or (df < 1).any() or (df != np.floor(df)).any()
            or not np.isfinite(t).all() or not np.isfinite(prior).all()
            or (prior < 0).any() or (prior >= 1).any() or (prior.sum(1) <= 0).any()
            or slab.shape not in ((), df.shape) or not np.isfinite(slab).all()
            or (slab <= 0).any() or chains < 2 or burn < 0 or draws < 2):
        raise ValueError('invalid inputs or chain settings')
    # The sampler uses rows to update all correlated residuals after a draw.
    # Allocate only one copy of LD, so callers can share read-only mappings.
    r = np.zeros_like(ld, dtype=float)
    for i in range(len(t)):
        keep = prior[i] > 0
        if np.any(t[i, ~keep] != 0):
            raise ValueError('nonzero statistic in a padding position')
        r[i][np.ix_(keep, keep)] = check_ld(ld[i][np.ix_(keep, keep)])
    slab = slab.reshape(-1, 1)
    n = (df+2)[:, None]
    if information is None:
        z = np.sqrt(n-1)*t/np.hypot(np.sqrt(n-2), t)
        n = np.broadcast_to(n, z.shape)
    else:
        z = t
        n = np.asarray(information, float)
        if n.shape != z.shape or not np.isfinite(n).all() or (n <= 0).any():
            raise ValueError('expected positive per-marker information')
    # In score space u=sqrt(n)*beta. Conditional sampling variance of u
    # given inclusion is k. Its conditional mean is k times the partial z.
    k = n*slab/(1+n*slab)
    with np.errstate(divide='ignore'):
        odds = np.log(prior)-np.log1p(-prior)
        base = odds-.5*np.log1p(n*slab)
    fourth_moment_ratio(mixture)
    components = (Components(mixture, n*slab, odds)
                  if mixture is not None and mixture[1] != 1 else None)
    pip, mean = np.zeros_like(z), np.zeros_like(z)
    low, high = np.ones_like(z), np.zeros_like(z)
    sweep_sites = _sweep_backend()
    for stream in np.random.SeedSequence(seed).spawn(chains):
        rng = np.random.default_rng(stream)
        u, residual = np.zeros_like(z), z.copy()
        p_sum, b_sum = np.zeros_like(z), np.zeros_like(z)
        for sweep in range(burn+draws):
            if components is not None:
                # The site sweep and joint refresh condition on labels.
                # Relocation marginalises them before the next redraw.
                base, k = components.draw(u, rng)
            sweep_sites(rng.permutation(t.shape[1]), u, residual, r, base, k, p_sum, b_sum,
                        rng, sweep >= burn)
            if sweep % 2:
                refresh(u, residual, r, z, base, k, rng)
            else:
                _relocate(u, residual, r, base, k, rng, components)
        avg = p_sum/draws
        low = np.minimum(low, avg)
        high = np.maximum(high, avg)
        pip += avg/chains
        mean += b_sum/(np.sqrt(n)*draws*chains)
    if not np.isfinite(mean).all() or not np.isfinite(pip).all():
        raise ArithmeticError('invalid posterior')
    return pip, mean, high-low


def read_ld(row, m):
    ld = (np.load(row.LD, allow_pickle=False) if row.LD.endswith('.npy')
          else np.loadtxt(row.LD, ndmin=2))
    if ld.shape != (m, m):
        raise ValueError('LD dimension does not match marker order')
    return ld


def fitted_priors(estimates, odds, chrom, *, fold_odds=False):
    """Use global centring for external odds, fold-local centring for cross-fits."""
    prior = np.zeros(len(odds))
    if not estimates.status.eq('estimated').all():
        raise ValueError('unresolved architecture, see chromosome diagnostics')
    weights = np.asarray(odds, dtype=float)
    if (weights.ndim != 1 or not weights.size or not np.isfinite(weights).all()
            or weights.min() <= 0):
        raise ValueError('expected positive finite relative odds')
    if fold_odds:
        # The weights for other chromosomes may have been learned from the
        # target statistics. Never include those weights in its intercept.
        chrom = np.asarray(chrom)
        if (chrom.shape != weights.shape or not estimates.index.is_unique or
                set(chrom) != set(estimates.index)):
            raise ValueError('one estimate per chromosome required')
        for key, rate in estimates.fraction.items():
            keep = chrom == key
            prior[keep] = inclusion_prior(weights[keep], rate)
        return prior
    # Binary annotations often yield many copies of the same odds.
    # Factor once across chromosomes and retain the original reduction order.
    logw, inverse = np.log(weights), None
    if np.unique(logw[:1024]).size <= len(logw[:1024]) // 2:
        levels, index = np.unique(logw, return_inverse=True)
        if len(levels) <= len(logw) // 2:
            logw, inverse = levels, index.reshape(-1)
    for key, estimate in estimates.iterrows():
        keep = chrom == key
        prior[keep] = _intercept(logw, estimate.fraction, inverse)[keep]
    if (prior == 0).any():
        raise ValueError('missing chromosome estimate')
    return prior


def run(path, fraction, budget, seed, chains=4, burn=60, draws=120, batch=64,
        estimate=None, *, fold_odds=False, mixture=None):
    """Use the genome_pairs manifest with flat or exported functional odds."""
    factor = fourth_moment_ratio(mixture)
    df = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)
    cols = 'z LD annot target N chrom df'.split()
    score_mode = 'information' in df
    if score_mode:
        cols.append('information')
    if (list(df) not in (cols, cols+['odds']) or df.empty or (df == '').any().any()
            or batch < 1):
        raise ValueError('invalid manifest, variance budget or batch size')
    if fold_odds and ('odds' not in df or df.chrom.nunique() < 2):
        raise ValueError('fold odds require odds files and multiple chromosomes')
    if estimate is None:
        if fraction is None or budget is None or not 0 < budget < 1:
            raise ValueError('supply both fraction and budget or use estimate')
    elif fraction is not None or budget is not None or df.df.nunique() != 1:
        raise ValueError('estimation requires common df and no fixed architecture')
    seen, targets, data, info = set(), set(), [], {}
    for row in df.itertuples(index=False):
        dest = Path(row.target).resolve()
        if dest in targets or (dest.exists() and any(dest.iterdir())):
            raise ValueError('duplicate or nonempty target')
        targets.add(dest)
        z = pd.read_csv(row.z, sep=r'\s+', header=None, dtype={0: str}, keep_default_na=False)
        a = pd.read_csv(row.annot, sep=r'\s+', header=None, dtype={0: str}, keep_default_na=False)
        if (z.shape[1] != 2 or a.shape[1] < 2 or not a[0].equals(z[0])
                or not z[0].is_unique or seen.intersection(z[0])
                or not 1 <= int(row.df) <= int(row.N)-2):
            raise ValueError('duplicate or misaligned markers or incompatible df')
        seen.update(z[0])
        if score_mode:
            values = pd.read_csv(row.information, sep='\t', dtype={'variant_names': str},
                                 keep_default_na=False)
            if (list(values) != ['variant_names', 'information']
                    or not values.variant_names.equals(z[0])):
                raise ValueError('misaligned information')
            v = values.information.to_numpy(float)
            if not np.isfinite(v).all() or (v <= 0).any():
                raise ValueError('invalid information')
            info[row.target] = v
        odds = np.ones(len(z))
        if 'odds' in df:
            weight = pd.read_csv(row.odds, sep='\t', dtype={'variant_names': str},
                                 keep_default_na=False)
            if (list(weight) != ['variant_names', 'odds']
                    or not weight.variant_names.equals(z[0])):
                raise ValueError('invalid or misaligned functional odds')
            odds = weight.odds.to_numpy(float)
        data.append((row, z, odds))
    odds = np.concatenate([d[2] for d in data])
    if estimate is None:
        if fold_odds:
            chrom = np.repeat(df.chrom.to_numpy(), [len(d[1]) for d in data])
            fixed = pd.DataFrame(dict(status='estimated', fraction=fraction),
                                 index=df.chrom.unique())
            prior = fitted_priors(fixed, odds, chrom, fold_odds=True)
        else:
            prior = inclusion_prior(odds, fraction)
        params = {c: (fraction, budget) for c in df.chrom}
    else:
        by_chrom = {}
        for row, z, _ in data:
            ld = check_ld(read_ld(row, len(z)))
            block = moments(z[1].to_numpy(float), ld, int(row.df), info.get(row.target))
            by_chrom[row.chrom] = by_chrom.get(row.chrom, 0) + block
        estimates = cross_fit(by_chrom, int(df.df.iloc[0]), fourth_ratio=factor)
        if mixture is not None:
            estimates['wide_probability'], estimates['variance_ratio'] = mixture
        estimates.to_csv(estimate, mode='x')
        chrom = np.repeat(df.chrom.to_numpy(), [len(d[1]) for d in data])
        prior = fitted_priors(estimates, odds, chrom, fold_odds=fold_odds)
        params = {c: (e.fraction, e.budget) for c, e in estimates.iterrows()}
    outputs, offset = [], 0
    seeds = np.random.SeedSequence(seed).spawn((len(data)+batch-1)//batch)
    for first, stream in zip(range(0, len(data), batch), seeds):
        part = data[first:first+batch]
        width = max(len(d[1]) for d in part)
        t = np.zeros((len(part), width))
        diagonal = np.ones_like(t) if score_mode else None
        r, prob = np.zeros((*t.shape, width)), np.zeros_like(t)
        for j, (row, z, _) in enumerate(part):
            m = len(z)
            t[j, :m], r[j, :m, :m] = z[1], read_ld(row, m)
            if score_mode:
                diagonal[j, :m] = info[row.target]
            prob[j, :m] = prior[offset:offset+m]
            offset += m
        settings = [params[row.chrom] for row, _, _ in part]
        slab = np.array([v/(q*len(odds)) for q, v in settings])
        p, b, spread = fit_batch(t, r, prob, [int(d[0].df) for d in part], slab,
                                 seed=stream.generate_state(4), chains=chains, burn=burn,
                                 draws=draws, information=diagonal, mixture=mixture)
        for j, (row, z, _) in enumerate(part):
            m = len(z)
            frame = pd.DataFrame(dict(variant_names=z[0], prior=prob[j, :m], pip=p[j, :m],
                                      beta_std=b[j, :m], chain_range=spread[j, :m]))
            outputs.append((Path(row.target), frame, *settings[j], slab[j]))
    for dest, frame, fraction, budget, slab in outputs:
        dest.mkdir(parents=True, exist_ok=True)
        frame.to_csv(dest/'diffuse.csv', index=False)
        pd.DataFrame([dict(fraction=fraction, variance_budget=budget, slab=slab, seed=seed,
                           chains=chains, burn=burn, draws=draws, batch=batch,
                           score_information=score_mode, prior_mass=frame.prior.sum(), posterior_mass=frame.pip.sum(),
                           max_chain_range=frame.chain_range.max(),
                           **(dict(wide_probability=mixture[0], variance_ratio=mixture[1])
                              if mixture is not None else {}),
                           **({'odds_scope': 'chromosome'} if fold_odds else {}))]).to_csv(
                               dest/'diffuse_settings.csv', index=False)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--manifest', required=True)
    cli.add_argument('--fraction', type=float)
    cli.add_argument('--budget', type=float)
    cli.add_argument('--estimate', metavar='DIAGNOSTICS_CSV')
    cli.add_argument('--fold-odds', action='store_true',
                     help='centre cross-fitted relative odds within each target chromosome')
    cli.add_argument('--mixture', nargs=2, type=float, metavar=('P_WIDE', 'VAR_RATIO'),
                     help='experimental fixed two-scale alternative for nonzero effects')
    cli.add_argument('--seed', required=True, type=int)
    for name, default in [('chains', 4), ('burn', 60), ('draws', 120), ('batch', 64)]:
        cli.add_argument('--'+name, type=int, default=default)
    args = cli.parse_args()
    run(args.manifest, args.fraction, args.budget, args.seed, args.chains, args.burn,
        args.draws, args.batch, args.estimate, fold_odds=args.fold_odds, mixture=args.mixture)
