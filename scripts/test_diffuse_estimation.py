"""Independent analytic checks for architecture estimation and joint moves."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.diffuse import fit_batch, fitted_priors, inclusion_prior, run
from scripts.diffuse_moments import cross_fit, moments
from scripts.diffuse_move import refresh
from scripts.test_diffuse import direct


class TestEstimation(unittest.TestCase):
    def test_repeated_odds_and_unique_tail(self):
        rng = np.random.default_rng(51)
        chrom = rng.integers(1, 5, 3073)
        estimates = pd.DataFrame({'status': 'estimated',
                                  'fraction': [1e-5, .01, .24, .76]}, index=range(1, 5))
        few = rng.choice([.12, .5, 1., 4., 15.], len(chrom))
        for odds in (few, np.ones(len(chrom)), np.exp(rng.normal(size=len(chrom))),
                     np.r_[few[:1024], rng.uniform(.1, .8, len(chrom)-1024)]):
            result = fitted_priors(estimates, odds, chrom)
            for key, rate in estimates.fraction.items():
                original = inclusion_prior(odds, rate)
                np.testing.assert_array_equal(result[chrom == key], original[chrom == key])
                self.assertAlmostEqual(original.mean(), rate)
        for bad in (0., -1., np.nan, np.inf):
            few[-1] = bad
            with self.assertRaises(ValueError):
                fitted_priors(estimates, few, chrom)

    def test_recover_and_exclude(self):
        # Construct exact expected score moments by mixing Bernoulli
        # configurations, using E[z^4 | S] = 3 Var(z | S)^2.
        n, q, h = 100, .15, .3
        v = n*h/(q*12)
        parts = {}
        for i, r in enumerate(np.linspace(.1, .8, 6)):
            ld = np.array([[1., r], [r, 1.]])
            block = moments(np.zeros(2), ld, n-2)
            s2 = s4 = 0.
            for a in [0, 1]:
                for b in [0, 1]:
                    prob = q**(a+b)*(1-q)**(2-a-b)
                    var = 1+v*(ld**2 @ [a, b])
                    s2 += prob*(var-1).sum()
                    s4 += prob*(var**2-2*var+1).sum()
            block[-2:] = [s2, s4]
            parts[i] = block
        result = cross_fit(parts, n-2)
        np.testing.assert_allclose(result.budget, h)
        np.testing.assert_allclose(result.fraction, q)
        parts[0][-2:] = [-1e7, 3e3]
        changed = cross_fit(parts, n-2)
        pd.testing.assert_series_equal(result.loc[0], changed.loc[0])
        self.assertTrue(changed.status.iloc[1:].eq('unresolved').all())
        with self.assertRaises(ValueError):
            fitted_priors(changed, np.ones(12), np.repeat(np.arange(6), 2))

    def test_unresolved(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            np.save(path/'ld', np.eye(2))
            rows = []
            for i in range(5):
                f = path/f'z{i}'
                f.write_text(f'a{i} 0\nb{i} 0\n')
                rows.append([f, path/'ld.npy', f, path/f'd{i}', 900, i, 898])
            pd.DataFrame(rows, columns='z LD annot target N chrom df'.split()).to_csv(
                path/'m', sep='\t', index=False)
            with self.assertRaisesRegex(ValueError, 'unresolved'):
                run(path/'m', None, None, 9, estimate=path/'diagnostics')
            self.assertFalse((path/'d0').exists())
            d = pd.read_csv(path/'diagnostics')
            self.assertTrue(d.status.eq('unresolved').all())
            self.assertTrue(d.fraction.isna().all())

    def test_correlated_batch(self):
        r = np.array([[1., .97, -.84], [.97, 1., -.8], [-.84, -.8, 1.]])
        t = np.array([6., 6.1, -3.9])
        prior = np.array([.03, .09, .15])
        scales = [.02, .15]
        p, b, _ = fit_batch([t, t], [r, r], [prior, prior], [350, 350],
                            scales, seed=3117, chains=4, burn=80, draws=3500)
        for i, v in enumerate(scales):
            want_p, want_b = direct(t, r, prior, 350, v)
            np.testing.assert_allclose(p[i], want_p, atol=.025)
            np.testing.assert_allclose(b[i], want_b, atol=.009)

    def test_joint_move_invariants(self):
        rng = np.random.default_rng(432)
        r = np.broadcast_to(.8*np.eye(4)+.2, (128, 4, 4))
        z = rng.normal(size=(128, 4))
        u = rng.normal(size=z.shape)
        u[rng.random(z.shape) < .7] = 0
        empty = ~(u != 0).any(axis=1)
        residual = z-np.einsum('bij,bj->bi', r, u)
        for _ in range(10):
            refresh(u, residual, r, z, np.full_like(z, -.5), np.full((128, 1), .8), rng)
            np.testing.assert_allclose(residual, z-np.einsum('bij,bj->bi', r, u), atol=1e-12)
            np.testing.assert_array_equal(empty, ~(u != 0).any(axis=1))
