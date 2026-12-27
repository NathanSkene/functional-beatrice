"""Compare against complete small Gaussian configuration spaces."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.diffuse import inclusion_prior, fit_batch, run


def direct(t, r, prior, df, slab):
    n = df+2
    z = t*np.sqrt((n-1)/(df+t**2))
    mass, mean, pip = 0., np.zeros(len(t)), np.zeros(len(t))
    for mask in range(1 << len(t)):
        on = (mask >> np.arange(len(t)) & 1).astype(bool)
        cov = r + n*slab*r[:, on] @ r[on, :]
        w = (np.where(on, prior, 1-prior).prod() * np.exp(-z @ np.linalg.solve(cov, z)/2)
             / np.sqrt(np.linalg.det(cov)))
        mass += w
        pip[on] += w
        mean[on] += w*np.sqrt(n)*slab*r[on] @ np.linalg.solve(cov, z)
    return pip/mass, mean/mass


class TestDiffuse(unittest.TestCase):
    def test_indistinguishable_proxies(self):
        # Strong identical predictors trap a single-site chain at its first
        # choice. Exchangeability requires equal marginal probabilities.
        p, b, spread = fit_batch([[15., 15.]], [np.ones((2, 2))],
                                 [[.001, .001]], [10000], .01,
                                 seed=493, burn=10, draws=1500)
        np.testing.assert_allclose(p, .5, atol=.025)
        self.assertLess(spread.max(), .08)
        self.assertAlmostEqual(b[0].sum(), .1469, delta=.002)

    def test_full_enumeration(self):
        r = np.array([[1., .41, -.24], [.41, 1., .1], [-.24, .1, 1.]])
        t = np.array([2.1, 2.8, -2.9])
        prior = np.array([.3, .18, .42])
        p, b = direct(t, r, prior, 120, .028)
        got, beta, _ = fit_batch([t], [r], [prior], [120], .028,
                                 seed=912, burn=100, chains=4, draws=3000)
        np.testing.assert_allclose(got[0], p, atol=.013)
        np.testing.assert_allclose(beta[0], b, atol=.004)

    def test_orthogonal_no_cap(self):
        t, r, a = np.full(5, 10.), np.eye(5), np.full(5, .03)
        p, b = direct(t, r, a, 500, .1)
        pp, bb, delta = fit_batch([t], [r], [a], [500], .1, seed=1, burn=0, draws=3)
        self.assertGreater(pp.sum(), 4.99)
        np.testing.assert_allclose(pp[0], p)
        np.testing.assert_allclose(bb[0], b)
        np.testing.assert_allclose(delta, 0, atol=1.e-10)

    def test_scale(self):
        a = inclusion_prior([.1, .02, 4], .003)
        b = inclusion_prior([10, 2, 400], .003)
        np.testing.assert_allclose(a, b)
        self.assertAlmostEqual(a.sum(), .009)
        self.assertAlmostEqual((a[0]/(1-a[0]))/(a[1]/(1-a[1])), 5)
        for v in [0., -1., np.inf, np.nan]:
            with self.assertRaises(ValueError):
                inclusion_prior([1., v], .2)

    def test_orientation_and_padding(self):
        z = np.array([[3., 0.], [2., -1.]])
        r = np.array([np.eye(2), [[1., .6], [.6, 1.]]])
        p = np.array([[.1, 0.], [.1, .2]])
        a = fit_batch(z, r, p, [40, 30], .1, seed=941, draws=800)
        self.assertEqual(a[0][0, 1], 0)
        signs = np.array([-1, 1])
        b = fit_batch(z*signs, r*np.outer(signs, signs), p, [40, 30], .1, seed=82, draws=800)
        np.testing.assert_allclose(a[0], b[0], atol=.02)
        np.testing.assert_allclose(a[1]*signs, b[1], atol=.01)
        self.assertLess(a[1][1, 1], 0)
        with self.assertRaises(ValueError):
            fit_batch(z, 2*r, p, [40, 30], .1, seed=1)

    def test_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/'a').write_text('m1 0\nm2 1\n')
            (d/'z').write_text('m1 1\nm2 2\n')
            (d/'w').write_text('variant_names\todds\nm2\t5\nm1\t1\n')
            np.save(d/'r', np.eye(2))
            head = 'z LD annot target N chrom df odds'.split()
            row = [d/'z', d/'r.npy', d/'a', d/'out', 400, 1, 390, d/'w']
            pd.DataFrame([row], columns=head).to_csv(d/'m', sep='\t', index=False)
            with self.assertRaises(ValueError):
                run(d/'m', .1, .2, 9, burn=0, draws=5)
            self.assertFalse((d/'out').exists())
            (d/'w').write_text('variant_names\todds\nm1\t1\nm2\t5\n')
            run(d/'m', .1, .2, 9, burn=0, draws=5)
            a = pd.read_csv(d/'out/diffuse.csv')
            self.assertAlmostEqual(a.prior.sum(), .2)
            self.assertGreater(a.prior.iloc[1], a.prior.iloc[0])
            with self.assertRaises(ValueError):
                run(d/'m', .1, .2, 9)


if __name__ == '__main__':
    unittest.main()
