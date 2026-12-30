"""Check two-slab posteriors by integrating every small Gaussian model."""
from itertools import product
import unittest

import numpy as np

from scripts.diffuse import fit_batch


def enumerate_models(z, ld, information, prior, slab, mixture):
    """Evaluate z | beta ~ N(ld @ diag(sqrt(information)) @ beta, ld)."""
    p, ratio = mixture
    small = slab / ((1-p) + p*ratio)
    variances = np.array([0., small, ratio*small])
    weights = np.column_stack((1-prior, prior*(1-p), prior*p))
    design = ld * np.sqrt(information)
    pip, mean = np.zeros((2, len(z)))
    total = 0.
    for state in product(range(3), repeat=len(z)):
        labels = np.array(state)
        variance = variances[labels]
        # Integrate the effects in observation space. Zero-variance
        # columns include the all-null configuration without a special case.
        cov = ld + (design*variance) @ design.T
        solved = np.linalg.solve(cov, z)
        mass = np.prod(weights[np.arange(len(z)), labels])
        mass *= np.exp(-.5 * z @ solved) / np.sqrt(np.linalg.det(cov))
        total += mass
        pip += mass * (labels != 0)
        mean += mass * variance * (design.T @ solved)
    return pip/total, mean/total


class TestDiffuseMixture(unittest.TestCase):
    def test_correlated_scores_and_null(self):
        # The second block has no signal. Its posterior still assigns
        # positive mass to alternatives, with zero posterior mean effects.
        ld = np.array([[1., .64, -.2], [.64, 1., .28], [-.2, .28, 1.]])
        z = np.array([[3.9, 1.1, -2.4], [0., 0., 0.]])
        information = np.array([[90., 530., 190.], [400., 70., 290.]])
        prior = np.array([[.22, .12, .27], [.14, .37, .09]])
        slab = np.array([.043, .012])
        mixture = (.16, 24.)
        pip, beta, spread = fit_batch(z, [ld, ld], prior, [580, 484], slab,
                                      information=information, mixture=mixture,
                                      seed=117, chains=4, burn=80, draws=1800)
        for i in range(len(z)):
            p, b = enumerate_models(z[i], ld, information[i], prior[i], slab[i], mixture)
            np.testing.assert_allclose(pip[i], p, atol=.025, rtol=0)
            np.testing.assert_allclose(beta[i], b, atol=.009, rtol=0)
        self.assertTrue((pip[1] > 0).all())
        self.assertTrue((spread >= 0).all())
        self.assertGreater(spread[0].max(), 0.)
        self.assertLess(spread.max(), .15)

    def test_unit_ratio_reproduces_seeded_chain_with_padding(self):
        ld = np.array([[1., -.7, 0.], [-.7, 1., 0.], [0., 0., 1.]])
        args = ([[3., -1., 0.], [2., -2.5, 1.]], [ld, ld],
                [[.2, .1, 0.], [.12, .08, .04]], [98, 213], .042)
        options = dict(seed=914, burn=6, draws=52, chains=3)
        baseline = fit_batch(*args, **options)
        mixed = fit_batch(*args, mixture=(.37, 1.), **options)
        for expected, actual in zip(baseline, mixed):
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(actual[0, 2], 0.)


class TestScale(unittest.TestCase):
    def test_shape_and_fraction(self):
        from scripts.diffuse_mixture import fourth_moment_ratio
        from scripts.diffuse_moments import cross_fit

        p, ratio, q = .1, 16., .02
        factor = fourth_moment_ratio((p, ratio))
        # Six independent sites. Sum over null, small and wide classes
        # to derive exact standardized second and fourth moments.
        weights = np.array([1-q, q*(1-p), q*p])
        variance = 1 + np.array([0., 2., 2*ratio])
        s2 = weights @ variance - 1
        s4 = weights @ (variance**2 - 2*variance + 1)
        data = {i: np.array([1., 1., 1., 1., s2, s4]) for i in range(6)}
        fit = cross_fit(data, 998, fourth_ratio=factor)
        np.testing.assert_allclose(fit.fraction, q)
        np.testing.assert_allclose(fit.budget, 6*s2/1000)
        np.testing.assert_allclose(fit.effective_fraction, cross_fit(data, 998).fraction)
        # A different shape cannot imply a fraction larger than one.
        bad = cross_fit(data, 998, fourth_ratio=300)
        self.assertTrue(bad.status.eq('unresolved').all())
        self.assertTrue(bad.fraction.isna().all())
        self.assertEqual(fourth_moment_ratio(None), 1.)
        for pair in [(0., 2.), (1., 2.), (.5, .9), (.3, np.inf), (np.nan, 4.)]:
            with self.assertRaises(ValueError):
                fourth_moment_ratio(pair)

    def test_interior_in_every_deletion(self):
        from scripts.diffuse_moments import cross_fit
        # The full training estimate for chromosome zero is interior.
        # Removing the only chromosome with b > 1 makes q exceed one.
        data = {i: np.array([1., 1., 1., 1., 1., 1.99]) for i in range(8)}
        data[1][-1] = 2.2
        legacy = cross_fit(data, 998)
        self.assertTrue(legacy.status.eq('estimated').all())
        self.assertLess(legacy.loc[0, 'fraction']*2, 1.)
        fit = cross_fit(data, 998, fourth_ratio=2.)
        self.assertTrue(fit.status.eq('unresolved').all())


class TestJointLocation(unittest.TestCase):
    def test_draws_include_both_labels_and_proxies(self):
        from scripts.diffuse import _relocate
        from scripts.diffuse_mixture import Components

        # Condition on one active site. Compare one transition from
        # site zero with the exact posterior given that count.
        rng = np.random.default_rng(773)
        count = 30000
        z = np.array([4., 3.95, 0.])
        ld = np.array([[1., .996, 0.], [.996, 1., 0.], [0., 0., 1.]])
        info = np.array([210., 370., 1.])
        odds = np.array([.07, .13, 0.])
        p, ratio, small = .06, 51., .0008
        variance = small*(1-p+p*ratio)
        matrix = np.broadcast_to(ld, (count, 3, 3))
        u = np.zeros((count, 3))
        u[:, 0] = 3.
        residual = z - 3*ld[0] + np.zeros_like(u)
        with np.errstate(divide='ignore'):
            comp = Components((p, ratio), np.broadcast_to(info*variance, u.shape),
                              np.broadcast_to(np.log(odds), u.shape))
        # The move must not depend on the previous label allocation.
        _relocate(u, residual, matrix, None, None, rng, comp)
        np.testing.assert_allclose(residual, z-u @ ld, atol=1.e-12)
        self.assertTrue(((u != 0).sum(1) == 1).all())
        self.assertFalse(u[:, 2].any())

        prob, first, total = np.zeros(3), np.zeros(3), 0.
        for j in [0, 1]:
            for mass, var in [(1-p, small), (p, small*ratio)]:
                column = ld[:, j]
                cov = ld + info[j]*var*np.outer(column, column)
                solved = np.linalg.solve(cov, z)
                w = mass*odds[j]*np.exp(-.5*(z @ solved))/np.sqrt(np.linalg.det(cov))
                prob[j] += w
                first[j] += w*var*info[j]*(column @ solved)
                total += w
        np.testing.assert_allclose((u != 0).mean(0), prob/total, atol=.012, rtol=0)
        np.testing.assert_allclose(u.mean(0), first/total, atol=.055, rtol=0)
