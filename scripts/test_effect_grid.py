"""Direct checks with Gaussian densities and explicit model enumeration."""
import unittest
import numpy as np
from scripts.genome_posterior import held_out_prior
from scripts.effect_grid import grid_evidence, held_out_grid
from scripts.test_genome_posterior import enumerate_small


class GridTest(unittest.TestCase):
    def setUp(self):
        self.z = np.array([-1., 3., 2.])
        self.x = np.array([1., 1., 0.])
        self.r = np.array([[1., .3, .1], [.3, 1., -.4], [.1, -.4, 1.]])
        self.v = [.003, .02, .14]

    def make(self, factor, v=None, odds=None):
        return grid_evidence(self.z*factor, self.r, self.x[:, None], 40, 38,
                             self.v if v is None else v, odds)

    def test_enumeration(self):
        target, other = self.make(1), self.make(-2)
        blocks = {1: [target], 2: [other]}
        mask = enumerate_small(self.z, self.r, self.x)[1]
        def joint(factor):
            return np.stack([enumerate_small(self.z*factor, self.r, self.x, v)[0]
                             for v in self.v])
        for flat, base in [(False, [.5, .25, .25]), (True, [1., 0., 0.])]:
            history = joint(-2).sum(-1)*np.array(base)[None, :, None]
            expected = (history[..., None]*joint(1)).sum((0, 1, 2))
            expected /= expected.sum()
            h = held_out_grid(blocks, flat=flat)[1]
            np.testing.assert_allclose(np.exp(h), history/history.sum(), atol=1e-12)
            p, null = target.predict(h)
            np.testing.assert_allclose(p, expected @ mask, atol=1e-12)
            self.assertAlmostEqual(null, expected[0])

    def test_one_point_neural_and_mixture(self):
        for odds in [None, [1., .1, 1.9]]:
            x = {i: [self.make(i, [.034], odds)] for i in (1, 2, 3)}
            old = {i: [b[0].blocks[0]] for i, b in x.items()}
            for i, h in held_out_grid(x).items():
                p, null = x[i][0].predict(h)
                ref, n = old[i][0].predict(held_out_prior(old)[i])
                np.testing.assert_allclose(p, ref)
                self.assertAlmostEqual(null, n)

    def test_held_out_and_variance_order(self):
        x = {1: [self.make(1)], 2: [self.make(-2)]}
        h = held_out_grid(x)[1]
        x[1].append(self.make(10))
        np.testing.assert_array_equal(h, held_out_grid(x)[1])
        y = {i: [self.make(j, self.v[::-1])] for i, j in [(1, 1), (2, -2)]}
        p = x[1][0].predict(h)[0]
        np.testing.assert_allclose(p, y[1][0].predict(held_out_grid(y)[1])[0])
        with self.assertRaises(ValueError):
            held_out_grid({1: x[1], 2: y[2]})

    def test_ties_large_scales_and_zero_rate(self):
        b = grid_evidence([500., 500.], np.ones((2, 2)), [[0], [0]], 50000, 49998, self.v)
        w = held_out_grid({1: [b], 2: [b]})[1]
        p, empty = b.predict(w)
        self.assertAlmostEqual(p[0], p[1])
        self.assertLess(empty, 1.e-9)
        self.assertTrue(.49 < p[0] < .6)
        w[:] = -np.inf
        w[0, 0, 0] = 0.
        p, empty = b.predict(w)
        np.testing.assert_array_equal(p, [0., 0.])
        self.assertEqual(empty, 1.)

    def test_invalid(self):
        for v in [[], [0], [-1], [np.inf], [.1, .1], [np.nan]]:
            with self.assertRaises(ValueError):
                self.make(1, v)
        with self.assertRaises(ValueError):
            held_out_grid({1: [self.make(1)]})


if __name__ == '__main__':
    unittest.main()
