"""Differential and model tests for the optional single-site kernel."""
import os
import sys
from unittest import TestCase, skipUnless
from unittest.mock import patch
from importlib.util import find_spec

import numpy as np

from scripts.diffuse import _python_sweep, _sweep_backend, fit_batch
from scripts.test_diffuse import direct


class TestSelection(TestCase):
    def test_selection(self):
        with patch.dict(os.environ):
            os.environ.pop('BEATRICE_SWEEP', None)
            self.assertIs(_sweep_backend(), _python_sweep)
            os.environ['BEATRICE_SWEEP'] = 'cython'
            with patch.dict(sys.modules, {'scripts._sweep': None}):
                with self.assertRaisesRegex(ImportError, 'build_sweep'):
                    _sweep_backend()
            os.environ['BEATRICE_SWEEP'] = 'other'
            with self.assertRaisesRegex(ValueError, 'BEATRICE_SWEEP'):
                _sweep_backend()


@skipUnless(find_spec('scripts._sweep'), 'build the optional Cython sweep first')
class TestCompiledSweep(TestCase):
    def test_state_after_each_sweep(self):
        # Rows contain forced removals, insertions, padding and mixed draws.
        # Unobserved sites have zero prior odds. The first site is active
        # initially but must be removed, even in the burn-in sweep.
        from scripts._sweep import sweep_sites
        gen = np.random.default_rng(89)
        for blocks, width in [(1, 1), (3, 17), (8, 49), (15, 68)]:
            shape = blocks, width
            r = .78**np.abs(np.subtract.outer(np.arange(width), np.arange(width)))
            ld = np.broadcast_to(r, (blocks, width, width))
            k = gen.uniform(.05, .99, shape)
            base = gen.normal(-1., .5, shape)
            base[:, 0] = -np.inf
            base[:, 1:2] = 500.
            u = np.zeros(shape)
            u[:, 0] = .1
            residual = gen.normal(size=shape)-.1*r[0]
            states = [(u.copy(), residual.copy(), np.zeros(shape), np.zeros(shape),
                       np.random.default_rng(41)) for _ in range(2)]
            for step in range(12):
                order = gen.permutation(width)
                for fn, (effects, res, prob, mean, rng) in zip((_python_sweep, sweep_sites), states):
                    fn(order, effects, res, ld, base, k, prob, mean, rng, step >= 3)
                    self.assertTrue((effects[:, 0] == 0).all())
                    self.assertTrue((effects[:, 1:2] != 0).all())
                for a, b in zip(states[0][:-1], states[1][:-1]):
                    np.testing.assert_array_equal(a, b)
                self.assertEqual(states[0][-1].bit_generator.state,
                                 states[1][-1].bit_generator.state)

    def test_chain_equivalence(self):
        shape = (7, 33)
        gen = np.random.default_rng(337)
        distance = np.abs(np.subtract.outer(np.arange(33), np.arange(33)))
        r = np.array([v**distance for v in [0., .3, -.4, .999, 1., .72, -.9]])
        z = gen.normal(size=shape)
        z[:, 9] = 12.
        prior = gen.uniform(.01, .12, shape)
        prior[2, 15:] = z[2, 15:] = 0.
        for information in [None, gen.uniform(25., 1000., shape)]:
            results = []
            for backend in ('python', 'cython'):
                with patch.dict(os.environ, BEATRICE_SWEEP=backend):
                    results.append(fit_batch(np.asfortranarray(z), r, prior, np.arange(101, 108),
                                             np.linspace(.001, .06, 7), information=information,
                                             seed=347, burn=4, draws=21))
            np.testing.assert_array_equal(*results)

    def test_against_enumeration(self):
        r = np.array([[1., -.74], [-.74, 1.]])
        t, a = np.array([1.5, -3.]), np.array([.2, .1])
        p, b = direct(t, r, a, 96, .04)
        with patch.dict(os.environ, BEATRICE_SWEEP='cython'):
            pip, beta, _ = fit_batch([t], [r], [a], [96], .04, seed=157, burn=50, draws=1200)
        np.testing.assert_allclose(pip[0], p, atol=.02)
        np.testing.assert_allclose(beta[0], b, atol=.005)
