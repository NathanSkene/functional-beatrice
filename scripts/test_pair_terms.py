"""Run with BEATRICE_PAIRS=blood to include the compiled kernel."""
import os
import unittest
from unittest.mock import patch

import numpy as np

from scripts.genome_posterior import evidence, paired_evidence
from scripts.pair_terms import terms


class PairTerms(unittest.TestCase):
    def test_paired_matches_two_reference_calls(self):
        rng = np.random.default_rng(49370)
        for width in (1, 2, 13, 71, 199):
            for sigma in (.00001, .0899, 1.):
                z = rng.normal(size=width)[::-1] * 10.
                a = rng.normal(size=(width, 9))
                a /= np.linalg.norm(a, axis=1, keepdims=True)
                if width > 1:
                    a[0] = -a[1]
                r = (a @ a.T).T
                x = rng.integers(2, size=(width, 3))
                odds = rng.uniform(.001, 2., size=width)
                args = z, r, x, 478, 448, sigma
                with patch.dict(os.environ, BEATRICE_PAIRS='numpy'):
                    expected = evidence(*args, odds), evidence(*args)
                    ref = terms(z, r, sigma * 450)
                actual = paired_evidence(*args, relative_odds=odds)
                for a, b in zip(ref, terms(z, r, sigma * 450)):
                    self.assertEqual(a.tobytes(), b.tobytes())
                for a, b in zip(expected, actual):
                    for field in ('singles', 'pairs', 'normalizer', 'log_scale'):
                        self.assertEqual(np.asarray(getattr(a, field)).tobytes(),
                                         np.asarray(getattr(b, field)).tobytes())

    def test_scale_precision(self):
        args = ([1., 2.], [[1., .999], [.999, 1.]], [[0], [0]], 478)
        for df, sigma in ((448, np.float32(.00001)), (np.float32(448), .0899)):
            with patch.dict(os.environ, BEATRICE_PAIRS='numpy'):
                expected = evidence(*args, df, sigma)
            with patch.dict(os.environ, BEATRICE_PAIRS='blood'):
                actual = evidence(*args, df, sigma)
            self.assertEqual(actual.pairs.tobytes(), expected.pairs.tobytes())

    def test_invalid_inputs(self):
        args = np.ones(2), np.eye(2), np.ones((2, 1)), 20, 18
        for odds in (None, [1.], [0., 1.], [1., np.nan]):
            with self.assertRaises(ValueError):
                paired_evidence(*args, relative_odds=odds)
        with patch.dict(os.environ, BEATRICE_PAIRS='unknown'):
            with self.assertRaisesRegex(ValueError, 'BEATRICE_PAIRS'):
                evidence(*args)
        with patch.dict(os.environ, BEATRICE_PAIRS='blood'):
            with self.assertRaisesRegex(ValueError, 'dimensions'):
                terms(np.ones(2), np.ones((1, 4)), 1.)
