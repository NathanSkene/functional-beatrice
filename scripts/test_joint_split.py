"""Check the joint backward pass against independent slices on synthetic data."""
import contextlib
import io
from itertools import product
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import joint_trainer as jt


def slices(probabilities, logits, sizes):
    ends = np.cumsum([0, *sizes]).tolist()
    bounds = list(zip(ends, ends[1:]))
    return (tuple(probabilities[i:j] for i, j in bounds),
            tuple(logits[i:j] if logits is not None else None for i, j in bounds))


def train(directory, head, mass, full_kl, intercept):
    rng = np.random.default_rng(32)
    regions = []
    for i, width in enumerate([13, 57, 21]):
        folder = Path(directory) / str(i)
        folder.mkdir()
        z, ld, a = [str(folder / name) for name in ('z', 'ld.npy', 'a')]
        ids = [f's{i}_{j}' for j in range(width)]
        np.savetxt(z, np.column_stack([ids, rng.normal(size=width)]), fmt='%s')
        np.savetxt(a, np.column_stack([ids, rng.integers(2, size=(width, 3))]),
                   fmt='%s', delimiter='\t')
        np.save(ld, np.corrcoef(rng.normal(size=(width, 97))).astype('f4'))
        regions.append(dict(z=z, LD=ld, annot=a, N=97, target=str(folder)))

    gradients = []
    step = torch.optim.Adam.step

    def record(opt, *args, **kwargs):
        gradients.append([p.grad.detach().clone() for group in opt.param_groups
                          for p in group['params'] if p.grad is not None])
        return step(opt, *args, **kwargs)

    with patch.object(torch.optim.Adam, 'step', record), patch.dict(os.environ, FB_SEED='47'):
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            jt.run_joint(dict(
                regions=regions, prior_head=head, prior_mass=mass, full_kl=full_kl,
                prior_intercept=intercept,
                NN=[10, 20, 10], prior_neural_network=[8, 12], MCMC_samples=1,
                max_iter=3, sigma_sq=.0899, temp_lower_bound=.01, sparse_concrete=51,
                gamma=.1, prior_regularisation=.1255, lambda_l1=.1223, hierarchy_M=10.15,
                n_causal=10, allow_duplicates=False, coverage_ths=.95,
                selection_prob=.05, key_thres=.2, rss_z_rescale='null'))
    return gradients, torch.random.get_rng_state(), [
        (Path(r['target']) / 'pip.csv').read_bytes() for r in regions]


class JointSplit(unittest.TestCase):
    def test_no_logits(self):
        p = torch.arange(7.)
        actual, logits = jt._split_prior(p, None, [1, 2, 4])
        self.assertEqual(logits, (None,) * 3)
        self.assertEqual([a.tolist() for a in actual], [[0.], [1., 2.], [3., 4., 5., 6.]])

    def test_uneven_regions(self):
        for head, mass, kl in product(('linear', 'lassonet'), (0., 1.), (False, True)):
            use_intercept = head == 'lassonet' and mass == 0.
            for intercept in ((False, True) if use_intercept else (False,)):
                with self.subTest(head=head, mass=mass, full_kl=kl, intercept=intercept):
                    with tempfile.TemporaryDirectory() as tmp, patch.object(jt, '_split_prior', slices):
                        reference = train(tmp, head, mass, kl, intercept)
                    with tempfile.TemporaryDirectory() as tmp:
                        actual = train(tmp, head, mass, kl, intercept)
                    self.assertEqual(len(actual[0]), 4)
                    self.assertTrue(all(actual[0]))
                    torch.testing.assert_close(actual[:2], reference[:2], rtol=0, atol=0)
                    self.assertEqual(actual[2], reference[2])
