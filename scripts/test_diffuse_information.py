"""Check unequal score information against the original cohort likelihood."""
import unittest
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from scripts.diffuse import fit_batch, run
from scripts.diffuse_moments import moments


class Information(unittest.TestCase):
    def test_observed_scores(self):
        # Two independent cohorts. Variant 0 occurs only in the first,
        # variant 1 in both, and variant 2 only in the second.
        r = np.array([[1., .83, .65], [.83, 1., .88], [.65, .88, 1.]])
        design = np.sqrt([400., 1000., 600.])[:, None]*r
        noise = np.array([[1., np.sqrt(.4)*.83, 0.], [np.sqrt(.4)*.83, 1., np.sqrt(.6)*.88],
                          [0., np.sqrt(.6)*.88, 1.]])
        observed = np.array([3., 2., -1.])
        g = design.T @ np.linalg.solve(noise, design)
        info = np.diag(g)
        z = (design.T @ np.linalg.solve(noise, observed))/np.sqrt(info)
        corr = g/np.sqrt(np.outer(info, info))
        prior, slab = np.array([.05, .15, .02]), .02
        p, b, total = np.zeros(3), np.zeros(3), 0.
        for mask in range(8):
            on = (mask >> np.arange(3) & 1).astype(bool)
            a = design[:, on]
            cov = noise+slab*a@a.T
            v = np.linalg.solve(cov, observed)
            w = np.prod(np.where(on, prior, 1-prior))*np.exp(-observed@v/2)/np.sqrt(
                np.linalg.det(cov))
            total += w
            p[on] += w
            b[on] += w*slab*a.T@v
        post, beta, _ = fit_batch([z], [corr], [prior], [998], slab, seed=911,
                                  draws=3500, information=[info])
        np.testing.assert_allclose(post[0], p/total, atol=.018)
        np.testing.assert_allclose(beta[0], b/total, atol=.003)

    def test_full_coverage(self):
        t, df = np.array([[3., -2.]]), 90
        z = np.sqrt(df+1)*t/np.hypot(np.sqrt(df), t)
        ld = np.array([[[1., .61], [.61, 1.]]])
        args = (ld, [[.1, .2]], [df], .01)
        info = np.full_like(z, df+2)
        a = fit_batch(t, *args, seed=4)
        b = fit_batch(z, *args, seed=4, information=info)
        np.testing.assert_allclose(a, b)
        np.testing.assert_allclose(moments(t[0], ld[0], df),
                                   moments(z[0], ld[0], df, info[0]))
        for bad in [[[0, 1]], [[1, -1]], [[np.inf, 1]], [100]]:
            with self.assertRaises(ValueError):
                fit_batch(z, *args, seed=4, information=bad)

    def test_moments_weight_columns(self):
        r = np.array([[1., .7], [.7, 1.]])
        diag = np.array([40., 100.])
        z = np.array([2., -3.])
        a = np.array([.4+.49, 1.+.4*.49])
        b = (.4**2+1)*(1+.7**4)
        expected = [2, a.sum(), a@a, b, 11., (16-24+3+81-54+3)/3]
        np.testing.assert_allclose(moments(z, r, 98, diag), expected)

    def test_marker_scale_and_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/'z').write_text('a 3\nb 3\n')
            (d/'a').write_text('a 0\nb 1\n')
            np.save(d/'r', np.eye(2))
            header = 'z LD annot target N chrom df information'.split()
            row = [d/'z', d/'r.npy', d/'a', d/'out', 1000, 1, 998, d/'i']
            pd.DataFrame([row], columns=header).to_csv(d/'manifest', sep='\t', index=False)
            (d/'i').write_text('variant_names\tinformation\nb\t500\na\t1000\n')
            with self.assertRaisesRegex(ValueError, 'misaligned'):
                run(d/'manifest', .1, .002, 47)
            (d/'i').write_text('variant_names\tinformation\na\t500\nb\t1000\n')
            run(d/'manifest', .1, .002, 47, burn=2, draws=4)
            a = pd.read_csv(d/'out/diffuse.csv')
            s = np.array([500., 1000.])*.01
            bf = np.exp(.5*9*s/(1+s))/np.sqrt(1+s)
            np.testing.assert_allclose(a.pip, bf/(9+bf))
            np.testing.assert_allclose(a.beta_std, a.pip*s/(1+s)*3/np.sqrt([500, 1000]))
