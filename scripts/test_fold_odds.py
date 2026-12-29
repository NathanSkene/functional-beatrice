"""Independent checks of centring with held-out functional odds."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.diffuse import fitted_priors, run


class TestFoldOdds(unittest.TestCase):
    def test_perturbation(self):
        # Interleave chromosome blocks and use different rates and class counts.
        chrom = np.array(['A', 'B', 'A', 'C', 'A', 'B'])
        estimates = pd.DataFrame(dict(status='estimated', fraction=[.07, .1, .2]),
                                 index=['A', 'B', 'C'])
        w = np.array([1., 5., 3., 2., 1., 4.])
        changed = np.where(chrom == 'A', w, 800*w)
        target = chrom == 'A'
        old = fitted_priors(estimates, w, chrom)
        leaked = fitted_priors(estimates, changed, chrom)
        self.assertGreater(np.max(abs(old[target]-leaked[target])), .01)
        x = fitted_priors(estimates, w, chrom, fold_odds=True)
        y = fitted_priors(estimates, changed, chrom, fold_odds=True)
        np.testing.assert_array_equal(x[target], y[target])
        for c, q in estimates.fraction.items():
            block = chrom == c
            self.assertAlmostEqual(x[block].mean(), q)
            odds = x[block]/(1-x[block])
            np.testing.assert_allclose(odds/odds[0], w[block]/w[block][0])
        for bad in (estimates.iloc[1:], estimates.iloc[[0, 1, 2, 2]]):
            with self.assertRaises(ValueError):
                fitted_priors(bad, w, chrom, fold_odds=True)

    def test_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.save(root/'R', np.eye(2))
            rows = []
            for i, c in enumerate(['A', 'B', 'A']):
                z, odds = root/f'z{i}', root/f'w{i}'
                z.write_text(f'a{i} -2\nb{i} 1\n')
                odds.write_text(f'variant_names\todds\na{i}\t1\nb{i}\t{2+i}\n')
                rows.append([z, root/'R.npy', z, root/f'out{i}', 1000, c, 998, odds])
            table = pd.DataFrame(rows, columns='z LD annot target N chrom df odds'.split())
            for bad in (table.iloc[:1], table.drop(columns='odds')):
                bad.to_csv(root/'manifest', sep='\t', index=False)
                with self.assertRaisesRegex(ValueError, 'fold odds'):
                    run(root/'manifest', .1, .3, 9, fold_odds=True)
            table.to_csv(root/'manifest', sep='\t', index=False)
            run(root/'manifest', .1, .3, 9, chains=2, burn=2, draws=5, batch=2, fold_odds=True)
            p = []
            for target in table.target:
                p.append(pd.read_csv(target/'diffuse.csv').prior.to_numpy())
                settings = pd.read_csv(target/'diffuse_settings.csv')
                self.assertEqual(settings.odds_scope.iloc[0], 'chromosome')
            self.assertAlmostEqual(p[1].mean(), .1)
            self.assertAlmostEqual(np.mean([p[0], p[2]]), .1)
            self.assertNotAlmostEqual(p[0].mean(), p[2].mean())
            self.assertAlmostEqual(p[0][0], p[2][0])


if __name__ == '__main__':
    unittest.main()
