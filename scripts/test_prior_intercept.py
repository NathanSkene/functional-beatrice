"""An optional skip-independent baseline must work even when every ReLU is off."""
import os
import unittest
os.environ["BEATRICE_DEVICE"] = "cpu"
import torch
from scripts.trainer_annot import LassoNetPrior
from scripts.joint_trainer import run_joint


class Baseline(unittest.TestCase):
    def test_dead_branch(self):
        head = LassoNetPrior(2, [3, 4], intercept=True)
        with torch.no_grad():
            for weight in head.parameters():
                weight.zero_()
        x = torch.zeros((5, 2))
        head.eval()
        p = head(x, 1., 1, p0_only=True)[3]
        self.assertTrue(head.hidden_zero)
        self.assertEqual(head.unannotated, 5)
        torch.testing.assert_close(p, torch.full_like(p, .5))
        p.sum().backward()
        self.assertGreater(float(head.intercept.grad), 0)
        self.assertEqual(int(head.skip.weight.grad.count_nonzero()), 0)
        with torch.no_grad():
            head.intercept.fill_(-3.)
        head.proximal_l1(1., 1.)
        head.apply_hierarchy_constraint()
        self.assertLess(float(head(x, 1., 1)[3].max().detach()), .05)
        self.assertEqual(float(head.intercept.detach()), -3.)

    def test_legacy_checkpoint_and_initialization(self):
        torch.manual_seed(14)
        first = LassoNetPrior(2, [4, 4])
        torch.manual_seed(14)
        second = LassoNetPrior(2, [4, 4], intercept=True)
        self.assertNotIn('intercept', first.state_dict())
        for name, value in first.state_dict().items():
            torch.testing.assert_close(value, second.state_dict()[name], rtol=0, atol=0)
        LassoNetPrior(2, [4, 4]).load_state_dict(first.state_dict(), strict=True)
        with torch.no_grad():
            second.intercept.fill_(-1.4)
        restored = LassoNetPrior(2, [4, 4], intercept=True)
        restored.load_state_dict(second.state_dict(), strict=True)
        torch.testing.assert_close(second.intercept, restored.intercept)

    def test_invalid_combinations(self):
        for head, mass in [('linear', 0), ('lassonet', 1)]:
            with self.assertRaisesRegex(ValueError, 'unanchored'):
                run_joint(dict(prior_head=head, prior_mass=mass, prior_intercept=True))


if __name__ == '__main__':
    unittest.main()
