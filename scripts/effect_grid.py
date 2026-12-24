"""Marginalise a shared effect variance jointly with annotation profile and rate."""
from dataclasses import dataclass
import numpy as np

from scripts.genome_posterior import RATES, evidence


@dataclass
class EffectGrid:
    variances: tuple
    blocks: tuple

    def log_marginal(self):
        # Retain the scale across variances. It cancels across annotation
        # profiles at one variance, but does not cancel between variances.
        with np.errstate(divide='ignore'):
            result = np.stack([np.log(b.marginal()) + b.log_scale for b in self.blocks])
        result[:, :, 0] = 0.  # the rate-zero likelihood ratio is exactly one
        return result

    def predict(self, log_prior):
        """Condition once on this block after leaving the chromosome out."""
        if (log_prior.shape != (len(self.blocks), *self.blocks[0].normalizer.shape)
                or not np.isclose(np.logaddexp.reduce(log_prior, axis=None), 0.)):
            raise ValueError('expected normalized log probabilities on the joint grid')
        # Accumulate the null and nonempty configurations separately. A
        # strong locus can revive tiny prior weights, so work in log space
        # until the final normalisation, even for nearly null genomes.
        empty = []
        joint = []
        totals = []
        for b, logp in zip(self.blocks, log_prior):
            w = logp - np.log(b.normalizer)
            empty.append(np.logaddexp.reduce(w, axis=None))
            positive = w[:, 1:]
            peak = positive.max()
            if not np.isfinite(peak):
                continue
            u = np.exp(positive - peak)
            a = b.singles @ (u @ RATES[1:])
            c = b.pairs @ (u @ RATES[1:]**2)
            with np.errstate(divide='ignore'):
                joint.append(peak + b.log_scale + np.log(a + c))
                totals.append(peak + b.log_scale + np.log(a.sum() + .5*c.sum()))
        if not joint:
            return np.zeros(self.blocks[0].singles.shape[0]), 1.
        null = np.logaddexp.reduce(empty)
        total = np.logaddexp.reduce([null, *totals])
        p = np.exp(np.logaddexp.reduce(joint, axis=0) - total)
        if not np.isfinite(p).all() or p.max() > 1 + 1e-9:
            raise ArithmeticError('invalid integrated posterior')
        return np.minimum(p, 1.), float(np.exp(null - total))


def grid_evidence(z, ld, annotations, n, df, variances, relative_odds=None):
    values = tuple(float(v) for v in variances)
    if (not values or len(values) != len(set(values)) or not np.isfinite(values).all()
            or min(values) <= 0):
        raise ValueError('effect variances must be distinct, positive and finite')
    return EffectGrid(values, tuple(evidence(z, ld, annotations, n, df, v, relative_odds)
                                    for v in values))


def held_out_grid(blocks, flat=False):
    """Log probabilities by variance, annotation model and rate. Uniform over variances."""
    if len(blocks) < 2 or not all(blocks.values()):
        raise ValueError('need nonempty chromosomes')
    first = next(iter(blocks.values()))[0]
    k = first.blocks[0].normalizer.shape[0]
    shape = (len(first.variances), k, len(RATES))
    base = np.full(shape, -np.inf)
    if flat or k == 1:
        base[:, 0] = 0.
    else:
        base[:, 0] = np.log(.5)
        base[:, 1:] = np.log(.5 / (k-1))
    totals = {}
    for chrom, group in blocks.items():
        totals[chrom] = np.zeros(shape)
        for b in group:
            if b.variances != first.variances or b.blocks[0].normalizer.shape[0] != k:
                raise ValueError('inconsistent effect grid or annotations')
            totals[chrom] += b.log_marginal()
    priors = {}
    for chrom in blocks:
        score = base + sum(v for c, v in totals.items() if c != chrom)
        score -= score.max()
        priors[chrom] = score - np.logaddexp.reduce(score, axis=None)
    return priors
