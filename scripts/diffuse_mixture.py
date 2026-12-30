"""Two Gaussian variances with a fixed conditional mixing probability."""
import numpy as np


def fourth_moment_ratio(mixture):
    """Return relative fourth moment E[V²]/E[V]² of the nonzero slab."""
    if mixture is None:
        return 1.
    p, ratio = mixture
    if not (0 < p < 1 and 1 <= ratio and np.isfinite(ratio)):
        raise ValueError('mixture needs a probability in (0,1) and finite variance ratio >= 1')
    mean = (1-p) + p*ratio
    # Divide first to avoid squaring a large raw ratio.
    factor = (1-p)/mean/mean + (p*ratio/mean)*(ratio/mean)
    if not np.isfinite(factor):
        raise ValueError('mixture fourth moment is out of range')
    return max(1., factor)


class Components:
    """Gibbs augmentation with one variance label per marker, including zeros."""

    def __init__(self, mixture, variance, log_odds):
        self.p, ratio = mixture
        small = variance/((1-self.p)+self.p*ratio)
        big = small*ratio
        if (not np.isfinite(big).all() or (small <= 0).any()
                or (big/(1+big) >= 1).any()):
            raise ValueError('mixture variance is out of range')
        self.log_ratio = np.log(self.p)-np.log1p(-self.p)-.5*np.log(ratio)
        self.small = small
        self.contrast = .5*(1-1/ratio)
        self.k = big/(1+big), small/(1+small)
        self.base = log_odds-.5*np.log1p(big), log_odds-.5*np.log1p(small)

    def draw(self, u, rng):
        # Conditional on a zero coefficient, the label is independent of
        # the observations. Otherwise use the prior normal density ratio.
        uniforms = rng.random(u.shape)
        wide = uniforms < self.p
        active = np.nonzero(u)
        logits = self.log_ratio+self.contrast*np.square(u[active])/self.small[active]
        wide[active] = uniforms[active] < np.exp(-np.logaddexp(0., -logits))
        return np.where(wide, *self.base), np.where(wide, *self.k)

    def location_weights(self, rows, partial, occupied):
        """Log weights for a joint draw of component and location."""
        scores = []
        for base, k, mass in zip(self.base, self.k, (self.p, 1-self.p)):
            value = np.log(mass)+base[rows]+.5*k[rows]*partial**2
            value[occupied] = -np.inf
            scores.append(value)
        return np.concatenate(scores, axis=1)
