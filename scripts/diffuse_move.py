"""Auxiliary-variable move for occupied spike-and-slab blocks."""
import numpy as np


def refresh(u, residual, r, z, base, k, rng):
    """Mark an active index or a blank and integrate all active coefficients.

    For K > 0 each of K+1 marks has probability 1/(K+1). Conditional
    on the remaining indices, choose blank or one available location by
    Gaussian marginal likelihood, then sample the coefficients jointly.
    The empty configuration is outside this kernel and is reached by
    the single-site sweeps. All updates here preserve the same posterior.
    """
    k = np.broadcast_to(k, u.shape)
    block, col = np.nonzero(u)
    if not block.size:
        return
    rows, start, count = np.unique(block, return_index=True, return_counts=True)
    mark = rng.integers(count+1)
    size = count-(mark < count)
    for h in np.unique(size):
        # An identity step based only on the conditioning set limits the
        # cost of the auxiliary move. The single-site sweep has no cap.
        if h > 12:
            continue
        take = size == h
        i = rows[take]
        a = np.arange(len(i))
        ind = np.arange(h)[None, :]
        keep = col[start[take, None]+ind+(ind >= mark[take, None])]
        precision = 1/k[i]
        partial = z[i]
        logp = base[i].copy()
        if h:
            cross = r[i[:, None], keep]
            gram = cross[a[:, None, None], np.arange(h)[None, :, None], keep[:, None, :]]
            cov = np.linalg.inv(gram+(precision[a[:, None], keep]-1)[:, :, None]*np.eye(h))
            proj = cov @ cross
            precision = precision - np.sum(proj*cross, axis=1)
            partial -= np.einsum('ij,ijk->ik', z[i[:, None], keep], proj)
            logp[a[:, None], keep] = -np.inf
        # base already includes the singleton determinant penalty.
        logp += .5*(partial**2/precision-np.log(precision*k[i]))
        logp -= np.log(h+2)
        blank = -np.log(h+1) if h else -np.inf
        weights = np.column_stack((logp, np.full(len(i), blank)))
        cdf = np.cumsum(np.exp(weights-weights.max(1, keepdims=True)), axis=1)
        cdf /= cdf[:, -1:]
        pos = (cdf <= rng.random((len(i), 1))).sum(axis=1)
        empty = pos == u.shape[1]
        pos[empty] = 0
        var = 1/precision[a, pos]
        added = partial[a, pos]*var+np.sqrt(var)*rng.normal(size=len(i))
        added[empty] = 0
        u[i] = 0
        u[i, pos] = added
        residual[i] = z[i]-added[:, None]*r[i, pos]
        if h:
            rhs = residual[i[:, None], keep]
            effect = (cov @ rhs[..., None] +
                      np.linalg.cholesky(cov) @ rng.normal(size=(len(i), h, 1)))
            u[i[:, None], keep] = effect[..., 0]
            residual[i] -= np.einsum('ij,ijk->ik', effect[..., 0], cross)
