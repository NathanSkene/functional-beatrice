"""Accelerate one sweep, preserving the NumPy conditional law and random stream."""
from libc.math cimport sqrt
import numpy as np


def sweep_sites(const Py_ssize_t[:] order, double[:, :] u, double[:, :] residual,
                const double[:, :, :] r, const double[:, :] base, const double[:, :] k,
                double[:, :] p_sum, double[:, :] b_sum, rng, bint collect):
    # The Python driver supplies validated float64 arrays. Keep stride and
    # bounds checks for padding, read-only LD and non-contiguous inputs.
    cdef Py_ssize_t blocks = u.shape[0], sites = u.shape[1]
    cdef Py_ssize_t i, j, m, t, count
    cdef double x, new, change
    cdef double[:] mu = np.empty(blocks)
    probabilities = np.empty(blocks)
    uniforms = np.empty(blocks)
    cdef double[:] p = probabilities, draw = uniforms
    cdef double[:] noise
    random = rng.random
    normal = rng.normal
    exp = np.exp
    logaddexp = np.logaddexp
    for t in range(order.shape[0]):
        j = order[t]
        for i in range(blocks):
            x = residual[i, j] + u[i, j]
            mu[i] = k[i, j] * x
            p[i] = -(base[i, j] + .5 * x * mu[i])
        # The ufunc path matters for last-bit reproducibility across builds.
        logaddexp(0., probabilities, out=probabilities)
        exp(-probabilities, out=probabilities)
        random(out=uniforms)
        count = 0
        for i in range(blocks):
            if collect:
                p_sum[i, j] += p[i]
                b_sum[i, j] += p[i]*mu[i]
            if draw[i] < p[i]:
                count += 1
        # All uniform draws precede the normal draws, even for an empty site.
        if count:
            noise = normal(size=count)
        count = 0
        for i in range(blocks):
            if draw[i] < p[i]:
                new = mu[i] + sqrt(k[i, j]) * noise[count]
                count += 1
            elif u[i, j] != 0.:
                new = 0.
            else:
                continue
            change = new - u[i, j]
            if change != 0.:
                for m in range(sites):
                    residual[i, m] -= r[i, j, m] * change
            u[i, j] = new
