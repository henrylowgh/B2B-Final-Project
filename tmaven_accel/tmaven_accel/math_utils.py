"""Special math functions (Numba-compiled) and fast analytical Markov-chain ACF."""

from math import lgamma
import numpy as np
import numba as nb


@nb.vectorize([nb.float64(nb.float64)], cache=True)
def gammaln(x):
    return lgamma(x)


@nb.vectorize([nb.float64(nb.float64)], cache=True)
def psi(x):
    """Cephes digamma function (matches tMAVEN's numba_math.psi)."""
    A0 = 8.33333333333333333333e-2
    A1 = -2.10927960927960927961e-2
    A2 = 7.57575757575757575758e-3
    A3 = -4.16666666666666666667e-3
    A4 = 3.96825396825396825397e-3
    A5 = -8.33333333333333333333e-3
    A6 = 8.33333333333333333333e-2

    if x <= 10.0 and x == np.floor(x) and x >= 1.0:
        y = 0.0
        n = int(np.floor(x))
        for i in range(1, n):
            y += 1.0 / i
        y -= 0.577215664901532860606512090082402431
        return y
    else:
        s = x
        w = 0.0
        while s < 10.0:
            w += 1.0 / s
            s += 1.0
        z = 1.0 / (s * s)
        poly = (((((A0 * z + A1) * z + A2) * z + A3) * z + A4) * z + A5) * z + A6
        return np.log(s) - (0.5 / s) - z * poly - w


@nb.njit(cache=True)
def psi_scalar(x):
    """Scalar digamma for fast use inside njit kernels."""
    A0 = 8.33333333333333333333e-2
    A1 = -2.10927960927960927961e-2
    A2 = 7.57575757575757575758e-3
    A3 = -4.16666666666666666667e-3
    A4 = 3.96825396825396825397e-3
    A5 = -8.33333333333333333333e-3
    A6 = 8.33333333333333333333e-2

    if x <= 10.0 and x == np.floor(x) and x >= 1.0:
        y = 0.0
        n = int(np.floor(x))
        for i in range(1, n):
            y += 1.0 / i
        return y - 0.577215664901532860606512090082402431
    s = x
    w = 0.0
    while s < 10.0:
        w += 1.0 / s
        s += 1.0
    z = 1.0 / (s * s)
    poly = (((((A0 * z + A1) * z + A2) * z + A3) * z + A4) * z + A5) * z + A6
    return np.log(s) - (0.5 / s) - z * poly - w


@nb.vectorize([nb.float64(nb.float64)], cache=True)
def trigamma(q):
    """Cephes trigamma function (matches tMAVEN's numba_math.trigamma)."""
    A = (
        12.0, -720.0, 30240.0, -1209600.0, 47900160.0, -1.8924375803183791606e9,
        7.47242496e10, -2.950130727918164224e12, 1.1646782814350067249e14,
        -4.5979787224074726105e15, 1.8152105401943546773e17, -7.1661652561756670113e18,
    )
    macheps = 2.22044604925e-16
    if q <= 0.0:
        if q == np.floor(q):
            return np.nan
        return np.inf
    if q > 1e8:
        return (1.0 + 0.5 / q) / q
    s = q ** (-2.0)
    a = q
    i = 0
    b = 0.0
    while (i < 9) or (a <= 9.0):
        i += 1
        a += 1.0
        b = a ** (-2.0)
        s += b
        if np.abs(b / s) < macheps:
            return s
    w = a
    s += b * w
    s -= 0.5 * b
    a = 1.0
    k = 0.0
    for idx in range(12):
        a *= 2.0 + k
        b /= w
        t = a * b / A[idx]
        s = s + t
        if np.abs(t / s) < macheps:
            return s
        k += 1.0
        a *= 2.0 + k
        b /= w
        k += 1.0
    return s


@nb.vectorize([nb.float64(nb.float64)], cache=True)
def invpsi(y):
    """Minka Appendix C inverse digamma."""
    if y >= -2.22:
        x = np.exp(y) + 0.5
    else:
        x = -1.0 / (y - psi_scalar(1.0))
    for _ in range(5):
        x = x - (psi_scalar(x) - y) / trigamma(x)
    return x


@nb.njit(cache=True)
def dkl_dirichlet(p, q):
    phat = np.sum(p)
    qhat = np.sum(q)
    dkl = lgamma(phat) - lgamma(qhat)
    for i in range(p.size):
        dkl -= lgamma(p[i]) - lgamma(q[i])
        dkl += (p[i] - q[i]) * (psi_scalar(p[i]) - psi_scalar(phat))
    return dkl


@nb.njit(cache=True)
def rev_eye(n):
    return np.ones((n, n)) - np.eye(n)


@nb.njit(cache=True)
def steady_state(tmatrix):
    """Exact stationary distribution of row-stochastic transition matrix A (A^T pi = pi)."""
    K = tmatrix.shape[0]
    A = np.zeros((K, K), dtype=np.float64)
    for i in range(K):
        s = 0.0
        for j in range(K):
            s += tmatrix[i, j]
        for j in range(K):
            A[i, j] = tmatrix[i, j] / s
    # Power iteration / linear solve: solve (A^T - I) pi = 0 with sum(pi)=1
    M = A.T - np.eye(K)
    M[K - 1, :] = 1.0
    b = np.zeros(K, dtype=np.float64)
    b[K - 1] = 1.0
    # Fallback to power iteration if nearly singular (e.g. disconnected static het)
    det_check = np.abs(np.linalg.det(M))
    if det_check > 1e-14:
        pi = np.linalg.solve(M, b)
        if np.all(pi >= -1e-12):
            pi = np.maximum(pi, 0.0)
            return pi / np.sum(pi)
    # Power iteration matching tmaven_paper's acf.py fallback
    v = np.ones(K, dtype=np.float64) / K
    for _ in range(50000):
        v_new = A.T @ v
        if np.max(np.abs(v_new - v)) < 1e-14:
            return v_new / np.sum(v_new)
        v = v_new
    return v / np.sum(v)


@nb.njit(cache=True)
def gen_mc_acf_fast(tau, nsteps, tmatrix, mu, var, ppi=None):
    """O(K^2 * nsteps) analytical normalized ACF of a discrete-time HMM.

    Replaces tmaven_paper's O(K^5 * nsteps * log(nsteps)) triple-loop matrix_power version.
    If `ppi` is provided and `tmatrix` is block-disconnected (static heterogeneity),
    `ppi` is used as the initial/stationary weighting; otherwise stationary distribution of `tmatrix`.
    """
    K = tmatrix.shape[0]
    A = np.empty((K, K), dtype=np.float64)
    for i in range(K):
        s = 0.0
        for j in range(K):
            s += tmatrix[i, j]
        for j in range(K):
            A[i, j] = tmatrix[i, j] / s

    if ppi is not None:
        pinf = ppi / np.sum(ppi)
    else:
        pinf = steady_state(A)

    mubar = 0.0
    for i in range(K):
        mubar += pinf[i] * mu[i]
    mm = mu - mubar

    # E[y_0 y_k] = sum_i pinf[i] * mm[i] * (A^k @ mm)[i]
    # Propagate v_k = A^k @ mm iteratively in O(K^2) per lag step!
    E_y0yt = np.zeros(nsteps, dtype=np.float64)
    v = mm.copy()
    w = pinf * mm
    for k in range(nsteps):
        s = 0.0
        for i in range(K):
            s += w[i] * v[i]
        E_y0yt[k] = s
        if k + 1 < nsteps:
            v_next = np.zeros(K, dtype=np.float64)
            for i in range(K):
                acc = 0.0
                for j in range(K):
                    acc += A[i, j] * v[j]
                v_next[i] = acc
            v = v_next

    for i in range(K):
        E_y0yt[0] += var[i] * pinf[i]
    E_y0yt /= E_y0yt[0]

    t = tau * np.arange(nsteps)
    return t, E_y0yt


@nb.njit(cache=True)
def gen_mc_acf_orig(tau, nsteps, tmatrix, mu, var, ppi):
    """Exact original gen_mc_acf from tmaven_paper/analyse/acf.py."""
    nstates = tmatrix.shape[0]
    pi0 = np.eye(nstates)
    tmin = tmatrix.min()
    if tmin < 1e-12:
        tmin = 1e-12
    pinf = np.linalg.matrix_power(tmatrix.T, 100 * int(1.0 / tmin))[:, 0]
    mubar = (pinf * mu).sum()
    mm = mu - mubar
    E_y0yt = np.zeros(nsteps)
    for i in range(nstates):
        for j in range(nstates):
            for k in range(nsteps):
                E_y0yt[k] += (
                    mm[i]
                    * mm[j]
                    * (np.dot(np.linalg.matrix_power(tmatrix.T, k), pi0[i])[j])
                    * pinf[i]
                )
    for i in range(nstates):
        E_y0yt[0] += var[i] * pinf[i]
    E_y0yt /= E_y0yt[0]
    t = tau * np.arange(nsteps)
    return t, E_y0yt
