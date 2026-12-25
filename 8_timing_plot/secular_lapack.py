"""
Roots of the secular equation  f(lam) = 1 + sigma * sum_j u_j^2/(x_j - lam) = 0   with LAPACK's dlaed4
(the routine used inside LAPACK's divide-and-conquer eigensolver dstedc/dsyevd).
dlaed4 solves   1 + rho * sum_j z_j^2/(d_j - lam) = 0,   d ascending, rho > 0, ||z||_2 = 1,
one root at a time, and also returns delta_j = d_j - lam (accurate to relative precision, even for roots next to a pole).
SciPy does not expose dlaed4, so it is called through ctypes (symbol name depends on the build: 'scipy_dlaed4_' in the SciPy wheels,
'dlaed4_' in a system LAPACK; edit _load() if needed).
"""
import ctypes, glob, os
import numpy as np


def _load():
    import scipy
    base = os.path.dirname(os.path.dirname(scipy.__file__))
    cands = glob.glob(os.path.join(base, 'scipy.libs', '*openblas*')) + glob.glob(os.path.join(base, 'numpy.libs', '*openblas*'))
    for path in cands + ['liblapack.so.3', 'libopenblas.so.0', 'liblapack.dylib']:
        try:
            L = ctypes.CDLL(path)
        except OSError:
            continue
        for name in ('scipy_dlaed4_', 'dlaed4_'):
            if hasattr(L, name):
                return getattr(L, name)
    raise RuntimeError("dlaed4 not found: use a system LAPACK (liblapack.so.3) or the bisection/Newton fallback")


_dlaed4 = _load()
_i = ctypes.POINTER(ctypes.c_int); _d = ctypes.POINTER(ctypes.c_double)


def dlaed4(d, z, rho):
    """all n roots of 1 + rho sum z_j^2/(d_j - lam) = 0 (d ascending, rho>0, ||z||=1).
    Returns lam (n,) and Delta (n, n) with Delta[:, i] = d - lam_i."""
    d = np.ascontiguousarray(d, float); z = np.ascontiguousarray(z, float); n = len(d)
    lam = np.empty(n); Delta = np.empty((n, n)); delta = np.empty(n)
    nn = ctypes.c_int(n); rho_c = ctypes.c_double(rho); dl = ctypes.c_double(); info = ctypes.c_int()
    for i in range(n):
        ii = ctypes.c_int(i + 1)                       # Fortran index
        _dlaed4.restype = None
        _dlaed4(ctypes.byref(nn), ctypes.byref(ii), d.ctypes.data_as(_d), z.ctypes.data_as(_d), delta.ctypes.data_as(_d),
                ctypes.byref(rho_c), ctypes.byref(dl), ctypes.byref(info))
        if info.value != 0: raise RuntimeError(f"dlaed4 failed for root {i + 1}, info={info.value}")
        lam[i] = dl.value; Delta[:, i] = delta
    return lam, Delta


def secular_roots(x, u, sigma):
    """Eigenvalues of diag(x) + sigma u u^T (x ascending): roots of f. Returns lam (ascending) and Delta with Delta[:, k] = x - lam_k
    (computed from the shifted data, accurate also next to poles) for building the eigenvectors  v_k ~ u / Delta[:, k]."""
    x = np.asarray(x, float); u = np.asarray(u, float); nu = np.linalg.norm(u); z = u/nu
    if sigma > 0:
        lam, Delta = dlaed4(x, z, sigma*nu**2)
        return lam, Delta
    # sigma < 0: work with -A = diag(-x) + |sigma| u u^T, ascending order = reversed
    mu, D2 = dlaed4(-x[::-1], z[::-1], -sigma*nu**2)   # D2[:, k] = (-x_rev) - mu_k
    lam = -mu[::-1]
    Delta = -(D2[::-1, ::-1])                          # x_j - lam_k = -[(-x_j) - (-lam_k)]
    return lam, Delta


if __name__ == "__main__":
    rng = np.random.default_rng(1); n = 300
    x = np.sort(rng.uniform(1, 100, n)); u = rng.standard_normal(n)
    for sigma in (-5.0, 5.0):
        A = np.diag(x) + sigma*np.outer(u, u); ref = np.linalg.eigvalsh(A)
        lam, Delta = secular_roots(x, u, sigma)
        V = u[:, None]/Delta; V /= np.linalg.norm(V, axis=0)
        print(f"sigma={sigma:+}: max|lam-eigvalsh|={np.abs(lam-ref).max():.2e}  orthogonality={np.abs(V.T@V-np.eye(n)).max():.2e}  resid={np.abs(A@V-V*lam).max():.2e}")
