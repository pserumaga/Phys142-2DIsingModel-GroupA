"""Statistical analysis of correlated Markov-chain time series.

* autocorrelation function via FFT
* integrated autocorrelation time with Sokal's automatic window
* error bars on means that account for autocorrelation
* blocked jackknife and blocked bootstrap for non-linear estimators
  (susceptibility, heat capacity, Binder cumulant)
"""
import numpy as np


def autocorr(x, max_lag=None):
    """Normalised autocorrelation function rho(t), t = 0..max_lag."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if max_lag is None:
        max_lag = n // 2
    y = x - x.mean()
    var = np.dot(y, y) / n
    if var == 0.0:
        rho = np.zeros(max_lag + 1)
        rho[0] = 1.0
        return rho
    nfft = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(y, nfft)
    acf = np.fft.irfft(f * np.conj(f), nfft)[: max_lag + 1] / n
    return acf / var


def tau_int(x, c=5.0):
    """Integrated autocorrelation time (in units of the sampling interval).

    tau_int(W) = 1/2 + sum_{t=1}^{W} rho(t), with W the smallest window such
    that W >= c * tau_int(W) (Sokal 1997). Convention: tau_int = 1/2 for
    uncorrelated data, so the effective number of samples is N / (2 tau_int).

    Returns (tau, W, ok) where ok is False if the window condition was never
    met or the series is shorter than 50 tau (the estimate is then unreliable
    and should be read as a rough lower bound).
    """
    x = np.asarray(x, dtype=float)
    rho = autocorr(x)
    taus = 0.5 + np.cumsum(rho[1:])
    W = np.arange(1, len(rho))
    hit = np.nonzero(W >= c * taus)[0]
    if len(hit) == 0:
        return float(taus[-1]), int(W[-1]), False
    k = hit[0]
    tau = float(max(taus[k], 0.5))
    # also require a run much longer than tau, otherwise the estimate is
    # dominated by a handful of rare events (e.g. sign flips of m)
    return tau, int(W[k]), bool(len(x) >= 50 * tau)


def tau_int_error(tau, W, n):
    """Madras-Sokal estimate of the statistical error on tau_int."""
    return tau * np.sqrt(2.0 * (2 * W + 1) / n)


def mean_with_error(x, tau=None):
    """Mean and its standard error including autocorrelation."""
    x = np.asarray(x, dtype=float)
    if tau is None:
        tau, _, _ = tau_int(x)
    n = len(x)
    err = np.sqrt(2.0 * tau * x.var(ddof=1) / n) if n > 1 else np.nan
    return x.mean(), err, tau


def _blocks(n, n_blocks):
    edges = np.linspace(0, n, n_blocks + 1).astype(int)
    return edges


def jackknife(func, *series, n_blocks=50):
    """Blocked jackknife estimate of func(*series).

    The time series are cut into n_blocks contiguous blocks; block length
    should be several tau_int so blocks are ~independent. func takes the same
    number of 1D arrays and returns a scalar.
    Returns (estimate, error).
    """
    n = len(series[0])
    n_blocks = min(n_blocks, n)
    edges = _blocks(n, n_blocks)
    full = func(*series)
    loo = np.empty(n_blocks)
    for b in range(n_blocks):
        mask = np.ones(n, dtype=bool)
        mask[edges[b]: edges[b + 1]] = False
        loo[b] = func(*(s[mask] for s in series))
    mean_loo = loo.mean()
    err = np.sqrt((n_blocks - 1) / n_blocks * np.sum((loo - mean_loo) ** 2))
    bias_corrected = n_blocks * full - (n_blocks - 1) * mean_loo
    return bias_corrected, err


def block_bootstrap(func, *series, n_blocks=50, n_boot=500, rng=None):
    """Blocked bootstrap: resample whole blocks with replacement.

    Returns (estimate on full data, bootstrap standard deviation)."""
    rng = np.random.default_rng() if rng is None else rng
    n = len(series[0])
    edges = _blocks(n, n_blocks)
    idx_blocks = [np.arange(edges[b], edges[b + 1]) for b in range(n_blocks)]
    vals = np.empty(n_boot)
    for k in range(n_boot):
        pick = rng.integers(0, n_blocks, n_blocks)
        idx = np.concatenate([idx_blocks[p] for p in pick])
        vals[k] = func(*(s[idx] for s in series))
    return func(*series), vals.std(ddof=1)


# ---------------------------------------------------------------------------
# Physical estimators (per spin). E and M are total energy / magnetisation.
# ---------------------------------------------------------------------------
def make_estimators(N, T):
    """Return dict of estimator functions acting on (E, M) series."""
    def chi_abs(E, M):          # chi = N/T (<m^2> - <|m|>^2)
        m = np.abs(M) / N
        return N / T * (np.mean(m * m) - np.mean(m) ** 2)

    def chi_signed(E, M):       # same with signed m (what Lab 12 used)
        m = M / N
        return N / T * (np.mean(m * m) - np.mean(m) ** 2)

    def heat_cap(E, M):         # C = (<E^2> - <E>^2) / (N T^2)
        return (np.mean(E * E) - np.mean(E) ** 2) / (N * T * T)

    def binder(E, M):           # U = 1 - <m^4> / (3 <m^2>^2)
        m2 = np.mean((M / N) ** 2)
        m4 = np.mean((M / N) ** 4)
        return 1.0 - m4 / (3.0 * m2 * m2)

    return {"chi": chi_abs, "chi_signed": chi_signed, "C": heat_cap, "U": binder}


def summarize(E, M, L, T, n_blocks=50):
    """All observables with autocorrelation-aware error bars for one chain."""
    N = L * L
    m = M / N
    e = E / N
    out = {}
    out["m"], out["m_err"], out["tau_m"] = mean_with_error(m)
    out["absm"], out["absm_err"], out["tau_absm"] = mean_with_error(np.abs(m))
    out["e"], out["e_err"], out["tau_e"] = mean_with_error(e)
    # block length must comfortably exceed tau; record how many tau per block
    taumax = max(out["tau_absm"], out["tau_e"])
    out["block_over_tau"] = len(E) / n_blocks / taumax
    for name, f in make_estimators(N, T).items():
        out[name], out[name + "_err"] = jackknife(f, E, M, n_blocks=n_blocks)
    out["n_samples"] = len(E)
    return out


# ---------------------------------------------------------------------------
# Exact results used as checks
# ---------------------------------------------------------------------------
TC = 2.0 / np.log(1.0 + np.sqrt(2.0))


def onsager_m(T):
    """Spontaneous magnetisation of the infinite 2D Ising model (Yang 1952)."""
    T = np.asarray(T, dtype=float)
    out = np.zeros_like(T)
    below = T < TC
    out[below] = (1.0 - np.sinh(2.0 / T[below]) ** -4) ** 0.125
    return out
