"""
Five lenses for a 1D signal. Each returns one scalar.
Spec is from Space's dec-20 note, using only his tested quantities.

  conditional_entropy   : H(next | previous), binned into quantiles
  lyapunov              : largest Lyapunov exponent via Rosenstein nearest-neighbour divergence
  dfa                   : detrended fluctuation analysis exponent alpha
  spectral_entropy      : normalized Shannon entropy of the Hann-windowed power spectrum
  persistence_entropy   : 0-dim persistent homology via minimum spanning tree over the state cloud
"""
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform


# ----------------------------- shared helpers -----------------------------
def _quantile_bin(x: np.ndarray, k: int = 8) -> np.ndarray:
    """Bin values into k equal-count quantiles. Returns integer labels in [0, k)."""
    q = np.linspace(0, 1, k + 1)
    edges = np.quantile(x, q)
    edges[0] -= 1e-12
    edges[-1] += 1e-12
    return np.clip(np.searchsorted(edges, x, side='right') - 1, 0, k - 1)


def _autocorr_lag(x: np.ndarray, threshold: float = 1 / np.e) -> int:
    """Lag at which the normalized autocorrelation first falls below threshold."""
    x = x - x.mean()
    denom = (x * x).sum()
    if denom == 0:
        return 1
    n = len(x)
    for lag in range(1, min(n // 4, 200)):
        num = (x[:-lag] * x[lag:]).sum()
        if num / denom < threshold:
            return lag
    return 1


def _delay_embed(x: np.ndarray, dim: int, lag: int) -> np.ndarray:
    """Takens-style delay embedding. Returns (N - (dim-1)*lag, dim) array."""
    N = len(x) - (dim - 1) * lag
    if N <= 0:
        raise ValueError("signal too short for this embedding")
    return np.stack([x[i * lag : i * lag + N] for i in range(dim)], axis=1)


# ----------------------------- 1. conditional entropy -----------------------------
def conditional_entropy(x: np.ndarray, k: int = 8) -> float:
    """H(next | previous) in bits, with k-quantile binning. Range: [0, log2(k)]."""
    s = _quantile_bin(np.asarray(x, dtype=float), k)
    prev, nxt = s[:-1], s[1:]
    joint = np.zeros((k, k))
    for p, n in zip(prev, nxt):
        joint[p, n] += 1
    joint /= joint.sum()
    marg_prev = joint.sum(axis=1, keepdims=True)
    # H(Y|X) = sum_x p(x) * H(Y|X=x) = -sum_{x,y} p(x,y) log(p(y|x))
    with np.errstate(divide='ignore', invalid='ignore'):
        cond = np.where(marg_prev > 0, joint / marg_prev, 0)
        logs = np.where(cond > 0, np.log2(cond), 0)
    return float(-(joint * logs).sum())


# ----------------------------- 2. Lyapunov (Rosenstein) -----------------------------
def lyapunov(x: np.ndarray, dim: int = 6, max_t: int = 30) -> float:
    """Rosenstein's largest Lyapunov exponent estimator.
    Positive -> chaotic divergence; zero -> critical; negative -> contracting."""
    x = np.asarray(x, dtype=float)
    lag = max(1, _autocorr_lag(x))
    try:
        emb = _delay_embed(x, dim, lag)
    except ValueError:
        return float('nan')
    N = emb.shape[0]
    if N < max_t + dim + 10:
        return float('nan')
    D = squareform(pdist(emb))
    np.fill_diagonal(D, np.inf)
    # Enforce Theiler window: ignore temporally close neighbours
    theiler = max(dim * lag, 10)
    for i in range(N):
        lo, hi = max(0, i - theiler), min(N, i + theiler + 1)
        D[i, lo:hi] = np.inf
    nn = np.argmin(D, axis=1)
    # Mean log-divergence over time
    div = []
    for t in range(1, max_t + 1):
        pairs = [(i, nn[i]) for i in range(N - t) if nn[i] + t < N]
        if not pairs:
            break
        d = [np.linalg.norm(emb[i + t] - emb[j + t]) for i, j in pairs]
        d = [v for v in d if v > 0]
        if not d:
            break
        div.append(np.mean(np.log(d)))
    if len(div) < 5:
        return float('nan')
    # Fit slope over the initial linear region (first half)
    k = max(5, len(div) // 2)
    t_arr = np.arange(1, k + 1)
    slope = np.polyfit(t_arr, div[:k], 1)[0]
    return float(slope)


# ----------------------------- 3. DFA -----------------------------
def dfa(x: np.ndarray, min_box: int = 8) -> float:
    """Detrended fluctuation analysis exponent alpha.
      0.5 = white noise; 1.0 = pink (1/f); 1.5 = Brownian."""
    x = np.asarray(x, dtype=float)
    y = np.cumsum(x - x.mean())
    N = len(y)
    scales = np.unique(np.round(np.logspace(np.log10(min_box), np.log10(N // 4), 20)).astype(int))
    fluct = []
    for s in scales:
        if s < 4 or s > N // 2:
            continue
        nseg = N // s
        reshaped = y[: nseg * s].reshape(nseg, s)
        t = np.arange(s)
        local = []
        for seg in reshaped:
            p = np.polyfit(t, seg, 1)
            trend = np.polyval(p, t)
            local.append(np.mean((seg - trend) ** 2))
        fluct.append((s, np.sqrt(np.mean(local))))
    if len(fluct) < 4:
        return float('nan')
    s_arr = np.array([f[0] for f in fluct])
    F_arr = np.array([f[1] for f in fluct])
    valid = F_arr > 0
    if valid.sum() < 4:
        return float('nan')
    slope = np.polyfit(np.log(s_arr[valid]), np.log(F_arr[valid]), 1)[0]
    return float(slope)


# ----------------------------- 4. spectral entropy -----------------------------
def spectral_entropy(x: np.ndarray) -> float:
    """Normalized Shannon entropy of the Hann-windowed power spectrum.
      0 = pure tone; 1 = white noise."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    w = np.hanning(len(x))
    X = np.fft.rfft(x * w)
    P = np.abs(X) ** 2
    P = P[1:]  # drop DC
    if P.sum() == 0:
        return float('nan')
    p = P / P.sum()
    H = -np.sum(p[p > 0] * np.log2(p[p > 0]))
    Hmax = np.log2(len(p))
    return float(H / Hmax) if Hmax > 0 else float('nan')


# ----------------------------- 5. persistence entropy -----------------------------
def persistence_entropy(x: np.ndarray, dim: int = 3) -> float:
    """0-dim persistent homology via minimum spanning tree.
    Shannon entropy of the (normalized) MST edge weights, which are exactly
    the death scales of connected components in the state-cloud filtration."""
    x = np.asarray(x, dtype=float)
    lag = max(1, _autocorr_lag(x))
    try:
        emb = _delay_embed(x, dim, lag)
    except ValueError:
        return float('nan')
    # Subsample for tractability on large clouds
    N = emb.shape[0]
    if N > 1500:
        idx = np.random.default_rng(0).choice(N, 1500, replace=False)
        emb = emb[idx]
    D = squareform(pdist(emb))
    mst = minimum_spanning_tree(D).toarray()
    weights = mst[mst > 0]
    if len(weights) == 0:
        return float('nan')
    p = weights / weights.sum()
    H = -np.sum(p * np.log2(p))
    Hmax = np.log2(len(p))
    return float(H / Hmax) if Hmax > 0 else float('nan')


# ----------------------------- all five at once -----------------------------
LENSES = {
    'conditional_entropy': conditional_entropy,
    'lyapunov': lyapunov,
    'dfa': dfa,
    'spectral_entropy': spectral_entropy,
    'persistence_entropy': persistence_entropy,
}


def all_lenses(x: np.ndarray) -> dict:
    return {name: fn(x) for name, fn in LENSES.items()}


# ----------------------------- shuffled-null significance -----------------------------
def p_against_shuffles(x: np.ndarray, lens_name: str, n_shuffles: int = 19, seed: int = 42) -> tuple:
    """Return (value, p). p = rank of real among shuffles / (n_shuffles + 1).
    Smallest possible p = 1/(n+1) ≈ 0.05 for n=19."""
    fn = LENSES[lens_name]
    real = fn(x)
    if np.isnan(real):
        return real, float('nan')
    rng = np.random.default_rng(seed)
    shuffles = []
    x_arr = np.asarray(x)
    for _ in range(n_shuffles):
        y = x_arr.copy()
        rng.shuffle(y)
        v = fn(y)
        if not np.isnan(v):
            shuffles.append(v)
    if not shuffles:
        return real, float('nan')
    shuffles = np.array(shuffles)
    # Two-sided: is real an extremum of {real} ∪ shuffles?
    all_vals = np.concatenate([[real], shuffles])
    rank_from_low = (all_vals <= real).sum()  # 1..n+1
    rank_from_high = (all_vals >= real).sum()
    rank = min(rank_from_low, rank_from_high)
    return real, float(rank / (n_shuffles + 1))
