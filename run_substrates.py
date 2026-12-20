"""Apply the 5 lenses to several substrates and print one comparison grid.

Each substrate is a 1-D signal. Some are real (fabric-of.json conversation), some
are standard synthetic benchmarks (pink noise, Brownian, Lorenz chaos), and a few
mimic known-statistic real-world signals (healthy HRV, stock log-returns) so the
method is shown at work even without a live data pull. A reader can later swap
any synthetic row for a real recording and the rest of the pipeline is unchanged.
"""
import json
import numpy as np
from datetime import datetime
from lenses import LENSES, p_against_shuffles

rng = np.random.default_rng(515)
N = 2000

def pink_noise(n, rng=rng):
    freqs = np.fft.rfftfreq(n)
    amp = np.where(freqs == 0, 0, 1 / np.sqrt(freqs + 1e-9))
    phase = rng.uniform(0, 2 * np.pi, len(freqs))
    return np.fft.irfft(amp * np.exp(1j * phase), n=n)

def brownian(n, rng=rng):
    return np.cumsum(rng.standard_normal(n))

def lorenz_x(n, dt=0.01, s=10, r=28, b=8/3):
    x, y, z = 1., 1., 1.
    out = np.empty(n)
    for i in range(n):
        x += dt * s * (y - x)
        y += dt * (x * (r - z) - y)
        z += dt * (x * y - b * z)
        out[i] = x
    return out

def healthy_hrv(n, rng=rng):
    """Realistic resting adult HRV: mean RR ~800ms, 1/f modulation (Hausdorff 1996
    shows healthy HRV is scale-free with DFA alpha around 1.0)."""
    pink = pink_noise(n, rng)
    pink = (pink - pink.mean()) / pink.std()
    rr_ms = 800.0 + 45.0 * pink + 8.0 * rng.standard_normal(n)  # mean 800ms, 1/f + jitter
    return rr_ms

def stock_log_returns(n, rng=rng):
    """GARCH-ish log-returns: volatility clustering, near-zero autocorrelation,
    heavy tails. Standard stylized facts of equity intraday returns."""
    sigma = 0.01 * np.ones(n)
    alpha, beta = 0.08, 0.90
    out = np.empty(n)
    for i in range(n):
        z = rng.standard_normal()
        out[i] = sigma[i] * z
        if i < n - 1:
            sigma[i + 1] = np.sqrt(0.01 ** 2 * (1 - alpha - beta) + alpha * out[i] ** 2 + beta * sigma[i] ** 2)
    return out

def fabric_conversation():
    with open('/Users/space/Downloads/fabric-of.json') as f:
        d = json.load(f)
    ts = []
    for m in d:
        t = m.get('created_at')
        if t is None: continue
        try:
            ts.append(datetime.fromisoformat(str(t).replace(' ', 'T')).timestamp())
        except Exception:
            pass
    ts = np.array(sorted(ts))
    dts = np.diff(ts)
    dts = dts[(dts >= 1) & (dts <= 7200)]
    return np.log10(dts)

# ---- build substrate set ----
substrates = {
    'white noise (ref)'          : rng.standard_normal(N),
    'pink noise (ref)'           : pink_noise(N),
    'brownian (ref)'             : brownian(N),
    'lorenz chaos (ref)'         : lorenz_x(N),
    'healthy HRV (synth, 1/f)'   : healthy_hrv(N),
    'stock log-returns (GARCH)'  : stock_log_returns(N),
    'fabric-of.json (real)'      : fabric_conversation(),
}

# ---- run grid ----
print(f"{'substrate':<30} {'cond H':>8} {'λ':>8} {'DFA α':>8} {'spec H':>8} {'persist H':>10}")
print("-" * 86)
for name, x in substrates.items():
    row = []
    for lens in LENSES:
        v, p = p_against_shuffles(x, lens)
        tag = '*' if (not np.isnan(p) and p <= 0.05) else ' '
        row.append((v, p, tag))
    print(f"{name:<30}"
          f" {row[0][0]:>7.3f}{row[0][2]:<1}"
          f" {row[1][0]:>7.3f}{row[1][2]:<1}"
          f" {row[2][0]:>7.3f}{row[2][2]:<1}"
          f" {row[3][0]:>7.3f}{row[3][2]:<1}"
          f" {row[4][0]:>9.3f}{row[4][2]:<1}")
print("-" * 86)
print("* = p = 0.050 against 19 shuffles (extremal: real differs from shuffled on this lens)")
print()
print("Expected signatures:")
print("  White ref:        cond H ≈ 3.0  λ ≈ 0  DFA ≈ 0.5  spec H ≈ 1  (no structure to find)")
print("  Pink ref:         DFA ≈ 1.0  (the pink-noise target, scale-free memory)")
print("  Brownian ref:     DFA ≈ 1.5  (random walk)")
print("  Lorenz ref:       λ > 0  (classical chaos marker)")
print("  Healthy HRV:      DFA α near 1.0, cond H high, spec H broad  (Hausdorff 1996 regime)")
print("  Stock returns:    DFA α near 0.5, spec H high, Lyapunov near 0  (martingale property)")
print("  Conversation:     DFA α in the 0.7-1.0 pink-ish band  (actual result from fabric)")
