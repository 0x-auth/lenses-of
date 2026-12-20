"""Sanity-check each lens on signals with known properties."""
import numpy as np
from lenses import all_lenses, p_against_shuffles

rng = np.random.default_rng(515)
N = 2000

print(f"Validation on N={N} samples. Expected ranges below each row.")
print("=" * 95)
print(f"{'signal':<22}  {'cond H':>8}  {'λ':>8}  {'DFA α':>8}  {'spec H':>8}  {'persist H':>10}")
print("-" * 95)

signals = {}

# White noise: unpredictable step-to-step, no chaos, no scaling, flat spectrum
signals['white noise'] = rng.standard_normal(N)

# Pink noise (1/f) via FFT
freqs = np.fft.rfftfreq(N)
amp = np.where(freqs == 0, 0, 1 / np.sqrt(freqs + 1e-9))
phase = rng.uniform(0, 2 * np.pi, len(freqs))
signals['pink noise'] = np.fft.irfft(amp * np.exp(1j * phase), n=N)

# Brownian: cumulative sum of white, DFA α → 1.5
signals['brownian'] = np.cumsum(rng.standard_normal(N))

# Sine wave: perfectly predictable, periodic
t = np.arange(N) / 50
signals['sine'] = np.sin(2 * np.pi * t)

# Lorenz x-coordinate: deterministic chaos, positive Lyapunov
def lorenz(n, dt=0.01, s=10, r=28, b=8/3):
    x, y, z = 1., 1., 1.
    out = np.empty(n)
    for i in range(n):
        x += dt * s * (y - x)
        y += dt * (x * (r - z) - y)
        z += dt * (x * y - b * z)
        out[i] = x
    return out

signals['lorenz (chaos)'] = lorenz(N)

# Biased random walk (drift): DFA > 0.5
d = rng.standard_normal(N) + 0.05
signals['biased walk'] = np.cumsum(d)

for name, x in signals.items():
    r = all_lenses(x)
    print(f"{name:<22}  {r['conditional_entropy']:>8.3f}  {r['lyapunov']:>8.3f}  "
          f"{r['dfa']:>8.3f}  {r['spectral_entropy']:>8.3f}  {r['persistence_entropy']:>10.3f}")

print("-" * 95)
print()
print("Expected:")
print("  white noise    : cond H ≈ log2(8) = 3.0 (max);  λ ≤ 0;  DFA ≈ 0.5;  spec H ≈ 1 (max)")
print("  pink noise     : cond H < 3;  DFA ≈ 1.0 (pink);  spec H < 1")
print("  brownian       : cond H lower (next≈prev);  DFA ≈ 1.5;  spec H concentrated")
print("  sine           : cond H ≈ 0;  λ ≈ 0;  DFA irregular;  spec H ≈ 0 (one peak)")
print("  lorenz (chaos) : cond H low-mid;  λ > 0 (positive is the hallmark);  DFA mid")
print("  biased walk    : DFA > 0.5 toward 1.0+ depending on drift")

# Significance test: sine vs shuffled sine on conditional entropy.
# Shuffling destroys the one-step structure, so cond H jumps way up.
print()
print("Significance demo: conditional entropy on sine vs 19 shuffles")
val, p = p_against_shuffles(signals['sine'], 'conditional_entropy')
print(f"  real = {val:.3f},  p = {p:.3f}   (smallest possible p = 1/20 = 0.050)")
val, p = p_against_shuffles(signals['lorenz (chaos)'], 'lyapunov')
print(f"  Lorenz Lyapunov: real = {val:.3f},  p = {p:.3f}")
