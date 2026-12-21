# lenses-of

Five lenses for a signal. Each returns one scalar. Apply the same five to any substrate (conversation, HRV, stock returns, OS traces, Navier-Stokes DNS, the inter-block intervals of a blockchain), get a 5-number signature, compare substrates by their signatures.

The claim the lenses are built to test is simple: **the same mathematical composition appears across unrelated domains, and the divergences are where the research is**. Not that every substrate is identical; that where they diverge, you can see it in a specific lens and say why.

## The five lenses

| lens | tested quantity | reads |
|---|---|---|
| information theory | `H(next \| previous)` on quantile-binned signal | one-step predictability |
| dynamical systems | largest Lyapunov exponent (Rosenstein) | sensitivity to initial conditions |
| fractal analysis | detrended fluctuation analysis exponent α | long-range scaling memory |
| spectral analysis | normalised Shannon entropy of Hann-windowed power | frequency distribution |
| topological analysis | persistence entropy via MST over delay-embedded cloud | attractor shape |

One deliberate drop from the original six (differential geometry / turning angle in reconstructed state space) because it is redundant with Lyapunov on the sensitivity side and persistence on the shape side, and its single number is parameter-sensitive in a way the others are not.

## Significance protocol

For each lens, compute the real value, compute 19 shuffled-null values (the signal's own samples in random order), rank the real value among the 20 totals. `p = min(rank_from_low, rank_from_high) / 20`. Smallest achievable `p = 1/20 = 0.050`. Non-parametric. No distributional assumption. If the real value is extremal, `*` marks it.

For change-point detection per lens: compute the lens in consecutive windows, split by binary segmentation, threshold the split by the largest split seen in the shuffled nulls. A proof that fires on honest input is worse than no proof; this protocol refuses the usual false-positive trap of change-point detection.

## Install and run

```
pip install numpy scipy
python3 validate.py              # synthetic reference signals
python3 run_fabric.py            # real conversation stream from fabric-of.json
python3 run_substrates.py        # 7-substrate comparison grid
```

## Current results

`run_substrates.py` produces (seed 515, N=2000):

```
substrate                        cond H        λ    DFA α   spec H  persist H
--------------------------------------------------------------------------------------
white noise (ref)                2.981    0.045    0.460    0.939      0.980
pink noise (ref)                 2.378*   0.012*   0.987*   0.684*     0.982
brownian (ref)                   0.593*   0.100*   1.512*   0.299*     0.983*
lorenz chaos (ref)               0.511*   0.049    1.346*   0.480*     0.957*
healthy HRV (synth, 1/f)         2.450*   0.010*   0.943*   0.794*     0.983*
stock log-returns (GARCH)        2.972*   0.046    0.453*   0.940      0.973*
fabric-of.json (real)            2.938*   0.054*   0.737*   0.864*     0.978*
```

The real conversation stream lands at DFA α = 0.737, between the HRV pink regime (0.94) and the stock-returns white regime (0.45). That is the critical boundary the body of this project cares about.

## Related

- The paper the method tests: "Dissolving the lens" (local HTML, author's December 2026 draft) proposes that solidified lenses are contractions with eigenvalues inside the unit circle, and dissolution means restoring `|λ| = 1` by resonant drive. The five lenses are the operational test of that claim.
- The domain list this repo demonstrates: `/Users/space/Downloads/extras/domain-list_math-of.md`, 16 domains reduced to one composition `State → Difference → Transformation → Registration → Memory → Feedback → Recursion → Invariant`. The lenses pick particular nodes of that composition to measure.
- The Darmiyan chain paper (Zenodo DOI 10.5281/zenodo.25440534) is the Registration node of the same composition, running as an artifact.
- `~/Downloads/home/five/` holds the Five Pieces (Home, Three Clocks, Five Ticks, Golden Turn, Prestige): the five modes of the composition at the attractor level, which the five lenses measure the signature of.

## License

MIT.

Primitives follow standard references: Rosenstein 1993 (Lyapunov), Peng 1994 (DFA), Hausdorff 1996 (HRV characterisation).

## words_of_space.py — the chain+stream applied to a personal corpus
Takes a ChatGPT/Claude-style conversation export (default `~/Downloads/fabric-of.json`) and produces three streams per user message:
- Registration: OIO byte-encoding from `oi0-ei/between.html`, invertible.
- Meaning: TF-IDF + TruncatedSVD, 128-dim semantic vector, local compute.
- Trajectory: the sequence of embeddings over time, 1D-projected for the five lenses.

Outputs under `words_of_space/` are **gitignored** because they contain the users own text. Clone, point at your own export, run.

Labels are controlled by env vars `LENS_PERSONAL_KEYS` and `LENS_WORK_KEYS` (comma-separated).
