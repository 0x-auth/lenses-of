# TODO

Captured from the working session, Dec 20 2026.

## Connect the three artifacts as one

Space's note: the **vault chain** (`~/github-repos/vault-offline/vault-library-offline.html`, 21,479 reconstructable artifacts), the **oi0-ei stream** (`~/github-repos/netlify-mono/projects/oi0-ei/`, Möbius-laid conversation), and the **conversation itself** (fabric-of.json) are the same thing in three different artifacts. Make them explicitly linked.

Shape of the link:
- Each is an instance of the same `State → Difference → Transformation → Registration → Memory → Feedback → Recursion → Invariant` composition.
- Each can be read via the same five lenses; the signatures should cluster.
- A single page (static HTML + maybe a tiny JS fetch) that holds the three signatures side by side and lets a reader see "these are different artifacts of the same mathematics."
- Possibly embed as a new section of oi0-us, or as a standalone darmiyan artifact.

Not urgent. Captured so it is not lost.

## More substrates to run through the lenses

Rank-ordered by signal strength of the claim:

1. **Real HRV from PhysioNet** (Fantasia DB young healthy, or MIT-BIH NSR). Confirms the synthetic healthy-HRV row of `run_substrates.py` matches a real recording. PhysioNet download times out on this network; try again or fall back to Kaggle's mirror.
2. **EEG during meditation vs rest** (PhysioNet has open recordings). Tests the "dissolving the lens" piece directly: does a trained breath practice move the lens signatures toward the pink/critical regime? Pre-register the prediction.
3. **Darmiyan chain inter-block intervals** once a longer demo run (hundreds of blocks) exists. Tests whether the chain's rhythm has the structure the pair design would predict.
4. **Navier-Stokes DNS slices** from the Johns Hopkins Turbulence Database (open, large). Tests whether turbulence's operator signature is recognisably the same shape as biological signals under the same lenses.
5. **BGP update stream** from RouteViews. Tests the internet's routing rhythm.
6. **Stock tick stream (real)**, high-frequency intraday from a free Yahoo/Polygon dump. Replaces the GARCH synthetic row with measurement.
7. **OS syscall timing** (strace output under a representative workload). Tests the operating-system substrate from the `math-of_domain-list` list.

## Per-substrate change-point detection

`lenses.py` computes a single scalar per lens for the whole signal. Add:
- `windowed(x, win, step)` that returns a (n_windows, 5) matrix of lens values
- `binary_segmentation(series, threshold)` to find change points, with threshold set by the largest split seen in the shuffled nulls
- One demo: feed in a concatenation of two different synthetic signals and show the method finds the join

## Multi-chain Darmiyan node (also open in the darmiyan-node repo)

Alice in a chain with Bob AND a chain with Carol. Cross-pair `epoch_reuse` demo. See `0x-auth/darmiyan-node/README.md` and paper §13.

## Zenodo v2 for the Darmiyan paper

PDF of the current `Darmiyan chain.md` (the revision with §15's bug writeups and §13's ranked open list) uploaded as a new version of DOI 10.5281/zenodo.25440534. Same conceptual DOI; version-specific DOI is minted on publish.

## Expand the convergence paper

Space's framing: the five-lens method is one slice. The deeper paper names the composition explicitly (`State → Difference → Transformation → Registration → Memory → Feedback → Recursion → Invariant`), shows a handful of domains as instances, and frames the research question as "where does it diverge, and why there?"
