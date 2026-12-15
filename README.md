# Predicting Bond Cleavage in Tandem Mass Spectrometry from Molecular Fingerprints
 
CS 166 (Computational Systems Biology) course project.
 
**Status: work in progress.** Preliminary results only. 

## What this is
 
Given a molecule and a measured MS/MS spectrum, predict which bonds break. We enumerate candidate
fragments by cleaving bonds in the precursor, then train a classifier to score each candidate by how
likely it is to appear as a peak in the spectrum.
 
The underlying question is about molecular representation: which fingerprints and descriptors
actually carry information about where a molecule breaks.


## Headline result
 
Eighteen representations, one model family (L2 logistic regression), identical splits and
seed. Held-out test: 9,443 candidates, 188 positives (1.99%). Random PR-AUC is 0.020.
 
| Representation | PR-AUC | 95% CI | Hit@1 |
| --- | --- | --- | --- |
| full_no_candidate_mz | **0.146** | [0.105, 0.200] | 0.278 |
| morgan1024 + bond environment + bond features | 0.140 | [0.092, 0.187] | 0.237 |
| fcfp2048r2 | 0.120 | [0.085, 0.162] | 0.175 |
| morgan1024 + bond environment | 0.112 | [0.081, 0.150] | 0.216 |
| morgan1024 (baseline) | 0.074 | [0.056, 0.098] | 0.175 |
| bond environment alone | 0.048 | [0.036, 0.064] | 0.093 |
 
Full table in `results/figures/summary_table.md`.
 
Three findings:
 
1. **Bond-environment features give the largest gain.** Same Morgan fingerprint, plus a
   circular fingerprint rooted at the cleaved bond: 0.074 → 0.112. Add engineered bond
   descriptors: → 0.140. But bond environment *alone* scores 0.048, below the baseline —
   the local and global views are complementary, not competing.
2. **One feature actively hurts.** `full` and `full_no_candidate_mz` differ by one column
   out of 6,201. Removing candidate m/z moves PR-AUC 0.089 → 0.146. It cannot leak the
   label, but it is near-collinear with fragment mass and the splits are by precursor, so
   fitting the training mass distribution does not transfer.
3. **FCFP is the best single fingerprint**, at 0.120 vs 0.074 for Morgan-1024. Replacing
   exact atom identity with pharmacophore-style roles transfers better to novel structures.



## Pipeline
 
Three stages plus a shared library. Featurization is separated from training because it is
the slow part and its output is reused by every arm.
 
```
fragpipe/
  data.py              loading + invariant checks (split leakage, label sanity)
  cleavage.py          recovers which bond broke, from precursor + fragment SMILES
  representations.py   the named representation registry
  metrics.py           binary + ranking metrics, bootstrap CIs, McNemar
featurize.py           stage 1: build and cache feature blocks
train_models.py        stage 2: train every arm, paired comparisons
make_figures.py        stage 3: figures + summary_table.md
make_synthetic_data.py smoke-test fixture (no download needed)
legacy/                Phase 3 scripts, kept for comparison
```
 
Adding a representation means one entry in `fragpipe/representations.py`; the training
script discovers it from the cache manifest.
 
## Setup
 
```bash
pip install -r requirements.txt
```

## Running it
 
```bash
# stage 0 — build the dataset (downloads MassBank, ~500 precursors)
python build_massbank_dataset.py --max-precursors 500 --seed 166
 
# stages 1-3
make all DATA=massbank_output
```
 
Or individually, which is what you want while iterating:
 
```bash
python featurize.py    --data-dir massbank_output --features-dir features
python train_models.py --data-dir massbank_output --features-dir features --output-dir results
python make_figures.py --results-dir results
```
 
Useful flags:
 
- `--arms arms.json` — custom arm definitions, `{"name": ["block", "block"]}`
- `--reference <arm>` — which arm everything is compared against
- `--model hgb` — gradient-boosted trees instead of logistic regression (densifies; memory-hungry)
- `--blocks a b c` on `featurize.py` — build only some blocks
 


## Data
 
MassBank, positive-ion MS/MS, capped at 500 precursors and 3 spectra per precursor.
 
| | |
| --- | --- |
| Spectra | 1,212 (1,186 contribute eligible candidates) |
| Candidate rows | 64,920 → 64,468 after dropping ambiguous matches |
| Positives | 1,391 (2.16%) |
| Split (by precursor) | 350 / 75 / 75 |
| ppm tolerance | 10 |
| Seed | 166 |
 
Splits are by **precursor structure**, not by spectrum, so no molecule appears in two
splits. The loader asserts this and fails if violated.
 
Cleaved-bond recovery, needed for the bond-level features, succeeded for **9,473 of 9,475**
distinct precursor–fragment pairs (99.98%).
 
Generated tables and cached `.npz` feature matrices are gitignored for size. Everything
needed to regenerate them is here; `massbank_output/run_summary.json` and
`features/manifest.json` record exactly what the committed results came from.

## Caveats
 
**Labels are weak.** A positive means a candidate's theoretical m/z matched a measured peak
within 10 ppm. It does *not* mean that structure was the actual fragment — any isomer of the
same formula gives the same mass. Metrics measure reproduction of provisional mass matches,
not chemical truth.
 
**Candidate generation caps performance.** Only acyclic single bonds are cleaved: no ring
openings, no multi-bond cleavage, no hydrogen rearrangements. Only 97 of 192 test spectra
contain any positive candidate at all, and no model over this candidate set can score the
other half. Widening candidate generation would likely raise absolute performance more than
any change to the representation.
 
**One model family, one split.** All results are L2 logistic regression on a single split
under a single seed. Eighteen arms were compared against one baseline with no multiplicity
correction, so marginal results should be read as provisional.
 
## Reference
 
- Goldman, Li & Coley (2023), *Generating Molecular Fragmentation Graphs with Autoregressive
  Neural Networks* (ICEBERG). arXiv:2304.13136
- Nowatzky et al. (2025), *FIORA: Local neighborhood-based prediction of compound mass
  spectra from single fragmentation events*. Nature Communications 16:2298
