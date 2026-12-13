# Predicting Bond Cleavage in Tandem Mass Spectrometry from Molecular Fingerprints
 
CS 166 (Computational Systems Biology) course project.
 
**Status: work in progress.** Preliminary results only. 

## What this is
 
Given a molecule and a measured MS/MS spectrum, predict which bonds break. We enumerate candidate
fragments by cleaving bonds in the precursor, then train a classifier to score each candidate by how
likely it is to appear as a peak in the spectrum.
 
The underlying question is about molecular representation: which fingerprints and descriptors
actually carry information about where a molecule breaks.
 
## Repo contents
 
```
train_fragmentation_models.py   training, model selection, evaluation
plot_training_results.py        figures from metrics.json / test_predictions
massbank_output/                dataset build output (large tables gitignored)
  run_summary.json              settings + counts for the current data build
fragmentation_models/           trained models and metrics
  best_model.joblib
  fingerprint_baseline.joblib
  fingerprint_electronic.joblib
```

## Running it
 
```bash
# 1. build the dataset
python build_massbank_dataset.py --max-precursors 500 --seed [set seed]
 
# 2. train and evaluate
python train_fragmentation_models.py \
    --data-dir massbank_output \
    --output-dir fragmentation_models
 
# 3. figures
python plot_training_results.py --results-dir fragmentation_models
```

## Data
 
MassBank, positive-ion MS/MS, capped at 500 precursors and 3 spectra per precursor for this run.
 
| | |
| --- | --- |
| Spectra | 1,212 |
| Candidate rows | 64,920 (64,468 after dropping ambiguous) |
| Positives | 1,391 (2.2%) |
| Split (by precursor) | 350 / 75 / 75 train / val / test |
| ppm tolerance | 10 |
| Fingerprints | Morgan, radius 2, 1024 bits |
| Seed | 166 |
 
Splits are by **precursor structure**, not by spectrum, so no molecule appears in two splits. The
loader asserts this and fails if violated.
 
## Models
 
Two feature sets, same model (L2 logistic regression, liblinear, `class_weight="balanced"`, C swept
over 0.01/0.1/1/10):
 
- `fingerprint_baseline` — precursor + fragment Morgan fingerprints (2048 binary features)
- `fingerprint_electronic` — the above plus 14 Gasteiger partial-charge stats and 20 structural
  descriptors (2082 features)
 
C and the decision threshold are chosen on validation only; test is evaluated once.
 
## Current results (held-out test: 9,443 candidates, 188 positives, 1.99%)
 
| Metric | baseline | electronic |
| --- | --- | --- |
| PR-AUC | 0.079 | **0.086** |
| ROC-AUC | 0.809 | **0.821** |
| F1 @ threshold | **0.142** | 0.128 |
| MRR | 0.406 | **0.466** |
| Hit@1 | 0.216 | **0.330** |
| Hit@10 | 0.773 | **0.814** |
 
Random PR-AUC at this positive rate is 0.020, so both models are roughly 4x over chance.
 
The ranking metrics matter more than the F1 here, since the intended use is shortlisting candidates
within one spectrum. Hit@1 of 0.33 compares against roughly 0.04 for random guessing at ~49 candidates
per spectrum. The F1 numbers depend on a single tuned threshold and the operating point is bad for both
models; don't read much into them.
