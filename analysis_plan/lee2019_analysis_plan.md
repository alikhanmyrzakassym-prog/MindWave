# Pre-specified analysis plan: Lee2019 replication (MindWave V10)

Written on 19 December 2026 (Asia/Almaty), before any Lee2019 recording was downloaded.
Up to this point only HTTP HEAD requests (file sizes) had been sent to the data host.
The plan was not registered with a third party. Its SHA-256 digest is reported in the paper,
and any deviation from it is listed there.

## 1. Purpose

V9 analysed PhysioNet EEGMMIDB and Graz BCI Competition IV 2a. This plan fixes, in advance,
how the same question is tested on an independent and larger dataset with two recording days:
does cross-fitted (out-of-fold) calibration keep the share of accepted motor-imagery commands
closer to its target than a cutoff transferred from a single-run model?

## 2. Data

- Dataset: Lee et al. (2019), GigaScience 8(5) giz002, motor-imagery paradigm. 54 participants,
  two sessions on different days. Each session has an offline (training) phase of 100 trials and an
  online (test) phase of 100 trials, balanced left/right hand imagery.
- Files: `sessS_subjNN_EEG_MI.mat` from GigaDB 100542 (public mirror used by MOABB).
  The SHA-256 digest of every downloaded file is recorded.
- Channels: the 20 motor-cortex channels used by the dataset authors for motor imagery:
  FC5, FC3, FC1, FC2, FC4, FC6, C5, C3, C1, Cz, C2, C4, C6, CP5, CP3, CP1, CPz, CP2, CP4, CP6.
- Preprocessing: each phase is filtered on its own with the same fixed 7–32 Hz FIR band-pass as V9
  (MNE defaults), epoched 0.5–3.5 s after cue onset, decimated from 1000 Hz to 250 Hz after
  filtering, no baseline correction. Labels: right-hand imagery = 1, left-hand imagery = 0.
- Exclusion: a session is excluded if its file is missing or unreadable, or if any calibration block
  has fewer than 8 trials of either class. Exclusions are reported.

## 3. Assignments

- Within-session (primary): for each participant and session, A = offline trials 1–50,
  B = offline trials 51–100 (chronological order), C = online phase (100 trials). Up to 108
  assignments, averaged within participant before averaging across participants.
- Cross-session (secondary): A = session-1 offline trials 1–50, B = session-1 offline trials 51–100,
  C = session-2 offline phase (100 trials). Up to 54 assignments.

The final model is always fitted on A+B and tested on C. C is never used for fitting or for setting
a cutoff.

## 4. Decoders

1. CSP (6 components, Ledoit–Wolf) + LDA with default settings (primary).
2. CSP + linear SVC (C = 1) with standardisation fitted on training data.
3. Riemannian tangent space + logistic regression: OAS covariance per trial, Riemannian mean as
   reference point, scikit-learn LogisticRegression with default settings.

Confidence: |2P(right) − 1| for LDA and tangent-space logistic regression; absolute decision
function for SVM.

## 5. Calibration designs

Cutoff: empirical higher quantile at 1 − c of the calibration scores. A test trial is accepted when its
final-model confidence reaches the cutoff. Targets c = 0.40 (primary), 0.60 and 0.80.

1. Single-run transfer: a model fitted on A scores B.
2. Grouped two-fold: A→B and B→A, pooled.
3. Mixed two-fold: random two-fold split with the exact sizes and class counts of the grouped folds;
   five seeds (NumPy default_rng 0–4), metrics averaged.
4. Stratified k-fold OOF for k = 2, 3, 5 and 10; five seeds (random_state 0–4), metrics averaged.
5. Five folds at 50% training share: stratified five-fold split in which every inner fit uses a stratified
   random subsample equal to 50% of A+B, drawn from its training folds; five seeds.
6. Repeated five-fold, pooled: the OOF scores of the five seeds are pooled before the quantile is taken.
7. Fold-matched rank rule (new): for each seed of the five-fold split, every test trial is scored by
   each inner model. The trial is accepted if at least r of the n calibration trials have an OOF
   confidence, from their own inner model, no greater than the test trial's confidence under that same
   inner model, with r = ceil((n − 1)(1 − c)) + 1. The command label comes from the final model.
   Metrics are averaged over the five seeds.

## 6. Outcomes

Realised coverage; absolute coverage error in percentage points (pp); signed coverage bias (pp);
correct and wrong accepted commands per attempted trial; the exact beta-binomial ideal-score
reference for each assignment's n and m; log2 ratio of the cutoff to the oracle cutoff (the higher
quantile at 1 − c of the final model's own test scores).

## 7. Hypotheses (Lee2019 within-session, c = 0.40, CSP-LDA unless stated)

- H1 (primary): five-fold OOF calibration gives a lower mean absolute coverage error than
  single-run transfer.
- H2: the error is lower at k = 10 than at k = 2.
- H3: with five folds, cutting the inner training share to 50% raises the error.
- H4: the fold-matched rank rule gives a lower error than five-fold OOF with the final model.
- H5: H1 also holds in the cross-session design.

Decision rule: a hypothesis is supported when the 95% percentile interval of the paired difference
(10,000 participant-bootstrap draws, seed 20261219) excludes zero in the predicted direction.
H2–H5 are secondary and are not corrected for multiplicity. Results for SVM, the tangent-space
decoder and the 60% and 80% targets are descriptive.

## 8. Deviations

Any departure from this plan is reported in the paper together with its reason.
