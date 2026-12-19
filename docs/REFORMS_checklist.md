# REFORMS checklist for MindWave V10

REFORMS (Kapoor et al., Science Advances 2024, doi:10.1126/sciadv.adk3452) lists 32 reporting items for
machine-learning-based science. Section numbers below refer to the V10 paper (P) and supplement (S).

## 1. Study goals
- **1a Population.** Adults in three public motor-imagery EEG datasets (PhysioNet EEGMMIDB, 109 participants;
  BCI Competition IV 2a, 9; Lee2019/OpenBMI, 54). No children or patients. P 2.1, P 5.
- **1b Why this population.** Public, widely used motor-imagery datasets with run structure that allows
  chronological train/calibrate/test splits; Lee2019 adds two recording days and a larger sample. P 1, P 2.1.
- **1c Why ML.** The question is about the decision rule of standard motor-imagery decoders (CSP-LDA,
  CSP-SVM, tangent-space logistic regression); the decoders themselves are the object of study. P 1.

## 2. Computational reproducibility
- **2a Data.** PhysioNet doi:10.13026/C28G6P; BCI Competition IV 2a (Graz data set A); Lee2019 GigaDB 100542.
  SHA-256 digests in the repository manifests. P 2.1.
- **2b Code.** https://github.com/alikhanmyrzakassym-prog/mindwave (branch/release v10), `code/`.
- **2c Computing infrastructure.** Linux, 2 CPU cores, Python 3.13; package versions in `requirements.txt`.
- **2d README.** `README.md` describes data download and the commands that produce every table and figure.
- **2e Reproduction script.** `code/lee2019_prepare.py`, `code/v10_analysis.py`, `code/v10_summarize.py`,
  `code/v10_figures.py`.

## 3. Data quality
- **3a Sources and collection.** Described in the dataset papers [7–9]; trial timing and cues in P 2.1–2.2.
- **3b Sampling frame.** Volunteers recruited by the original dataset authors; we used every participant with
  complete usable data. P 2.1.
- **3c Suitability.** Left/right motor imagery with cue-locked trials in chronological runs. P 2.1, P 2.3.
- **3d Outcome.** Binary class (right vs left imagery); our outcomes are coverage, coverage error, bias and
  correct/wrong accepted commands. P 2.6.
- **3e Sample size.** Participants, trials and assignments per dataset in Table 1.
- **3f Missing data.** One unusable PhysioNet event; Lee2019 exclusions reported in P 2.1 and the manifest.
- **3g Representativeness.** Healthy adult volunteers; results may not transfer to clinical or pediatric users. P 5.

## 4. Data preprocessing
- **4a Exclusions.** Eligibility rules in P 2.1 and the analysis plan (fewer than 8 trials of a class in a block).
- **4b Corrupt samples.** Files are checked by digest; unreadable files are excluded and reported.
- **4c Transformations.** Band-pass 7–32 Hz per run or phase, epochs 0.5–3.5 s, decimation, channel selection,
  CSP or OAS covariance features. P 2.2.

## 5. Modeling
- **5a Models.** CSP(6, Ledoit–Wolf)+LDA; CSP+linear SVC (C = 1); OAS covariance + Riemannian tangent space +
  logistic regression. P 2.2.
- **5b Justification.** Standard, well-characterised motor-imagery pipelines [3, 14, 15, 22]. P 2.2.
- **5c Evaluation.** Chronological blocks A, B (fit and calibration) and later block C (test); seven calibration
  designs; five seeds for random splits. P 2.3–2.4, Figure 1.
- **5d Model selection.** None; all decoders use fixed default settings.
- **5e Hyperparameters.** No tuning. Fixed values listed in P 2.2.
- **5f Baselines.** Single-run transfer and grouped two-fold calibration; the sampling-only floor as an analytic
  reference. P 2.4–2.5.

## 6. Data leakage
- **6a Training-only fitting.** Every learned step (CSP, scaler, classifiers, tangent-space reference) is fitted
  on its own training indices; test block C is never used for fitting or cutoffs. P 2.2–2.3.
- **6b Dependencies.** Trials from the same participant never cross between participants; repeated runs are
  averaged within participant before inference. P 2.3, P 2.6.
- **6c Legitimate features.** Features are computed from EEG only; labels enter only through training.

## 7. Metrics and uncertainty
- **7a Metrics.** Absolute coverage error (primary), signed bias, coverage, correct/wrong accepted commands,
  accuracy among accepted, log2 cutoff/oracle ratio, AUGRC. P 2.6.
- **7b Uncertainty.** Paired participant-bootstrap 95% percentile intervals (10,000 draws, seed 20261219). P 2.6.
- **7c Tests.** Pre-specified decision rule for Lee2019 hypotheses; other contrasts descriptive. P 2.7.

## 8. Generalizability and limitations
- **8a External validity.** Three datasets, three decoders, within- and cross-session designs; pre-specified
  replication on Lee2019. P 3.
- **8b Where results may not hold.** Online closed-loop use, other paradigms, children, patients, very short
  calibration runs, decoders with differently scaled confidence scores. P 5.
