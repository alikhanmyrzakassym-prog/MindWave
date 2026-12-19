# MindWave

Code, analysis plan and results for **"Calibrating abstention cutoffs for refitted motor-imagery EEG decoders"**
(MindWave V10), by Alikhan Myrzakassym.

A brain–computer interface that may hold back a command needs a confidence cutoff. This project asks where
that cutoff should come from when the decoder is refitted on all calibration data, and checks the answer on
three public motor-imagery datasets (PhysioNet EEGMMIDB, BCI Competition IV 2a, Lee2019/OpenBMI) with three
decoders (CSP-LDA, CSP-SVM, tangent-space logistic regression).

## Repository layout

| Path | Contents |
|---|---|
| `analysis_plan/` | Lee2019 analysis plan, written before the Lee2019 data were downloaded, with its SHA-256 digest and timestamps |
| `code/lee2019_prepare.py` | Downloads Lee2019, records SHA-256 digests, filters, epochs and saves the 20 motor channels |
| `code/v10_analysis.py` | All calibration designs for one dataset group (`classic` = PhysioNet + Graz, `lee` = Lee2019) |
| `code/v10_summarize.py` | Participant averaging, bootstrap intervals, contrasts and the pre-specified hypothesis tests |
| `code/v10_figures.py` | Figures 1–5 of the paper |
| `results/` | Summary tables (CSV), figures and per-assignment metrics (`assignment_metrics_*.csv.gz`) |
| `code/docs_build/` | Scripts that write the paper, supplement and conference version from the result tables (paths at the top of each script) |
| `data/lee2019_download_manifest.csv` | SHA-256 digest and trial counts of every Lee2019 file |
| `docs/` | Paper, supplement, conference version and the REFORMS checklist |

## Reproducing the results

```bash
python -m venv venv && . venv/bin/activate
pip install -r requirements.txt

# 1. Data
#    PhysioNet EEGMMIDB v1.0.0: S001-S109, runs R04, R08, R12 (EDF) -> data/physionet/
#    BCI Competition IV 2a: A01T.mat ... A09E.mat -> data/graz/
#    Lee2019 is downloaded and preprocessed by:
python -I code/lee2019_prepare.py data/raw_lee data/lee

# 2. Analyses (about 1-2 hours on two CPU cores)
python code/v10_analysis.py data/physionet data/graz data/lee results/classic_metrics.csv classic
python code/v10_analysis.py data/physionet data/graz data/lee results/lee_metrics.csv lee

# 3. Tables, hypothesis tests and figures
python code/v10_summarize.py results results/classic_metrics.csv results/lee_metrics.csv
python code/v10_figures.py results results/figures

# To rebuild the tables from the shipped per-assignment files, without step 2:
python code/v10_summarize.py results results/assignment_metrics_physionet_graz.csv.gz results/assignment_metrics_lee2019.csv.gz
```

Seeds are fixed: stratified folds use scikit-learn `random_state` 0–4, mixed two-fold splits NumPy
`default_rng` 0–4, and the participant bootstrap uses 10,000 draws with seed 20261219.

## Main results (40% target)

Mean absolute coverage error in percentage points; lower is closer to the intended acceptance rate.

| Dataset | Decoder | Single-run cutoff | 5-fold OOF cutoff | Sampling-only floor |
|---|---|---|---|---|
| PhysioNet (n = 109) | CSP-LDA | 33.48 | 17.00 | 12.05 |
| Graz (n = 9) | CSP-LDA | 24.07 | 12.89 | 9.77 |
| Lee2019 (n = 54) | CSP-LDA | 21.82 | 14.34 | 5.50 |

Pre-specified Lee2019 tests (CSP-LDA): H1 five-fold OOF beats a single-run cutoff (supported, −7.49 pp,
95% interval −10.36 to −4.46); H2 ten folds beat two (supported); H3 five folds trained on half the data are
worse than ordinary five-fold OOF (supported); H4 the fold-matched rule beats five-fold OOF (not supported);
H5 H1 holds from day 1 to day 2 (not supported). Full tables: `results/summary.csv`, `results/contrasts.csv`,
`results/hypotheses.csv`.

## Pre-specified Lee2019 analysis

`analysis_plan/lee2019_analysis_plan.md` was written before any Lee2019 file was downloaded and pushed to this
repository (branch `v10`) at 18:00 UTC on 19 December 2026, before the Lee2019 analysis was run. It was not
registered with a third party, so the paper calls it pre-specified rather than preregistered.

## AI assistance

Earlier versions used ChatGPT (OpenAI) and Anara for ideation, literature discovery, coding, computation,
figures and drafting. Claude (Anthropic) wrote and ran the V10 code, drew the figures and drafted the V10
documents. All empirical results come from public EEG recordings.

## License

Code: MIT (see `LICENSE`). The EEG datasets keep their own licences and are not redistributed here.
