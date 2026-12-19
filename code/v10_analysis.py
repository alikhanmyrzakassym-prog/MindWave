"""MindWave V10 analysis: calibration of abstention cutoffs for refitted motor-imagery decoders.

Extends the V9 recomputation with
  * a third decoder: Riemannian tangent space + logistic regression (TS-LR),
  * a five-fold design at 50% inner training share (k5s50) to separate training share from fold count,
  * repeated five-fold calibration with pooled OOF scores (kfold5_pool),
  * a fold-matched rank rule (fm5): each test trial is compared with the OOF scores of the same inner model,
  * signed coverage bias, cutoff-to-oracle ratios and risk-coverage summaries (AUGRC),
  * cross-session designs (Graz T->E) and the Lee2019 dataset (within- and cross-session).
Preprocessing and the CSP models are identical to V9, so V9 values are reproduced for the shared arms.

Usage: python v10_analysis.py <physionet_dir> <graz_dir> <lee_npz_dir> <out_csv> <which>
       which = classic (PhysioNet + Graz) | lee (Lee2019)
"""
import os
for k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS']:
    os.environ[k] = '1'
import sys, warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import mne
from mne.decoding import CSP
from scipy.io import loadmat
from scipy.special import betaln, gammaln
from scipy.stats import binom
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace

mne.set_log_level('ERROR')
warnings.filterwarnings('ignore', message='The least populated class')
TARGETS = (0.4, 0.6, 0.8)
MODELS = ('LDA', 'SVM', 'TSLR')
SEEDS = (0, 1, 2, 3, 4)
KS = (2, 3, 5, 10)
GRAZ_CH = 'Fz FC3 FC1 FCz FC2 FC4 C5 C3 C1 Cz C2 C4 C6 CP3 CP1 CPz CP2 CP4 P1 Pz P2 POz'.split()
PHYS, GRAZ, LEE = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])


# ---------- loading (PhysioNet and Graz identical to V9) ----------
def load_physionet(s):
    runs = {}
    for r in (4, 8, 12):
        raw = mne.io.read_raw_edf(PHYS / f'{s}R{r:02}.edf', preload=True, verbose='ERROR').pick('eeg')
        assert len(raw.ch_names) == 64 and raw.info['sfreq'] in (128, 160)
        if raw.info['sfreq'] == 128:
            raw.resample(160)
        raw.filter(7, 32, verbose='ERROR')
        ev, d = mne.events_from_annotations(raw)
        take = {k: d[k] for k in ('T1', 'T2')}
        ev = ev[np.isin(ev[:, 2], list(take.values()))]
        ep = mne.Epochs(raw, ev, take, tmin=.5, tmax=3.5, baseline=None, preload=True, verbose='ERROR')
        x = ep.get_data(); y = (ep.events[:, 2] == d['T2']).astype(int)
        assert len(y) >= 8 and len(set(y)) == 2 and np.isfinite(x).all()
        runs[r] = (x, y)
    return runs


def load_graz(f):
    records = loadmat(GRAZ / f, simplify_cells=True)['data']
    active = [r for r in records if np.size(r['trial'])]
    assert len(active) == 6
    runs = {}
    for idx, r in enumerate(active, 1):
        x = r['X']; y = np.atleast_1d(r['y']).astype(int); ts = np.atleast_1d(r['trial']).astype(int) - 1
        raw = mne.io.RawArray(x[:, :22].T * 1e-6, mne.create_info(GRAZ_CH, 250, 'eeg'), verbose='ERROR')
        raw.filter(7., 32., verbose='ERROR')
        sig = raw.get_data()
        sel = np.flatnonzero(np.isin(y, [1, 2]))
        start = ts[sel] + 625; end = ts[sel] + 1375
        ep = np.stack([sig[:, a:b + 1] for a, b in zip(start, end)])
        runs[idx] = (ep, y[sel] - 1)
        assert ep.shape == (24, 22, 751)
    return runs


def load_lee(subj):
    out = {}
    for sess in (1, 2):
        f = LEE / f'lee_s{subj:02d}_sess{sess}.npz'
        if f.exists():
            d = np.load(f)
            out[sess] = dict(off=(d['X_off'].astype(np.float64), d['y_off']), on=(d['X_on'].astype(np.float64), d['y_on']))
    return out


# ---------- models ----------
def fit(x, y, cov):
    """CSP(6, Ledoit-Wolf) shared by LDA and linear SVM (as in V9) plus tangent-space logistic regression."""
    csp = CSP(n_components=6, reg='ledoit_wolf')
    z = csp.fit_transform(x, y)
    ts = TangentSpace(metric='riemann')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)
        lr = LogisticRegression().fit(ts.fit_transform(cov, y), y)
    return csp, {'LDA': LinearDiscriminantAnalysis().fit(z, y),
                 'SVM': make_pipeline(StandardScaler(), SVC(kernel='linear', C=1)).fit(z, y)}, (ts, lr)


def predict(model, x, cov):
    csp, clfs, (ts, lr) = model
    z = csp.transform(x); out = {}
    for name, c in clfs.items():
        q = 2 * c.predict_proba(z)[:, list(c.classes_).index(1)] - 1 if name == 'LDA' else c.decision_function(z)
        out[name] = (c.predict(z), q)
    t = ts.transform(cov)
    out['TSLR'] = (lr.predict(t), 2 * lr.predict_proba(t)[:, list(lr.classes_).index(1)] - 1)
    return out


def oof(x, y, cov, folds, xC, covC):
    """OOF signed scores; also the scores of every inner model on the test trials (for the fold-matched rule)."""
    q = {m: np.full(len(y), np.nan) for m in MODELS}
    fold_of = np.full(len(y), -1)
    test_scores = []
    xx = None
    for k, (tr, te) in enumerate(folds):
        model = fit(x[tr], y[tr], cov[tr])
        p = predict(model, np.concatenate([x[te], xC]), np.concatenate([cov[te], covC]))
        for m in MODELS:
            q[m][te] = p[m][1][:len(te)]
        fold_of[te] = k
        test_scores.append({m: np.abs(p[m][1][len(te):]) for m in MODELS})
    assert all(np.isfinite(v).all() for v in q.values()) and (fold_of >= 0).all()
    return q, fold_of, test_scores


def size_matched_folds(yA, yB, seed):
    y = np.concatenate([yA, yB]); rng = np.random.default_rng(seed)
    f1 = []
    for cls in (0, 1):
        members = np.flatnonzero(y == cls)
        f1.extend(rng.permutation(members)[:int(np.sum(yA == cls))])
    f1 = np.sort(np.array(f1)); f2 = np.setdiff1d(np.arange(len(y)), f1)
    assert len(f1) == len(yA) and len(f2) == len(yB)
    return [(f1, f2), (f2, f1)]


def subsampled_folds(y, k, seed, share):
    """Stratified k folds; each inner training set is a stratified subsample equal to `share` of all trials."""
    n_sub = int(round(share * len(y)))
    folds = []
    for j, (tr, te) in enumerate(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)):
        sub, _ = train_test_split(tr, train_size=n_sub, stratify=y[tr], random_state=1000 * seed + j)
        folds.append((np.sort(sub), te))
    return folds


# ---------- references ----------
def ideal_reference(n, m, c):
    k = int(np.ceil((n - 1) * (1 - c))) + 1
    a, b = n + 1 - k, k
    j = np.arange(m + 1)
    logc = gammaln(m + 1) - gammaln(j + 1) - gammaln(m - j + 1)
    pmf = np.exp(logc + betaln(j + a, m - j + b) - betaln(a, b))
    return float(np.sum(pmf * np.abs(j / m - c)) * 100)


def oracle_reference(m, c):
    j = np.arange(m + 1)
    return float(np.sum(binom.pmf(j, m, c) * np.abs(j / m - c)) * 100)


def augrc(pred, conf, y):
    """Area under the generalized risk-coverage curve (Traub et al. 2024): mean over coverage levels of the
    share of all trials that are accepted and wrong; ties in confidence are accepted together."""
    order = np.argsort(-conf, kind='stable'); c = conf[order]; wrong = (pred[order] != y[order]).astype(float)
    m = len(y); cum = np.cumsum(wrong)
    # group ties: risk at the end of each tie block applies to the whole block
    last = np.r_[np.flatnonzero(np.diff(c) != 0), m - 1]
    gr = np.empty(m); start = 0
    for e in last:
        gr[start:e + 1] = cum[e] / m; start = e + 1
    return float(gr.mean() * 100)


# ---------- one assignment ----------
def assignment(meta, A, B, C):
    (xA, yA), (xB, yB), (xC, yC) = A, B, C
    cov_est = Covariances(estimator='oas')
    covA, covB, covC = (cov_est.fit_transform(v) for v in (xA, xB, xC))
    xAB = np.concatenate([xA, xB]); yAB = np.concatenate([yA, yB]); covAB = np.concatenate([covA, covB])
    final = predict(fit(xAB, yAB, covAB), xC, covC)
    fA = predict(fit(xA, yA, covA), np.concatenate([xB, xC]), np.concatenate([covB, covC]))
    fB = predict(fit(xB, yB, covB), xA, covA)
    nA, nB, n, mC = len(yA), len(yB), len(yAB), len(yC)
    cal = {}
    cal['transfer'] = [{m: np.abs(fA[m][1][:nB]) for m in MODELS}]
    cal['grouped2'] = [{m: np.abs(np.concatenate([fA[m][1][:nB], fB[m][1]])) for m in MODELS}]
    cal['mixed2'] = [{m: np.abs(v) for m, v in oof(xAB, yAB, covAB, size_matched_folds(yA, yB, s), xC, covC)[0].items()} for s in SEEDS]
    fm_parts = []
    for k in KS:
        reps = []
        for s in SEEDS:
            q, fold_of, tsc = oof(xAB, yAB, covAB, list(StratifiedKFold(k, shuffle=True, random_state=s).split(np.zeros(n), yAB)), xC, covC)
            reps.append({m: np.abs(v) for m, v in q.items()})
            if k == 5:
                fm_parts.append((reps[-1], fold_of, tsc))
        cal[f'kfold{k}'] = reps
    cal['k5s50'] = [{m: np.abs(v) for m, v in oof(xAB, yAB, covAB, subsampled_folds(yAB, 5, s, 0.5), xC, covC)[0].items()} for s in SEEDS]
    cal['kfold5_pool'] = [{m: np.concatenate([r[m] for r in cal['kfold5']]) for m in MODELS}]
    rows = []

    def add(arm, seed, m, c, acc, cut=np.nan, n_cal=n):
        pred = final[m][0]
        oracle = float(np.quantile(np.abs(final[m][1]), 1 - c, method='higher'))
        ratio = np.log2(cut / oracle) if np.isfinite(cut) and cut > 0 and oracle > 0 else np.nan
        rows.append(dict(**meta, arm=arm, seed=seed, model=m, target=c, n_cal=n_cal, m_test=mC, cutoff=cut,
                         oracle_cut=oracle, log2_ratio=ratio, coverage=acc.mean() * 100,
                         bias=(acc.mean() - c) * 100, abs_error=abs(acc.mean() - c) * 100,
                         correct=np.mean(acc & (pred == yC)) * 100, wrong=np.mean(acc & (pred != yC)) * 100))

    for arm, reps in cal.items():
        for seed, scores in enumerate(reps):
            for m in MODELS:
                for c in TARGETS:
                    cut = float(np.quantile(scores[m], 1 - c, method='higher'))
                    add(arm, seed, m, c, np.abs(final[m][1]) >= cut, cut, n_cal=len(scores[m]))
    # fold-matched rank rule on the five-fold splits
    for seed, (scores, fold_of, tsc) in enumerate(fm_parts):
        for m in MODELS:
            for c in TARGETS:
                r = int(np.ceil((n - 1) * (1 - c))) + 1
                count = np.zeros(mC)
                for k, t in enumerate(tsc):
                    s_k = np.sort(scores[m][fold_of == k])
                    count += np.searchsorted(s_k, t[m], side='right')
                add('fm5', seed, m, c, count >= r)
    # frozen one-run decoder with the single-run cutoff (reference only)
    for m in MODELS:
        for c in TARGETS:
            cut = float(np.quantile(np.abs(fA[m][1][:nB]), 1 - c, method='higher'))
            acc = np.abs(fA[m][1][nB:]) >= cut
            pred = fA[m][0][nB:]
            rows.append(dict(**meta, arm='frozen_ref', seed=0, model=m, target=c, n_cal=nB, m_test=mC, cutoff=cut,
                             coverage=acc.mean() * 100, bias=(acc.mean() - c) * 100, abs_error=abs(acc.mean() - c) * 100,
                             correct=np.mean(acc & (pred == yC)) * 100, wrong=np.mean(acc & (pred != yC)) * 100))
    # risk-coverage summary of each final model
    for m in MODELS:
        pred, q = final[m]; conf = np.abs(q)
        row = dict(**meta, arm='final_rc', seed=0, model=m, target=np.nan, n_cal=n, m_test=mC,
                   augrc=augrc(pred, conf, yC), acc_all=np.mean(pred == yC) * 100)
        for c in TARGETS:
            top = conf >= np.quantile(conf, 1 - c, method='higher')
            row[f'acc_top{int(c * 100)}'] = np.mean(pred[top] == yC[top]) * 100
        rows.append(row)
    for c in TARGETS:
        rows.append(dict(**meta, arm='iid_pooled', seed=0, model='all', target=c, n_cal=n, m_test=mC, abs_error=ideal_reference(n, mC, c)))
        rows.append(dict(**meta, arm='iid_single', seed=0, model='all', target=c, n_cal=nB, m_test=mC, abs_error=ideal_reference(nB, mC, c)))
        rows.append(dict(**meta, arm='iid_oracle', seed=0, model='all', target=c, n_cal=0, m_test=mC, abs_error=oracle_reference(mC, c)))
    return rows


def job(spec):
    kind, name = spec
    try:
        if kind == 'physionet':
            runs = load_physionet(name)
            return assignment(dict(dataset='PhysioNet', design='within', subject=name, session='-', triad=1), runs[4], runs[8], runs[12])
        if kind == 'graz':
            runs = load_graz(name)
            out = []
            for t, (a, b, c) in enumerate(((1, 2, 3), (4, 5, 6)), 1):
                out += assignment(dict(dataset='Graz', design='within', subject=name[:3], session=name[3], triad=t), runs[a], runs[b], runs[c])
            return out
        if kind == 'graz_cross':
            T, E = load_graz(f'{name}T.mat'), load_graz(f'{name}E.mat')
            cat = lambda d, idx: (np.concatenate([d[i][0] for i in idx]), np.concatenate([d[i][1] for i in idx]))
            return assignment(dict(dataset='Graz', design='cross', subject=name, session='T>E', triad=1),
                              cat(T, (1, 2, 3)), cat(T, (4, 5, 6)), cat(E, (1, 2, 3, 4, 5, 6)))
        if kind == 'lee':
            subj = int(name); d = load_lee(subj); out = []
            for sess in (1, 2):
                if sess in d:
                    (xo, yo), C = d[sess]['off'], d[sess]['on']
                    A, B = (xo[:50], yo[:50]), (xo[50:], yo[50:])
                    if min(np.bincount(A[1], minlength=2).min(), np.bincount(B[1], minlength=2).min()) < 8:
                        out.append(dict(error=f'lee {subj} sess {sess}: fewer than 8 trials of a class in A or B'))
                        continue
                    out += assignment(dict(dataset='Lee2019', design='within', subject=f'L{subj:02d}', session=str(sess), triad=1), A, B, C)
            if 1 in d and 2 in d:
                (xo, yo) = d[1]['off']
                A, B = (xo[:50], yo[:50]), (xo[50:], yo[50:])
                out += assignment(dict(dataset='Lee2019', design='cross', subject=f'L{subj:02d}', session='1>2', triad=1), A, B, d[2]['off'])
            return out
    except Exception as e:
        return [dict(error=f'{spec}: {e!r}')]
    return []


if __name__ == '__main__':
    out_csv, which = Path(sys.argv[4]), sys.argv[5]
    if which == 'classic':
        specs = ([('graz_cross', f'A{i:02}') for i in range(1, 10)] + [('graz', f'A{i:02}{s}.mat') for i in range(1, 10) for s in 'TE']
                 + [('physionet', f'S{i:03}') for i in range(1, 110)])
    else:
        specs = [('lee', str(i)) for i in range(1, 55)]
    rows = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for i, res in enumerate(pool.map(job, specs), 1):
            rows += res
            if i % 5 == 0 or i == len(specs):
                print(f'{i}/{len(specs)} units done', flush=True)
    df = pd.DataFrame(rows)
    if 'error' in df:
        errs = df['error'].dropna()
        print('ERRORS:', errs.tolist()); df = df[df['error'].isna()].drop(columns='error')
    df.to_csv(out_csv, index=False)
    print('rows', len(df))
