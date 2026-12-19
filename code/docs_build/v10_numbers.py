"""Collects every number the V10 texts quote, straight from the summary CSVs (no hand typing).
Usage (module): N, T = load(summary_dir)"""
from pathlib import Path
import pandas as pd
import numpy as np

UNITS = ['PhysioNet|within', 'Graz|within', 'Lee2019|within', 'Graz|cross', 'Lee2019|cross']
ARMS = ['transfer', 'grouped2', 'mixed2', 'kfold2', 'kfold3', 'kfold5', 'kfold10', 'k5s50', 'kfold5_pool', 'fm5']
ARM_NAME = {'transfer': 'Single-run transfer', 'grouped2': 'Grouped 2-fold', 'mixed2': 'Mixed 2-fold',
            'kfold2': 'Stratified 2-fold', 'kfold3': 'Stratified 3-fold', 'kfold5': 'Stratified 5-fold',
            'kfold10': 'Stratified 10-fold', 'k5s50': '5-fold, 50% share', 'kfold5_pool': 'Repeated 5-fold, pooled',
            'fm5': 'Fold-matched rule', 'frozen_ref': 'Frozen one-run decoder'}
MODEL_NAME = {'LDA': 'CSP-LDA', 'SVM': 'CSP-SVM', 'TSLR': 'TS-LR'}
UNIT_NAME = {'PhysioNet|within': 'PhysioNet', 'Graz|within': 'Graz', 'Lee2019|within': 'Lee2019',
             'Graz|cross': 'Graz T→E', 'Lee2019|cross': 'Lee2019 day 1→2'}


def f2(x):
    return f'{x:.2f}'


def f1(x):
    return f'{x:.1f}'


def load(S):
    S = Path(S)
    summ = pd.read_csv(S / 'summary.csv'); con = pd.read_csv(S / 'contrasts.csv'); refs = pd.read_csv(S / 'references.csv')
    hyp = pd.read_csv(S / 'hypotheses.csv'); rc = pd.read_csv(S / 'risk_coverage.csv'); counts = pd.read_csv(S / 'counts.csv')
    sd = pd.read_csv(S / 'seed_spread.csv')

    def s(unit, model, arm, col='abs_error', target=0.4):
        r = summ[(summ.unit == unit) & (summ.model == model) & (summ.arm == arm) & (summ.target == target)]
        return float(r[col].iloc[0])

    def c(unit, model, contrast, target=0.4):
        r = con[(con.unit == unit) & (con.model == model) & (con.contrast == contrast) & (con.target == target)].iloc[0]
        return float(r['mean']), float(r.lo), float(r.hi)

    def ref(unit, target=0.4, kind='iid_pooled'):
        return float(refs[(refs.unit == unit) & (refs.target == target)][kind].iloc[0])

    return dict(summ=summ, con=con, refs=refs, hyp=hyp, rc=rc, counts=counts, sd=sd, s=s, c=c, ref=ref)


def fmt_ci(t, nd=2):
    m, lo, hi = t
    f = (lambda x: f'{x:.{nd}f}')
    return f'{f(m)} pp (95% interval {f(lo)} to {f(hi)})'.replace('-', '−')


def sign(x, nd=2):
    return (f'{x:+.{nd}f}').replace('-', '−')


def arm_table(D, unit, models=('LDA', 'SVM', 'TSLR'), arms=ARMS, targets=(0.4, 0.6, 0.8)):
    rows = [['Design', 'Decoder'] + [f'{int(t * 100)}%: error (coverage)' for t in targets]]
    for a in arms:
        for m in models:
            row = [ARM_NAME[a], MODEL_NAME[m]]
            for t in targets:
                row.append(f'{f2(D["s"](unit, m, a, "abs_error", t))} ({f1(D["s"](unit, m, a, "coverage", t))})')
            rows.append(row)
    rows.append(['Sampling-only floor', 'all'] + [f2(D['ref'](unit, t)) for t in targets])
    return rows
