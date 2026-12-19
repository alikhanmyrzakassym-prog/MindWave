"""Summaries, participant-bootstrap contrasts and pre-specified hypothesis tests for MindWave V10.
Usage: python v10_summarize.py <out_dir> <metrics_csv> [<metrics_csv> ...]"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd

O = Path(sys.argv[1]); O.mkdir(parents=True, exist_ok=True)
df = pd.concat([pd.read_csv(f, low_memory=False) for f in sys.argv[2:]], ignore_index=True)
df['unit'] = df['dataset'] + '|' + df['design']
B, SEED = 10_000, 20261219
METRICS = ['coverage', 'abs_error', 'bias', 'correct', 'wrong', 'log2_ratio']
ARMS = ['transfer', 'grouped2', 'mixed2', 'kfold2', 'kfold3', 'kfold5', 'kfold10', 'k5s50', 'kfold5_pool', 'fm5', 'frozen_ref']

# 1) average seeds within assignment, 2) average assignments within participant
arm = df[df.arm.isin(ARMS)]
akey = ['unit', 'dataset', 'design', 'subject', 'session', 'triad', 'arm', 'model', 'target']
a1 = arm.groupby(akey, dropna=False)[METRICS].mean().reset_index()
pkey = ['unit', 'dataset', 'design', 'subject', 'arm', 'model', 'target']
part = a1.groupby(pkey)[METRICS].mean().reset_index()
part.to_csv(O / 'participant_metrics.csv', index=False)

ref = df[df.arm.str.startswith('iid')]
ref_p = ref.groupby(['unit', 'dataset', 'design', 'subject', 'arm', 'target'])['abs_error'].mean().reset_index()
refs = ref_p.groupby(['unit', 'arm', 'target'])['abs_error'].mean().unstack('arm').reset_index()
refs.to_csv(O / 'references.csv', index=False)

rng = np.random.default_rng(SEED)
units = sorted(part.unit.unique())
boot_idx = {}
for u in units:
    n = part[part.unit == u].subject.nunique()
    boot_idx[u] = rng.integers(0, n, size=(B, n))


def pivot(u, model, target, metric='abs_error'):
    p = part[(part.unit == u) & (part.model == model) & (part.target == target)]
    return p.pivot(index='subject', columns='arm', values=metric).sort_index()


def boot_ci(vals, u):
    vals = np.asarray(vals, float)
    means = vals[boot_idx[u]].mean(axis=1)
    return float(vals.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# summary with participant-bootstrap intervals for the absolute error
rows = []
for u in units:
    for (model, target), g in part[part.unit == u].groupby(['model', 'target']):
        w = g.pivot(index='subject', columns='arm', values='abs_error').sort_index()
        for a in w.columns:
            m, lo, hi = boot_ci(w[a].values, u)
            gg = g[g.arm == a]
            rows.append(dict(unit=u, model=model, target=target, arm=a, n=len(w), abs_error=m, lo=lo, hi=hi,
                             coverage=gg.coverage.mean(), bias=gg.bias.mean(), correct=gg.correct.mean(), wrong=gg.wrong.mean(),
                             accepted_accuracy=100 * gg.correct.mean() / gg.coverage.mean() if gg.coverage.mean() > 0 else np.nan,
                             log2_ratio_median=gg.log2_ratio.median()))
summary = pd.DataFrame(rows)
summary.to_csv(O / 'summary.csv', index=False)

PAIRS = [('kfold5', 'transfer'), ('grouped2', 'transfer'), ('mixed2', 'grouped2'), ('kfold5', 'mixed2'),
         ('kfold2', 'mixed2'), ('kfold10', 'kfold2'), ('kfold10', 'kfold5'), ('kfold5', 'kfold2'),
         ('k5s50', 'kfold5'), ('k5s50', 'kfold2'), ('fm5', 'kfold5'), ('fm5', 'transfer'), ('kfold5_pool', 'kfold5')]
crows = []
for u in units:
    for model in ('LDA', 'SVM', 'TSLR'):
        for target in (0.4, 0.6, 0.8):
            w = pivot(u, model, target)
            for a, b in PAIRS:
                m, lo, hi = boot_ci((w[a] - w[b]).values, u)
                crows.append(dict(unit=u, model=model, target=target, contrast=f'{a} - {b}', mean=m, lo=lo, hi=hi, n=len(w)))
            # share of the excess error of transfer removed by five-fold OOF, relative to the pooled reference
            r = ref_p[(ref_p.unit == u) & (ref_p.arm == 'iid_pooled') & (ref_p.target == target)].set_index('subject').abs_error.reindex(w.index)
            t, k5 = w['transfer'].values, w['kfold5'].values
            share = lambda idx: (t[idx].mean() - k5[idx].mean()) / (t[idx].mean() - r.values[idx].mean()) * 100
            sb = np.array([share(i) for i in boot_idx[u]])
            crows.append(dict(unit=u, model=model, target=target, contrast='share_removed_%', mean=share(np.arange(len(t))),
                              lo=float(np.percentile(sb, 2.5)), hi=float(np.percentile(sb, 97.5)), n=len(w)))
contrasts = pd.DataFrame(crows)
contrasts.to_csv(O / 'contrasts.csv', index=False)

# pre-specified hypotheses (Lee2019, CSP-LDA, c = .40)
H = [('H1', 'Lee2019|within', 'kfold5 - transfer', 'below'), ('H2', 'Lee2019|within', 'kfold10 - kfold2', 'below'),
     ('H3', 'Lee2019|within', 'k5s50 - kfold5', 'above'), ('H4', 'Lee2019|within', 'fm5 - kfold5', 'below'),
     ('H5', 'Lee2019|cross', 'kfold5 - transfer', 'below')]
hyp = []
for h, u, c, d in H:
    r = contrasts[(contrasts.unit == u) & (contrasts.model == 'LDA') & (contrasts.target == 0.4) & (contrasts.contrast == c)]
    if len(r):
        r = r.iloc[0]
        ok = (r.hi < 0) if d == 'below' else (r.lo > 0)
        hyp.append(dict(hypothesis=h, unit=u, contrast=c, predicted=d, mean=r['mean'], lo=r.lo, hi=r.hi, n=int(r.n), supported=bool(ok)))
pd.DataFrame(hyp).to_csv(O / 'hypotheses.csv', index=False)

# risk-coverage summaries of the final models
rc = df[df.arm == 'final_rc']
rcp = rc.groupby(['unit', 'subject', 'model'])[['augrc', 'acc_all', 'acc_top40', 'acc_top60', 'acc_top80']].mean().reset_index()
rcrows = []
for (u, model), g in rcp.groupby(['unit', 'model']):
    g = g.sort_values('subject')
    m, lo, hi = boot_ci(g.augrc.values, u)
    rcrows.append(dict(unit=u, model=model, n=len(g), augrc=m, augrc_lo=lo, augrc_hi=hi, acc_all=g.acc_all.mean(),
                       acc_top40=g.acc_top40.mean(), acc_top60=g.acc_top60.mean(), acc_top80=g.acc_top80.mean()))
pd.DataFrame(rcrows).to_csv(O / 'risk_coverage.csv', index=False)

# seed spread of the random arms (mean within-assignment SD over seeds)
sd = (df[df.arm.isin(['mixed2', 'kfold2', 'kfold3', 'kfold5', 'kfold10', 'k5s50', 'fm5'])]
      .groupby(akey)['abs_error'].std(ddof=1).reset_index().groupby(['unit', 'arm', 'model', 'target'])['abs_error'].mean()
      .reset_index().rename(columns={'abs_error': 'mean_seed_sd'}))
sd.to_csv(O / 'seed_spread.csv', index=False)

counts = df[df.arm == 'kfold5'].groupby('unit').agg(participants=('subject', 'nunique')).reset_index()
assign = df[(df.arm == 'transfer') & (df.model == 'LDA') & (df.target == 0.4)].groupby('unit').size().rename('assignments').reset_index()
counts.merge(assign).to_csv(O / 'counts.csv', index=False)
print(counts.merge(assign).to_string(index=False))
print(pd.DataFrame(hyp).round(2).to_string(index=False))
