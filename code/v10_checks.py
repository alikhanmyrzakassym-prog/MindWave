import sys, warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.argv = [sys.argv[0], str(ROOT / 'data' / 'physionet'), str(ROOT / 'data' / 'graz'),
            str(ROOT / 'data' / 'lee'), str(ROOT / 'results' / 'check_metrics.csv'), 'lee']
import numpy as np
import v10_analysis as v
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings('ignore')
minc, iters, hit = [], [], 0
for subj in range(1, 55):
    d = v.load_lee(subj)
    for sess in (1, 2):
        xo, yo = d[sess]['off']
        for blk in (yo[:50], yo[50:]):
            minc.append(np.bincount(blk, minlength=2).min())
        cov = Covariances('oas').fit_transform(xo)
        lr = LogisticRegression().fit(TangentSpace(metric='riemann').fit_transform(cov, yo), yo)
        iters.append(int(lr.n_iter_[0])); hit += int(lr.n_iter_[0] >= lr.max_iter)
print('Lee min class count in A/B blocks:', min(minc), 'max iter used:', max(iters), 'hit limit:', hit, 'of', len(iters))
