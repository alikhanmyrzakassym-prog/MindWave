"""Supplement of the V10 paper: tables generated straight from the summary CSVs."""
import pandas as pd
from v10_numbers import ARMS, ARM_NAME, MODEL_NAME, UNIT_NAME, f1, f2, arm_table

W_ARM = [2300, 1150, 2000, 2000, 2000]


def supplement(D, N, v9check):
    s, ref = D['s'], D['ref']
    B = [('title', 'Supplementary material'),
         ('subtitle', 'Calibrating abstention cutoffs for refitted motor-imagery EEG decoders'),
         ('p', 'All values were computed for this version from the public recordings with the code in the repository. Errors are mean absolute coverage errors in percentage points (pp) over participants; coverage is the mean realised coverage in %. Random designs average five seeds within each assignment.')]
    B += [('h1', 'S1. Data integrity, reproduction and deviations'),
          ('p', f'PhysioNet (327 EDF files) and Graz (18 MAT files) matched their recorded SHA-256 digests. All 108 Lee2019 session files were downloaded and read without error; every session had 100 offline and 100 online trials with 50 per class, and every calibration block had at least {N["lee_min_class"]} trials of each class, so no session was excluded. Digests are in data/lee2019_download_manifest.csv. {v9check} {N["deviations_sentence"]}')]
    B += [('h1', 'S2. All designs at 40%, 60% and 80%: within-session')]
    for i, u in enumerate(['PhysioNet|within', 'Graz|within', 'Lee2019|within'], 1):
        B += [('caption', f'Table S{i}. {UNIT_NAME[u]} (n = {N["n_" + u]} participants). Mean absolute coverage error in pp, with mean realised coverage (%) in brackets.'),
              ('table', {'rows': arm_table(D, u), 'widths': W_ARM, 'font': 15, 'pad': 1})]
    B += [('h1', 'S3. All designs at 40%, 60% and 80%: cross-session')]
    for i, u in enumerate(['Graz|cross', 'Lee2019|cross'], 4):
        B += [('caption', f'Table S{i}. {UNIT_NAME[u]} (n = {N["n_" + u]} participants). Mean absolute coverage error in pp, with mean realised coverage (%) in brackets.'),
              ('table', {'rows': arm_table(D, u), 'widths': W_ARM, 'font': 15, 'pad': 1})]
    # contrasts
    con = D['con']
    keys = [('kfold5 - transfer', '5-fold − transfer'), ('mixed2 - grouped2', 'mixed 2 − grouped 2'), ('kfold10 - kfold2', '10-fold − 2-fold'),
            ('k5s50 - kfold5', '5-fold 50% − 5-fold'), ('k5s50 - kfold2', '5-fold 50% − 2-fold'), ('fm5 - kfold5', 'fold-matched − 5-fold'),
            ('kfold5_pool - kfold5', 'repeated − single 5-fold')]
    rows = [['Dataset', 'Decoder'] + [k[1] for k in keys]]
    for u in ['PhysioNet|within', 'Graz|within', 'Lee2019|within', 'Graz|cross', 'Lee2019|cross']:
        for m in ('LDA', 'SVM', 'TSLR'):
            r = [UNIT_NAME[u], MODEL_NAME[m]]
            for k, _ in keys:
                x = con[(con.unit == u) & (con.model == m) & (con.target == 0.4) & (con.contrast == k)].iloc[0]
                r.append(f'{x["mean"]:+.2f} [{x.lo:+.2f}, {x.hi:+.2f}]'.replace('-', '−'))
            rows.append(r)
    B += [('h1', 'S4. Paired contrasts at 40%'),
          ('caption', 'Table S6. Paired differences in absolute coverage error (pp) with 95% participant-bootstrap intervals. Negative values favour the first design.'),
          ('table', {'rows': rows, 'widths': [1050, 800, 1100, 1100, 1100, 1100, 1100, 1100, 1100], 'font': 13, 'pad': 1})]
    # accuracy and commands
    rows = [['Dataset', 'Decoder', 'Design', 'Coverage', 'Bias', 'Correct / attempt', 'Wrong / attempt', 'Accuracy among accepted']]
    for u in ['PhysioNet|within', 'Graz|within', 'Lee2019|within']:
        for m in ('LDA', 'SVM', 'TSLR'):
            for a in ('transfer', 'grouped2', 'kfold5', 'fm5'):
                rows.append([UNIT_NAME[u], MODEL_NAME[m], ARM_NAME[a], f2(s(u, m, a, 'coverage')), f'{s(u, m, a, "bias"):+.2f}'.replace('-', '−'),
                             f2(s(u, m, a, 'correct')), f2(s(u, m, a, 'wrong')), f1(s(u, m, a, 'accepted_accuracy'))])
    B += [('h1', 'S5. Commands issued at a 40% target'),
          ('caption', 'Table S7. Realised coverage, signed bias (coverage − target), correct and wrong accepted commands per attempted trial (all %), and accuracy among accepted commands (ratio of means).'),
          ('table', {'rows': rows, 'widths': [1100, 1000, 1700, 1000, 900, 1200, 1200, 1300], 'font': 14, 'pad': 1})]
    # risk-coverage
    rc = D['rc']
    rows = [['Dataset', 'Decoder', 'AUGRC (95% interval)', 'Accuracy, all trials', 'Accuracy, top 40%', 'Top 60%', 'Top 80%']]
    for u in ['PhysioNet|within', 'Graz|within', 'Lee2019|within', 'Graz|cross', 'Lee2019|cross']:
        for m in ('LDA', 'SVM', 'TSLR'):
            x = rc[(rc.unit == u) & (rc.model == m)].iloc[0]
            rows.append([UNIT_NAME[u], MODEL_NAME[m], f'{x.augrc:.2f} ({x.augrc_lo:.2f}–{x.augrc_hi:.2f})', f1(x.acc_all), f1(x.acc_top40), f1(x.acc_top60), f1(x.acc_top80)])
    B += [('h1', 'S6. Ranking quality of the final decoders'),
          ('p', 'AUGRC is the area under the generalised risk–coverage curve (lower is better) [12]. The accuracy columns use the exact top fraction of each final model’s own test scores, the operating point an oracle cutoff would reach. These numbers describe the ranking, which is the same for every calibration design; the designs differ only in where they cut it.'),
          ('caption', 'Table S8. Risk–coverage summaries of the final A+B decoders on the test block (participant means).'),
          ('table', {'rows': rows, 'widths': [1300, 1000, 1900, 1300, 1300, 1100, 1100], 'font': 14, 'pad': 1})]
    # seeds
    sd = D['sd']
    rows = [['Dataset', 'Decoder', 'Mixed 2-fold', '2-fold', '5-fold', '10-fold', '5-fold, 50%', 'Fold-matched']]
    for u in ['PhysioNet|within', 'Graz|within', 'Lee2019|within']:
        for m in ('LDA', 'SVM', 'TSLR'):
            r = [UNIT_NAME[u], MODEL_NAME[m]]
            for a in ('mixed2', 'kfold2', 'kfold5', 'kfold10', 'k5s50', 'fm5'):
                r.append(f2(float(sd[(sd.unit == u) & (sd.model == m) & (sd.target == 0.4) & (sd.arm == a)].mean_seed_sd.iloc[0])))
            rows.append(r)
    B += [('h1', 'S7. How much one shuffle matters'),
          ('caption', 'Table S9. Mean within-assignment standard deviation of the absolute coverage error across the five seeds (pp), 40% target.'),
          ('table', {'rows': rows, 'widths': [1200, 1000, 1150, 1100, 1100, 1100, 1150, 1200], 'font': 14, 'pad': 1})]
    # references and floor
    rows = [['Dataset', 'Target', 'Pooled calibration (n = A+B)', 'Single run (n = B)', 'Known cutoff']]
    for u in ['PhysioNet|within', 'Graz|within', 'Lee2019|within', 'Graz|cross', 'Lee2019|cross']:
        for t in (0.4, 0.6, 0.8):
            rows.append([UNIT_NAME[u], f'{int(t * 100)}%', f2(ref(u, t)), f2(ref(u, t, 'iid_single')), f2(ref(u, t, 'iid_oracle'))])
    B += [('h1', 'S8. Sampling-only floor'),
          ('p', 'Expected absolute coverage error (pp) of an ideal fixed score under exchangeability, from the exact beta-binomial distribution for each assignment’s own n and m and averaged like the observed errors. The known-cutoff column uses Binomial(m, c).'),
          ('caption', 'Table S10. Sampling-only floor by dataset and target.'),
          ('table', {'rows': rows, 'widths': [1700, 900, 2300, 2000, 1700], 'font': 15, 'pad': 1})]
    # frozen reference
    rows = [['Dataset', 'Decoder', 'Frozen one-run decoder', 'Single-run transfer (refitted)']]
    for u in ['PhysioNet|within', 'Graz|within', 'Lee2019|within']:
        for m in ('LDA', 'SVM', 'TSLR'):
            rows.append([UNIT_NAME[u], MODEL_NAME[m], f'{f2(s(u, m, "frozen_ref"))} ({f1(s(u, m, "frozen_ref", "coverage"))})',
                         f'{f2(s(u, m, "transfer"))} ({f1(s(u, m, "transfer", "coverage"))})'])
    B += [('h1', 'S9. A decoder that is never refitted'),
          ('p', 'If the decoder fitted on A were used as it is, the single-run cutoff would come from the same model as the test scores. This frozen decoder is a reference only, because its final model differs from that of all other designs.'),
          ('caption', 'Table S11. Absolute coverage error (pp) and coverage (%) at 40%: frozen one-run decoder versus the same cutoff transferred to the refitted decoder.'),
          ('table', {'rows': rows, 'widths': [1700, 1300, 2800, 3000], 'font': 15, 'pad': 1})]
    return B
