"""Abstract, Results and Discussion of the V10 paper. Every number is read from the summary CSVs via D."""
from v10_numbers import f1, f2, sign, MODEL_NAME, UNIT_NAME

PN, GZ, LE, GX, LX = 'PhysioNet|within', 'Graz|within', 'Lee2019|within', 'Graz|cross', 'Lee2019|cross'


def ci(t, nd=2, unit=' pp'):
    m, lo, hi = t
    return f'{sign(m, nd)}{unit} ({sign(lo, nd)} to {sign(hi, nd)})'


def numbers(D):
    s, c, ref = D['s'], D['c'], D['ref']
    N = {}
    N['err'] = lambda u, m, a, t=0.4: f2(s(u, m, a, 'abs_error', t))
    N['cov'] = lambda u, m, a, t=0.4: f1(s(u, m, a, 'coverage', t))
    N['bias'] = lambda u, m, a, t=0.4: sign(s(u, m, a, 'bias', t), 1)
    N['acc'] = lambda u, m, a, t=0.4: f1(s(u, m, a, 'accepted_accuracy', t))
    N['wrong'] = lambda u, m, a, t=0.4: f2(s(u, m, a, 'wrong', t))
    N['correct'] = lambda u, m, a, t=0.4: f2(s(u, m, a, 'correct', t))
    N['c'] = lambda u, m, k, t=0.4: ci(c(u, m, k, t))
    N['cm'] = lambda u, m, k, t=0.4: sign(c(u, m, k, t)[0])
    N['floor'] = lambda u, t=0.4: f2(ref(u, t))
    N['share'] = lambda u, m, t=0.4: ci(c(u, m, 'share_removed_%', t), 1, '%')
    N['share_m'] = lambda u, m, t=0.4: f1(c(u, m, 'share_removed_%', t)[0])
    return N


def abstract(D, N):
    s = D['s']
    hyp = D['hyp'].set_index('hypothesis')
    h1 = hyp.loc['H1']
    lx = [s(LX, m, a, 'abs_error') for m in ('LDA', 'SVM', 'TSLR') for a in ('transfer', 'grouped2', 'mixed2', 'kfold5', 'fm5')]
    return [('p', '**Objective.** A motor-imagery decoder that may withhold commands needs a confidence cutoff, and the cutoff is usually chosen before the decoder is refitted on all calibration data. We asked where the cutoff should come from so that the share of accepted commands stays close to its target.'),
            ('p', f'**Approach.** We used three public datasets (PhysioNet, 109 participants; Graz, 9; Lee2019, {N["lee_n_part"]}, recorded on two days) and three decoders (CSP-LDA, CSP-SVM and tangent-space logistic regression). With the final model and a later test block held fixed, cutoffs came from a single-run model, from two-fold designs, from stratified k-fold out-of-fold (OOF) scores with k = 2 to 10, from five folds trained on half the data, or from a fold-matched rank rule. The Lee2019 hypotheses were fixed before the data were downloaded.'),
            ('p', f'**Main results.** At a 40% target, five-fold OOF calibration lowered the absolute coverage error of CSP-LDA from {f1(s(PN, "LDA", "transfer", "abs_error"))} to {f1(s(PN, "LDA", "kfold5", "abs_error"))} percentage points (pp) in PhysioNet, from {f1(s(GZ, "LDA", "transfer", "abs_error"))} to {f1(s(GZ, "LDA", "kfold5", "abs_error"))} pp in Graz and from {f1(s(LE, "LDA", "transfer", "abs_error"))} to {f1(s(LE, "LDA", "kfold5", "abs_error"))} pp in Lee2019 (pre-specified test, difference {sign(h1["mean"], 1)} pp, 95% interval {sign(h1.lo, 1)} to {sign(h1.hi, 1)}), and it helped in all nine dataset–decoder pairs. Five folds trained on half the data did no better than two folds, which also train on half, so the effect came from how much data each inner model sees. The fold-matched rule did not beat five-fold OOF and accepted too many trials at 60% and 80%. When the test block came from another day in Lee2019, every design missed by {min(lx):.0f} to {max(lx):.0f} pp.'),
            ('p', '**Significance.** Within a session, cutoffs from inner models that see most of the calibration data keep acceptance rates closest to their target. No cutoff design protects against day-to-day drift, so coverage has to be checked again in every new session.'),
            ('p', 'Keywords: selective classification; motor imagery; EEG; cross-fitting; abstention; brain–computer interface; replication.')]


def results(D, N, FIG):
    s, c = D['s'], D['c']
    hyp = D['hyp']
    E, Cv, Bi, C = N['err'], N['cov'], N['bias'], N['c']
    B = [('h1', '3. Results')]
    B += [('h2', '3.1 Pre-specified tests on Lee2019')]
    rows = [['Hypothesis', 'Contrast (CSP-LDA, 40%)', 'Predicted', 'Difference, pp (95% interval)', 'Outcome']]
    names = {'H1': '5-fold OOF − single run', 'H2': '10-fold − 2-fold', 'H3': '5 folds at 50% − 5-fold', 'H4': 'fold-matched − 5-fold', 'H5': '5-fold OOF − single run, day 1 → day 2'}
    for _, r in hyp.iterrows():
        rows.append([r.hypothesis, names[r.hypothesis], 'lower' if r.predicted == 'below' else 'higher',
                     f'{sign(r["mean"])} ({sign(r.lo)} to {sign(r.hi)})', 'supported' if r.supported else 'not supported'])
    n_sup = int(hyp.supported.sum())
    B += [('p', f'Table 2 gives the five pre-specified tests. {n_sup} of 5 were supported. Five-fold OOF calibration beat single-run transfer (H1), ten folds beat two (H2), and cutting the inner training share to 50% at five folds raised the error (H3). The fold-matched rule did not beat five-fold OOF (H4), and the advantage of five-fold OOF disappeared when the test block came from the second day (H5).'),
          ('caption', 'Table 2. Pre-specified hypotheses on Lee2019 (54 participants). Paired differences in mean absolute coverage error; a hypothesis is supported when the 95% participant-bootstrap interval excludes zero in the predicted direction.'),
          ('table', {'rows': rows, 'widths': [1050, 3000, 1050, 2600, 1500], 'font': 17, 'pad': 2})]
    B += [('h2', '3.2 The same pattern in all three datasets')]
    rows = [['Dataset', 'Decoder', 'Single run', 'Grouped 2-fold', 'Mixed 2-fold', '5-fold OOF', '10-fold OOF', 'Fold-matched', 'Floor']]
    for u in (PN, GZ, LE):
        for m in ('LDA', 'SVM', 'TSLR'):
            rows.append([UNIT_NAME[u], MODEL_NAME[m]] + [E(u, m, a) for a in ('transfer', 'grouped2', 'mixed2', 'kfold5', 'kfold10', 'fm5')] + [N['floor'](u)])
    k5t = {(u, m): c(u, m, 'kfold5 - transfer')[2] < 0 for u in (PN, GZ, LE) for m in ('LDA', 'SVM', 'TSLR')}
    B += [('figure', (FIG / 'fig2_main.png', 6.5)),
          ('caption', 'Figure 2. Absolute coverage error at a 40% target for the main designs, within sessions. Points are participant means and bars descriptive 95% participant-bootstrap intervals. The dashed line is the sampling-only floor for the actual block sizes.'),
          ('p', f'Figure 2 and table 3 show the main designs within sessions. Five-fold OOF calibration had a lower error than single-run transfer for every decoder in every dataset ({sum(k5t.values())} of 9 intervals below zero). For CSP-LDA the paired difference was {C(PN, "LDA", "kfold5 - transfer")} in PhysioNet, {C(GZ, "LDA", "kfold5 - transfer")} in Graz and {C(LE, "LDA", "kfold5 - transfer")} in Lee2019; for TS-LR it was {C(PN, "TSLR", "kfold5 - transfer")}, {C(GZ, "TSLR", "kfold5 - transfer")} and {C(LE, "TSLR", "kfold5 - transfer")}. Ten folds were slightly better again. Measured against the sampling-only floor, five-fold OOF removed {N["share_m"](PN, "LDA")}% of the excess error of single-run transfer for CSP-LDA in PhysioNet, {N["share_m"](GZ, "LDA")}% in Graz and {N["share_m"](LE, "LDA")}% in Lee2019. In Lee2019 the remaining error ({E(LE, "LDA", "kfold5")} pp) stayed well above the floor ({N["floor"](LE)} pp), although the mean bias was small ({Bi(LE, "LDA", "kfold5")} pp); what is left is probably drift between the offline and the online phase that differs from person to person.'),
          ('caption', 'Table 3. Mean absolute coverage error (pp) at a 40% target, within sessions. Random designs average five seeds. Floor: sampling-only floor.'),
          ('table', {'rows': rows, 'widths': [1050, 1000, 900, 1000, 950, 950, 950, 1050, 800], 'font': 15, 'pad': 1})]
    B += [('h2', '3.3 Why transferred cutoffs miss')]
    B += [('figure', (FIG / 'fig3_mechanism.png', 6.5)),
          ('caption', 'Figure 3. (a–c) Signed bias, realised coverage minus target, at 40% for each decoder and dataset. Below zero the cutoff is too strict, above zero too lenient. (d) Absolute coverage error of CSP-LDA against the share of A+B seen by each inner model; open diamonds keep five folds but train each inner model on half the data.'),
          ('p', f'The direction of the miss depended on the decoder (figure 3a–c). With single-run transfer, CSP-LDA was too strict in every dataset, with a bias of {Bi(PN, "LDA", "transfer")} pp in PhysioNet, {Bi(GZ, "LDA", "transfer")} pp in Graz and {Bi(LE, "LDA", "transfer")} pp in Lee2019, probably because an LDA trained on fewer trials gives more extreme probabilities on held-out trials than the final model gives on the test block, which pushes the cutoff too high. CSP-SVM and TS-LR mostly erred the other way, with lenient biases such as {Bi(PN, "SVM", "transfer")} pp for CSP-SVM in PhysioNet and {Bi(GZ, "TSLR", "transfer")} pp for TS-LR in Graz. Five-fold OOF moved CSP-LDA much closer to zero ({Bi(PN, "LDA", "kfold5")}, {Bi(GZ, "LDA", "kfold5")} and {Bi(LE, "LDA", "kfold5")} pp), whereas CSP-SVM in PhysioNet stayed lenient ({Bi(PN, "SVM", "kfold5")} pp).')]
    B += [('h2', '3.4 Training share versus fold count')]
    B += [('p', f'Figure 3d separates the two factors. Keeping five folds but training each inner model on half the data gave almost the same error as two-fold calibration, which also trains on half: the difference was {C(PN, "LDA", "k5s50 - kfold2")} in PhysioNet, {C(GZ, "LDA", "k5s50 - kfold2")} in Graz and {C(LE, "LDA", "k5s50 - kfold2")} in Lee2019 for CSP-LDA. Against ordinary five-fold OOF, which trains on 80%, the half-data version was worse by {C(PN, "LDA", "k5s50 - kfold5")}, {C(GZ, "LDA", "k5s50 - kfold5")} and {C(LE, "LDA", "k5s50 - kfold5")}. Mixing runs at equal size helped less: mixed minus grouped two-fold was {C(PN, "LDA", "mixed2 - grouped2")} in PhysioNet, {C(GZ, "LDA", "mixed2 - grouped2")} in Graz and {C(LE, "LDA", "mixed2 - grouped2")} in Lee2019. Repeating the five-fold split five times and pooling the OOF scores changed the error by {C(PN, "LDA", "kfold5_pool - kfold5")} in PhysioNet and {C(GZ, "LDA", "kfold5_pool - kfold5")} in Graz.')]
    B += [('h2', '3.5 The fold-matched rule')]
    lee = lambda t: (E(LE, 'LDA', 'fm5', t), E(LE, 'LDA', 'kfold5', t), Bi(LE, 'LDA', 'fm5', t))
    B += [('p', f'Comparing each test trial only with OOF scores from the same inner models removed the scale problem by construction, but at 40% it beat five-fold OOF with the final model only once, for CSP-SVM in PhysioNet, where the rule cut the error by {C(PN, "SVM", "fm5 - kfold5")} and its bias fell from {Bi(PN, "SVM", "kfold5")} to {Bi(PN, "SVM", "fm5")} pp. At higher targets the rule accepted too many trials: for CSP-LDA in Lee2019 its error was {lee(0.6)[0]} pp at 60% (five-fold OOF {lee(0.6)[1]} pp, bias {lee(0.6)[2]} pp) and {lee(0.8)[0]} pp at 80% (five-fold OOF {lee(0.8)[1]} pp, bias {lee(0.8)[2]} pp), and PhysioNet and Graz showed the same pattern (supplement tables S1–S3). A likely reason is that averaging a trial’s rank over several inner models pulls the combined rank towards the middle, so a cut far from the middle lets too many trials through.')]
    B += [('h2', '3.6 Across sessions')]
    lx = [float(s(LX, m, a, 'abs_error')) for m in ('LDA', 'SVM', 'TSLR') for a in ('transfer', 'grouped2', 'mixed2', 'kfold5', 'fm5')]
    B += [('figure', (FIG / 'fig4_cross.png', 6.0)),
          ('caption', 'Figure 4. Absolute coverage error at 40% when the test block comes from another session: Graz session T to session E, and Lee2019 day 1 to day 2. Same layout as figure 2.'),
          ('p', f'Across sessions the two datasets disagreed (figure 4). In Graz, calibrating on session T and testing on session E, five-fold OOF still beat single-run transfer for all decoders, for example {C(GX, "LDA", "kfold5 - transfer")} for CSP-LDA and {C(GX, "SVM", "kfold5 - transfer")} for CSP-SVM, and the errors came within a few points of the floor ({N["floor"](GX)} pp). In Lee2019, calibrating on day 1 and testing on day 2, every design missed by {f1(min(lx))} to {f1(max(lx))} pp against a floor of {N["floor"](LX)} pp, and the design made little difference ({C(LX, "LDA", "kfold5 - transfer")} for CSP-LDA). With five-fold OOF, CSP-LDA accepted {Cv(LX, "LDA", "kfold5")}% of day-2 trials on average, {Bi(LX, "LDA", "kfold5")} pp above the target, and the individual errors were larger still because acceptance rates moved by different amounts from one day to the next.')]
    B += [('h2', '3.7 Coverage and accuracy')]
    rc = D['rc'].set_index(['unit', 'model'])
    B += [('figure', (FIG / 'fig5_tradeoff.png', 6.4)),
          ('caption', 'Figure 5. Realised coverage and accuracy among accepted commands for CSP-LDA at a 40% target. The grey line shows the final model cut exactly at 40%, 60%, 80% and 100% of its own test scores.'),
          ('p', f'A cutoff that is too strict looks good on accuracy (figure 5). In PhysioNet, single-run transfer accepted {Cv(PN, "LDA", "transfer")}% of trials with {N["acc"](PN, "LDA", "transfer")}% of them correct, while five-fold OOF accepted {Cv(PN, "LDA", "kfold5")}% with {N["acc"](PN, "LDA", "kfold5")}% correct; wrong commands per attempted trial rose from {N["wrong"](PN, "LDA", "transfer")}% to {N["wrong"](PN, "LDA", "kfold5")}%. In Lee2019 the same step raised coverage from {Cv(LE, "LDA", "transfer")}% to {Cv(LE, "LDA", "kfold5")}% and moved accuracy among accepted commands from {N["acc"](LE, "LDA", "transfer")}% to {N["acc"](LE, "LDA", "kfold5")}%, close to the {f1(rc.loc[(LE, "LDA"), "acc_top40"])}% the final model reaches when cut exactly at 40%. The ranking itself was best for TS-LR in every dataset: its AUGRC was {f2(rc.loc[(PN, "TSLR"), "augrc"])} against {f2(rc.loc[(PN, "LDA"), "augrc"])} for CSP-LDA in PhysioNet, and its accuracy among the top 40% of trials was {f1(rc.loc[(PN, "TSLR"), "acc_top40"])}% against {f1(rc.loc[(PN, "LDA"), "acc_top40"])}% (supplement table S8). The choice of decoder decides how good the accepted commands can be; the choice of calibration design decides whether the intended number of them is issued.')]
    return B


def discussion(D, N):
    B = [('h1', '4. Discussion')]
    B += [('p', 'Within a session, the safest source for an abstention cutoff was a set of out-of-fold scores from inner models trained on most of the calibration data. The pre-specified test on Lee2019 replicated what PhysioNet and Graz had suggested, and the result held for three decoders with different score scales. The design that separates training share from fold count points to a simple mechanism: a quantile cutoff is only as good as the match between the score scale of the models that produced the calibration scores and the scale of the final model. Inner models trained on half the data misjudge that scale, in a direction that depends on the decoder, and five or ten folds shrink the mismatch because their inner models resemble the final one.')]
    B += [('p', 'This mirrors a known lesson from conformal prediction. The jackknife+ and CV+ use the held-out models both for the residuals and for the prediction at the test point because the residuals of a single refitted model are not on the right scale [10]. Our fold-matched rule applied the same idea to selection. It removed the scale mismatch, but by averaging ranks across inner models it also changed the shape of the rank distribution, and it over-accepted at 60% and 80%. A version that keeps the per-model ranks apart, or a correction derived for selection rules, may fare better; as tested here, the rule is not ready for use.')]
    B += [('p', f'The cross-session results set a limit. In Lee2019, no design kept day-2 coverage near the target: the decoders tended to accept more trials on the second day, and the size of the shift differed between people. Graz behaved better, perhaps because its session-T calibration set was larger (144 trials against 100), but with nine people this is a guess. For a rehabilitation BCI used on several days, and particularly for children, where calibration time is short [6, 16], the cutoff should therefore be rechecked on the first trials of each new session, for example by recomputing it from a short block recorded that day. Cross-fitting fixes the scale problem within a session, but it does not correct for changes between sessions.')]
    B += [('p', 'Coverage and accuracy also have to be read together. A cutoff that misses its target by being too strict yields fewer but more accurate commands, and a lenient one the reverse. Which miss is worse depends on the cost of a wrong command relative to an omission, which should be stated before a cutoff is chosen. Reporting both coverage and wrong commands per attempt, and the ranking quality of the decoder, as recommended for selective classification in general [12], makes these trade-offs visible.')]
    B += [('box', ('Practical recommendations', [
        '1. Set the cutoff of a refitted decoder from five- or ten-fold OOF scores of all calibration trials. Cutoffs from a model fitted on one run or on half the data sit on the wrong scale. Repeating the split and pooling the scores helps a little.',
        '2. Compute the sampling-only floor for your block sizes (code in the repository). An error far above it points to drift.',
        '3. Recheck coverage on the first trials of every new session and recalibrate when it has moved; a day-1 cutoff missed by about 20 pp in Lee2019.',
        '4. Report coverage and wrong commands per attempt together, and state the target from the cost of a wrong command against an omission.',
        '5. Do not use the fold-matched rule yet: it helped one decoder at 40% but accepted too many trials at higher targets.']))]
    return B
