"""EMBC-style 4-page version of MindWave V10 (IEEEtran conference). Numbers are read from the summary CSVs."""
import sys, shutil, subprocess
from pathlib import Path
sys.path.insert(0, '/home/claude/scripts')
from v10_numbers import load, f1, f2, sign
from v10_text_results import numbers

S = Path('/home/claude/v10out/summary'); FIG = Path('/home/claude/v10out/figures'); OUT = Path('/home/claude/embc_tex')
D = load(S); N = numbers(D); s, c, ref = D['s'], D['c'], D['ref']
PN, GZ, LE, GX, LX = 'PhysioNet|within', 'Graz|within', 'Lee2019|within', 'Graz|cross', 'Lee2019|cross'
MODEL = {'LDA': 'CSP-LDA', 'SVM': 'CSP-SVM', 'TSLR': 'TS-LR'}


def ci(t, nd=1):
    m, lo, hi = t
    return f'{sign(m, nd)} ({sign(lo, nd)} to {sign(hi, nd)})'


hyp = D['hyp'].set_index('hypothesis')
names = {'H1': '5-fold OOF $-$ single run', 'H2': '10-fold $-$ 2-fold', 'H3': '5 folds at 50\\% $-$ 5-fold',
         'H4': 'fold-matched $-$ 5-fold', 'H5': 'H1, day 1 $\\rightarrow$ day 2'}
hrows = '\n'.join(f'{h} & {names[h]} & {ci((r["mean"], r.lo, r.hi))} & {"yes" if r.supported else "no"} \\\\' for h, r in hyp.iterrows())
MAINROWS = '\n'.join(f"{u.split('|')[0] if m == 'LDA' else ''} & {MODEL[m]} & " + ' & '.join(f1(s(u, m, a, 'abs_error')) for a in ('transfer', 'grouped2', 'kfold5', 'kfold10', 'fm5')) + ' \\\\' for u in (PN, GZ, LE) for m in ('LDA', 'SVM', 'TSLR'))
lx = [s(LX, m, a, 'abs_error') for m in ('LDA', 'SVM', 'TSLR') for a in ('transfer', 'grouped2', 'mixed2', 'kfold5', 'fm5')]
E = lambda u, m, a, t=0.4: f1(s(u, m, a, 'abs_error', t))
B = lambda u, m, a, t=0.4: sign(s(u, m, a, 'bias', t), 1)
C = lambda u, m, k, t=0.4: ci(c(u, m, k, t))

tex = r'''\documentclass[letterpaper, 10 pt, conference]{IEEEtran}
\IEEEoverridecommandlockouts
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{newunicodechar}
\newunicodechar{−}{\ensuremath{-}}
\newunicodechar{→}{\ensuremath{\rightarrow}}
\usepackage{graphicx,amsmath,booktabs,cite}
\usepackage[hidelinks]{hyperref}
\title{\LARGE \bf Cross-Fitted Calibration of Abstention Cutoffs\\ for Refitted Motor-Imagery Decoders}
% Add affiliation and e-mail before submission.
\author{Alikhan Myrzakassym}
\begin{document}
\maketitle
\thispagestyle{empty}
\pagestyle{empty}
\begin{abstract}
A motor-imagery decoder that may withhold commands needs a confidence cutoff, and the cutoff is usually chosen before the decoder is refitted on all calibration data. We compared where that cutoff should come from on three public datasets (PhysioNet, 109 participants; Graz, 9; Lee2019, 54, recorded on two days) with three decoders (CSP-LDA, CSP-SVM, tangent-space logistic regression). With the final model and a later test block fixed, cutoffs came from a single-run model, two-fold designs, stratified $k$-fold out-of-fold (OOF) scores, five folds trained on half the data, or a fold-matched rank rule. Hypotheses for Lee2019 were fixed before its data were downloaded. At a 40\% target, five-fold OOF calibration lowered the absolute coverage error of CSP-LDA from ''' + E(PN, 'LDA', 'transfer') + ' to ' + E(PN, 'LDA', 'kfold5') + ' percentage points (pp) in PhysioNet, ' + E(GZ, 'LDA', 'transfer') + ' to ' + E(GZ, 'LDA', 'kfold5') + ' pp in Graz and ' + E(LE, 'LDA', 'transfer') + ' to ' + E(LE, 'LDA', 'kfold5') + r''' pp in Lee2019, and it helped all nine dataset--decoder pairs. Five folds trained on half the data matched two-fold calibration, so the share of data seen by each inner model drove the effect. The fold-matched rule gave no further gain, and across days every design missed by about 20~pp. Within a session, cutoffs should come from five- or ten-fold OOF scores; across sessions, coverage has to be checked again.
\end{abstract}

\section{Introduction}
\begin{figure*}[t]
\centering
\includegraphics[width=0.82\textwidth]{fig1_designs.png}
\caption{Calibration designs. The final model is fitted on blocks A+B and decides on the later block C; only the source of the calibration scores changes. The fold-matched rule ranks each test trial among the OOF scores of the same inner models.}
\label{fig:designs}
\end{figure*}

A brain--computer interface (BCI) that can hold back uncertain commands trades coverage, the share of attempts on which a command is issued, against wrong commands. Motor-imagery studies have used reject options and uncertainty estimates for this purpose \cite{ganesh2017,milanes2023,suurmeijer2025}, and CSP-based linear decoders rank their own uncertainty well \cite{suurmeijer2025}. The weak point is the cutoff. It is often chosen on scores from one fitted model, while the decoder in use has been refitted on all calibration data. A quantile cutoff is indifferent to the scale of the scores only when calibration and test scores come from the same model, and short EEG recordings make scale changes between models likely. Calibration time is also scarce in the applications that motivate this work, such as pediatric rehabilitation \cite{fierro2024,saadatyar2026}.

Cross-fitting addresses the scale problem in selective classification by setting the cutoff from out-of-fold (OOF) scores \cite{pugnana2023}. In conformal prediction, the jackknife+ and CV+ use held-out models also at the test point and obtain coverage guarantees \cite{barber2021}, as do cross-conformal predictors \cite{vovk2015}. Evaluation practice asks for risk and coverage to be reported together \cite{traub2024}, and BCI benchmarks warn that methods validated on one small dataset often fail on others \cite{jayaram2018}. We therefore tested, on three public datasets and three decoders, whether cross-fitted cutoffs keep the intended acceptance rate, whether the inner training share or the number of folds matters, and whether a fold-matched rank rule in the spirit of CV+ helps. For the largest dataset, the hypotheses were fixed before the data were downloaded.

\section{Methods}
\begin{figure*}[t]
\centering
\includegraphics[width=0.95\textwidth]{fig2_main.png}
\caption{Absolute coverage error at a 40\% target within sessions. Points: participant means; bars: 95\% bootstrap intervals; dashed line: sampling-only floor.}
\label{fig:main}
\end{figure*}

\subsection{Data and decoders}
PhysioNet EEGMMIDB (runs 04/08/12, 64 channels) \cite{schalk2009}, BCI Competition IV 2a (Graz, 22 channels, two sessions) \cite{brunner2008} and Lee2019 (20 motor channels, offline then online phase on each of two days) \cite{lee2019} were filtered at 7--32~Hz per run or phase and epoched 0.5--3.5~s after the cue. CSP (six components, Ledoit--Wolf) fed LDA or a linear SVM; TS-LR used OAS covariances in the Riemannian tangent space with logistic regression \cite{barachant2012}. Confidence was $|2P(\mathrm{right})-1|$ or the absolute SVM margin. Every learned step saw only its own training trials, and decoder settings were fixed defaults without tuning.

\begin{table}[t]
\caption{Datasets and assignments}
\label{tab:data}
\centering
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}lccc@{}}
\toprule
 & PhysioNet & Graz & Lee2019 \\
\midrule
Participants & 109 & 9 & 54 \\
EEG channels & 64 & 22 & 20 of 62 \\
Trials in A / B / C & $\approx$15 / 15 / 15 & 24 / 24 / 24 & 50 / 50 / 100 \\
Within-session assignments & 109 & 36 & 108 \\
Cross-session assignments & -- & 9 & 54 \\
\bottomrule
\end{tabular}
\end{table}

\subsection{Assignments and calibration designs}
Each assignment has earlier blocks A and B and a later test block C; the final decoder is fitted on A+B and C is never used for fitting or cutoffs. Within sessions we used runs 04/08/12 (PhysioNet), runs 1--3 or 4--6 (Graz) and offline trials 1--50/51--100 with the online phase as C (Lee2019); across sessions, Graz session T to E and Lee2019 day 1 to day 2. Except for the fold-matched rule, every design sets the cutoff at the empirical higher quantile at $1-c$ of a set of calibration scores and accepts a test trial when the final model's confidence reaches it (Fig.~\ref{fig:designs}):
\begin{itemize}
\item \emph{single run}: a model fitted on A scores B;
\item \emph{grouped two-fold}: A$\rightarrow$B and B$\rightarrow$A, pooled;
\item \emph{mixed two-fold}: a random split of A+B with the sizes and class counts of A and B;
\item \emph{stratified $k$-fold}: OOF scores with $k=2,3,5,10$, so each inner model sees 50--90\% of A+B;
\item \emph{five folds at 50\%}: five folds whose inner models see a random half of A+B, which separates training share from fold count;
\item \emph{repeated five-fold}: OOF scores of five shuffles pooled.
\end{itemize}
The fold-matched rule scores each test trial with every inner five-fold model and accepts it when at least $r=\lceil (n-1)(1-c)\rceil+1$ of the $n$ calibration trials have an OOF confidence no higher than the test trial under the same inner model. Random designs used five seeds.

\subsection{Outcomes and pre-specified test}
The outcome was the absolute coverage error $|\mathrm{coverage}-c|$ in pp, averaged within and then across participants, with 95\% participant-bootstrap intervals (10\,000 draws). Under exchangeable scores the higher quantile picks the order statistic $r$, the population acceptance of the cutoff follows a Beta$(n+1-r,r)$ law, and the number of accepted test trials is beta-binomial with $m$ trials; the expected $|K/m-c|$ for each assignment's own $n$ and $m$ is the sampling-only floor. We also report the signed bias (coverage minus target), accuracy among accepted commands and wrong commands per attempt. For Lee2019, five hypotheses (CSP-LDA, $c=0.4$; Table~\ref{tab:h}) and the decision rule were written before download and pushed to the public repository before analysis.

\section{Results}
Five-fold OOF calibration beat single-run transfer for every decoder in every dataset within sessions (Fig.~\ref{fig:main}); for CSP-LDA the paired difference was ''' + C(PN, 'LDA', 'kfold5 - transfer') + ' pp in PhysioNet, ' + C(GZ, 'LDA', 'kfold5 - transfer') + ' pp in Graz and ' + C(LE, 'LDA', 'kfold5 - transfer') + r''' pp in Lee2019. Transferred cutoffs erred in a decoder-specific direction: CSP-LDA was too strict (bias ''' + B(PN, 'LDA', 'transfer') + ', ' + B(GZ, 'LDA', 'transfer') + ' and ' + B(LE, 'LDA', 'transfer') + r'''~pp), CSP-SVM and TS-LR mostly too lenient. Three of the five pre-specified hypotheses held (Table~\ref{tab:h}), and Table~\ref{tab:main} lists the errors for all decoders.

\begin{table}[t]
\caption{Absolute coverage error (pp) at 40\% within sessions}
\label{tab:main}
\centering
\setlength{\tabcolsep}{3.2pt}
\begin{tabular}{@{}llccccc@{}}
\toprule
Data & Decoder & Single & Grouped & 5-fold & 10-fold & Fold- \\
 & & run & 2-fold & OOF & OOF & matched \\
\midrule
''' + MAINROWS + r'''
\bottomrule
\end{tabular}
\end{table}

\begin{figure*}[t]
\centering
\includegraphics[width=0.86\textwidth]{fig3_mechanism.png}
\caption{(a--c) Signed bias at 40\%: below zero the cutoff is too strict. (d) CSP-LDA error against the share of A+B seen by each inner model; open diamonds keep five folds but train inner models on half the data.}
\label{fig:mech}
\end{figure*}

Training share explained the gain. Five folds with half-data inner models differed from two-fold calibration by only ''' + C(PN, 'LDA', 'k5s50 - kfold2') + ' pp (PhysioNet), ' + C(GZ, 'LDA', 'k5s50 - kfold2') + ' pp (Graz) and ' + C(LE, 'LDA', 'k5s50 - kfold2') + r''' pp (Lee2019), but were worse than ordinary five-fold OOF. The fold-matched rule matched five-fold OOF at 40\%, helped CSP-SVM in PhysioNet (''' + C(PN, 'SVM', 'fm5 - kfold5') + r''' pp) and accepted too many trials at 60\% and 80\%. Across sessions, five-fold OOF still helped in Graz (CSP-LDA ''' + C(GX, 'LDA', 'kfold5 - transfer') + r''' pp), but in Lee2019 all designs missed by ''' + f'{min(lx):.0f}' + ' to ' + f'{max(lx):.0f}' + ' pp against a floor of ' + f1(ref(LX)) + r'''~pp. With five-fold OOF, CSP-LDA accepted ''' + N['cov'](LX, 'LDA', 'kfold5') + r'''\% of day-2 trials on average, and individual acceptance rates shifted by different amounts between days.

The ranking of the designs held at higher targets. At 60\% and 80\%, five-fold OOF lowered the CSP-LDA error relative to single-run transfer by ''' + sign(-c(PN, 'LDA', 'kfold5 - transfer', 0.6)[0], 1).replace('+', '') + ' and ' + sign(-c(PN, 'LDA', 'kfold5 - transfer', 0.8)[0], 1).replace('+', '') + r'''~pp in PhysioNet and by ''' + sign(-c(LE, 'LDA', 'kfold5 - transfer', 0.6)[0], 1).replace('+', '') + ' and ' + sign(-c(LE, 'LDA', 'kfold5 - transfer', 0.8)[0], 1).replace('+', '') + r'''~pp in Lee2019, and ten folds came within a few points of the floor in Lee2019 at 80\% (''' + E(LE, 'LDA', 'kfold10', 0.8) + ' versus ' + f1(ref(LE, 0.8)) + r'''~pp). Pooling five shuffles of the five-fold split lowered the CSP-LDA error by a further ''' + f1(-c(PN, 'LDA', 'kfold5_pool - kfold5')[0]) + r'''~pp in PhysioNet.

Coverage and accuracy moved together. In PhysioNet, single-run transfer accepted ''' + N['cov'](PN, 'LDA', 'transfer') + r'''\% of trials with ''' + N['acc'](PN, 'LDA', 'transfer') + r'''\% correct, five-fold OOF ''' + N['cov'](PN, 'LDA', 'kfold5') + r'''\% with ''' + N['acc'](PN, 'LDA', 'kfold5') + r'''\% correct, so wrong commands per attempt rose from ''' + N['wrong'](PN, 'LDA', 'transfer') + r'''\% to ''' + N['wrong'](PN, 'LDA', 'kfold5') + r'''\%. TS-LR ranked trials best in every dataset (lowest area under the generalised risk--coverage curve \cite{traub2024}).

\begin{table}[t]
\caption{Pre-specified tests on Lee2019 (54 participants)}
\label{tab:h}
\centering
\begin{tabular}{@{}llcc@{}}
\toprule
 & Contrast (CSP-LDA, 40\%) & Difference, pp (95\% CI) & Held \\
\midrule
''' + hrows + r'''
\bottomrule
\end{tabular}
\end{table}

\section{Discussion and conclusion}
A quantile cutoff works when the calibration scores share the scale of the final decoder. Inner models trained on most of the calibration data come closest, which is why five- or ten-fold OOF calibration was the most reliable choice in all three datasets, while the fold count itself mattered little once the training share was fixed. The direction of the error depended on the decoder: LDA fitted on fewer trials produced more extreme probabilities and therefore too strict a cutoff, whereas the SVM and TS-LR cutoffs were mostly too lenient. Averaging ranks across inner models, as the fold-matched rule does, removed the scale problem but compressed the rank distribution, which let too many trials through at high targets; the rule is not ready for use.

Day-to-day drift in Lee2019 was beyond the reach of any design. A rehabilitation BCI used on several days should therefore recheck coverage on the first trials of each session and recalibrate when it has moved. In practice we recommend (i) setting the cutoff of a refitted decoder from five- or ten-fold OOF scores of all calibration trials, (ii) comparing the observed error with the sampling-only floor for the actual block sizes, and (iii) reporting coverage and wrong commands per attempt together, with the target chosen from the cost of a wrong command relative to an omission.

The data are offline recordings from healthy adults, PhysioNet and Graz had been analysed before (so their new results are exploratory), and the Lee2019 plan was public but not registered with a third party. Closed-loop and pediatric use remain to be tested. Code, the analysis plan, download manifests and all results are at \url{https://github.com/alikhanmyrzakassym-prog/mindwave}.

\section*{Acknowledgment}
AI tools were used extensively. ChatGPT (OpenAI) and Anara supported ideation, literature discovery, coding, computation, figures and drafting of earlier versions. Claude (Anthropic) wrote and ran the analysis code for all results, drew the figure, searched the literature and drafted every section of this paper. The author is responsible for the content.

\begin{thebibliography}{10}
\bibitem{ganesh2017} M. Ganeshkumar, K. K. Ang and R. Q. So, ``Reject option to reduce false prediction rates for EEG-motor imagery based BCI,'' in \emph{Proc. IEEE EMBC}, 2017, pp. 2964--2967.
\bibitem{suurmeijer2025} J. Suurmeijer, I. P. de Jong, M. Valdenegro-Toro and A. I. Sburlea, ``Uncertainty quantification for motor imagery BCI: machine learning vs deep learning,'' in \emph{Proc. IEEE MLSP}, 2025.
\bibitem{pugnana2023} A. Pugnana and S. Ruggieri, ``A model-agnostic heuristics for selective classification,'' in \emph{Proc. AAAI}, vol. 37, 2023, pp. 9461--9469.
\bibitem{barber2021} R. F. Barber, E. J. Candès, A. Ramdas and R. J. Tibshirani, ``Predictive inference with the jackknife+,'' \emph{Ann. Statist.}, vol. 49, pp. 486--507, 2021.
\bibitem{schalk2009} G. Schalk, ``EEG Motor Movement/Imagery Dataset v1.0.0,'' PhysioNet, 2009, doi:10.13026/C28G6P.
\bibitem{brunner2008} C. Brunner, R. Leeb, G. R. Müller-Putz, A. Schlögl and G. Pfurtscheller, ``BCI Competition 2008 -- Graz data set A,'' 2008.
\bibitem{lee2019} M.-H. Lee \emph{et al.}, ``EEG dataset and OpenBMI toolbox for three BCI paradigms: an investigation into BCI illiteracy,'' \emph{GigaScience}, vol. 8, giz002, 2019.
\bibitem{milanes2023} D. Milanés-Hermosilla \emph{et al.}, ``Robust motor imagery tasks classification approach using Bayesian neural network,'' \emph{Sensors}, vol. 23, 703, 2023.
\bibitem{fierro2024} J. Fierro-Marrero \emph{et al.}, ``Motor imagery ability in children and adolescents with cerebral palsy: a systematic review and evidence map,'' \emph{Front. Neurol.}, vol. 15, 1325548, 2024.
\bibitem{saadatyar2026} R. Saadatyar, D. Damiano and A. Behboodi, ``Enabling rapid calibration of BCI systems that detect movement-related cortical potentials in children with cerebral palsy,'' arXiv:2607.19417, 2026.
\bibitem{vovk2015} V. Vovk, ``Cross-conformal predictors,'' \emph{Ann. Math. Artif. Intell.}, vol. 74, pp. 9--28, 2015.
\bibitem{traub2024} J. Traub \emph{et al.}, ``Overcoming common flaws in the evaluation of selective classification systems,'' in \emph{Adv. Neural Inf. Process. Syst.}, vol. 37, 2024.
\bibitem{jayaram2018} V. Jayaram and A. Barachant, ``MOABB: trustworthy algorithm benchmarking for BCIs,'' \emph{J. Neural Eng.}, vol. 15, 066011, 2018.
\bibitem{barachant2012} A. Barachant, S. Bonnet, M. Congedo and C. Jutten, ``Multiclass brain--computer interface classification by Riemannian geometry,'' \emph{IEEE Trans. Biomed. Eng.}, vol. 59, pp. 920--928, 2012.
\end{thebibliography}
\end{document}
'''
(OUT / 'mindwave_v10_embc.tex').write_text(tex)
for fname in ('fig1_designs.png', 'fig2_main.png', 'fig3_mechanism.png'):
    shutil.copy(FIG / fname, OUT / fname)
for _ in range(2):
    r = subprocess.run(['pdflatex', '-interaction=nonstopmode', 'mindwave_v10_embc.tex'], cwd=OUT, capture_output=True, text=True)
print('pdflatex exit', r.returncode)
log = (OUT / 'mindwave_v10_embc.log').read_text(errors='ignore')
print([l for l in log.splitlines() if l.startswith('!') or 'Overfull' in l][:8])
