"""Build the V10 paper and supplement (.docx) from the text modules and the summary CSVs."""
import sys
from pathlib import Path
sys.path.insert(0, '/home/claude/scripts')
from v10_build import build
from v10_numbers import load
from v10_text_intro_methods import intro_methods
from v10_text_results import numbers, abstract, results, discussion
from v10_text_end import limitations, availability
from v10_refs import ref_blocks
from v10_supplement import supplement

S = Path('/home/claude/v10out/summary'); FIG = Path('/home/claude/v10out/figures'); OUT = Path('/home/claude/v10build')
OUT.mkdir(exist_ok=True)
TEMPLATE = '/home/claude/v8/MindWave_V8_Note.docx'
TITLE = 'Cross-fitted calibration of abstention cutoffs for refitted motor-imagery decoders: a pre-specified replication across three EEG datasets'

D = load(S)
N = numbers(D)
cnt = D['counts'].set_index('unit')
N.update({
    'lee_n_part': str(int(cnt.loc['Lee2019|within', 'participants'])),
    'lee_n_within': str(int(cnt.loc['Lee2019|within', 'assignments'])),
    'lee_n_cross': str(int(cnt.loc['Lee2019|cross', 'assignments'])),
    'lee_min_class': '20',
    'plan_sha_short': '939c84f2…f7f2',
    'lee_excl_sentence': 'All 108 Lee2019 session files were complete, with 100 offline and 100 online trials and 50 per class, so no session was excluded.',
    'deviations_sentence': 'The analysis followed the plan without deviation. Risk–coverage summaries and accuracy among accepted commands were added as descriptive outcomes; the logistic-regression solver of TS-LR converged for every final Lee2019 model (at most 37 of 100 iterations).',
})
for u in cnt.index:
    N['n_' + u] = str(int(cnt.loc[u, 'participants']))

note = [('title', TITLE), ('subtitle', 'Alikhan Myrzakassym'),
        ('p', 'School-Gymnasium No. 38 named after N. Ondasynov, Shymkent, Kazakhstan'),
        ('p', 'E-mail: alikhanmyrzakassym@gmail.com. ORCID: 0009-0003-1846-8066'),
        ('h1', 'Abstract')]
note += abstract(D, N)
note += intro_methods(N, FIG)
note += results(D, N, FIG)
note += discussion(D, N)
note += limitations(N)
note += availability(N)
note += [('h1', 'References')] + ref_blocks()

v9check = ('For CSP-LDA and CSP-SVM, all 24,360 assignment-level values that this version shares with the previous one '
           '(single-run, grouped, mixed and stratified designs in PhysioNet and Graz, every seed and target) were reproduced exactly.')
supp = supplement(D, N, v9check)
supp += [('p', 'References are numbered as in the main paper. AI assistance is disclosed in the main paper; Claude (Anthropic) computed and wrote this supplement.')]

build(note, TEMPLATE, str(OUT / 'MindWave_V10_Paper.docx'))
build(supp, TEMPLATE, str(OUT / 'MindWave_V10_Supplement.docx'))
print('built')
