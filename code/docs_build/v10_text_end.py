"""Limitations, data availability and AI disclosure of the V10 paper."""


def limitations(N):
    return [('h1', '5. Limitations'),
            ('p', 'All three datasets are offline recordings from healthy adults, so nothing here shows how a cutoff behaves in closed-loop use, where the decoder’s own feedback changes the EEG, or in children and patients. The Lee2019 online phase does include feedback, which makes its within-session test block a harder and more realistic target than an offline run, but it is still a replay. Graz has nine people, and PhysioNet runs are short, which keeps the sampling-only floor high there. Run order, fatigue and learning are confounded with time in every chronological split.'),
            ('p', 'The analysis on PhysioNet and Graz is exploratory: both datasets had been analysed in earlier versions of this work, and several designs were added after those results were known. The Lee2019 plan was fixed before the data were downloaded and its timing is documented, but it was not registered with a third party. Contrasts other than the five pre-specified hypotheses are not corrected for multiplicity. The sampling-only floor assumes exchangeable scores, which chronological EEG data do not satisfy, and the fold-matched rule inherits that assumption; neither carries a formal guarantee here. Decoder settings were fixed at defaults without tuning, so absolute accuracies are not competitive benchmarks, and other decoders, in particular deep networks with poorly calibrated probabilities, may behave differently.')]


def availability(N):
    return [('h1', 'Data and code availability'),
            ('p', 'The data are public: PhysioNet EEGMMIDB (doi:10.13026/C28G6P), BCI Competition IV 2a [8] and Lee2019 (GigaDB 100542) [9]. Code, the Lee2019 analysis plan, download manifests with SHA-256 digests, per-assignment metrics, summary tables and figures are at https://github.com/alikhanmyrzakassym-prog/mindwave. A completed REFORMS checklist [25] is included there. No raw EEG is redistributed. This is a secondary analysis of public, de-identified recordings, and no new ethics approval was sought.'),
            ('h1', 'Acknowledgement and AI disclosure'),
            ('p', 'AI tools were used extensively. Earlier versions of this work used ChatGPT (OpenAI) and Anara for research ideation, literature discovery, coding, computation, figures and drafting. For this version, Claude (Anthropic) wrote and ran the analysis code for all sections of the Results and the supplement, drew Figures 1–5, searched the literature cited in the Introduction and Discussion, and drafted the text of every section. The author is responsible for the content. All empirical results were computed from public EEG; the sampling-only floor is analytical.')]
