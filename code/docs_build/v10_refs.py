"""Reference list shared by the V10 paper and supplement (numbered as cited in the text)."""
REFS = [
    'Ganeshkumar M, Ang K K and So R Q 2017 Reject option to reduce false prediction rates for EEG-motor imagery based BCI. Proc. IEEE EMBC 2964–7. doi:10.1109/EMBC.2017.8037479',
    'Milanés-Hermosilla D et al 2023 Robust motor imagery tasks classification approach using Bayesian neural network. Sensors 23 703. doi:10.3390/s23020703',
    'Suurmeijer J, de Jong I P, Valdenegro-Toro M and Sburlea A I 2025 Uncertainty quantification for motor imagery BCI: machine learning vs deep learning. Proc. IEEE MLSP. doi:10.1109/MLSP62443.2025.11204214',
    'Pugnana A and Ruggieri S 2023 A model-agnostic heuristics for selective classification. Proc. AAAI 37 9461–9. doi:10.1609/aaai.v37i8.26133',
    'Pugnana A, Perini L, Davis J and Ruggieri S 2024 Deep neural network benchmarks for selective classification. J. Data-centric Mach. Learn. Res. arXiv:2401.12708',
    'Fierro-Marrero J et al 2024 Motor imagery ability in children and adolescents with cerebral palsy: a systematic review and evidence map. Front. Neurol. 15 1325548. doi:10.3389/fneur.2024.1325548',
    'Schalk G 2009 EEG Motor Movement/Imagery Dataset v1.0.0. PhysioNet. doi:10.13026/C28G6P',
    'Brunner C, Leeb R, Müller-Putz G R, Schlögl A and Pfurtscheller G 2008 BCI Competition 2008 – Graz data set A. Dataset description. https://www.bbci.de/competition/iv/desc_2a.pdf',
    'Lee M-H, Kwon O-Y, Kim Y-J, Kim H-K, Lee Y-E, Williamson J, Fazli S and Lee S-W 2019 EEG dataset and OpenBMI toolbox for three BCI paradigms: an investigation into BCI illiteracy. GigaScience 8 giz002. doi:10.1093/gigascience/giz002',
    'Barber R F, Candès E J, Ramdas A and Tibshirani R J 2021 Predictive inference with the jackknife+. Ann. Statist. 49 486–507. doi:10.1214/20-AOS1965',
    'Vovk V 2015 Cross-conformal predictors. Ann. Math. Artif. Intell. 74 9–28',
    'Traub J, Bungert T J, Lüth C T, Baumgartner M, Maier-Hein K H, Maier-Hein L and Jäger P F 2024 Overcoming common flaws in the evaluation of selective classification systems. Adv. Neural Inf. Process. Syst. 37. arXiv:2407.01032',
    'Geifman Y and El-Yaniv R 2017 Selective classification for deep neural networks. Adv. Neural Inf. Process. Syst. 30',
    'Barachant A, Bonnet S, Congedo M and Jutten C 2012 Multiclass brain–computer interface classification by Riemannian geometry. IEEE Trans. Biomed. Eng. 59 920–8. doi:10.1109/TBME.2011.2172210',
    'Barachant A, Bonnet S, Congedo M and Jutten C 2013 Classification of covariance matrices using a Riemannian-based kernel for BCI applications. Neurocomputing 112 172–8',
    'Saadatyar R, Damiano D and Behboodi A 2026 Enabling rapid calibration of BCI systems that detect movement-related cortical potentials in children with cerebral palsy. arXiv:2607.19417',
    'Gramfort A et al 2013 MEG and EEG data analysis with MNE-Python. Front. Neurosci. 7 267. doi:10.3389/fnins.2013.00267',
    'Ledoit O and Wolf M 2004 A well-conditioned estimator for large-dimensional covariance matrices. J. Multivar. Anal. 88 365–411',
    'Pedregosa F et al 2011 Scikit-learn: machine learning in Python. J. Mach. Learn. Res. 12 2825–30',
    'Chen Y, Wiesel A, Eldar Y C and Hero A O 2010 Shrinkage algorithms for MMSE covariance estimation. IEEE Trans. Signal Process. 58 5016–29',
    'Barachant A et al 2026 pyRiemann: machine learning for multivariate data with Riemannian geometry, version 0.12 (software). https://github.com/pyRiemann/pyRiemann',
    'Lotte F, Bougrain L, Cichocki A, Clerc M, Congedo M, Rakotomamonjy A and Yger F 2018 A review of classification algorithms for EEG-based brain–computer interfaces: a 10 year update. J. Neural Eng. 15 031005. doi:10.1088/1741-2552/aab2f2',
    'Jayaram V and Barachant A 2018 MOABB: trustworthy algorithm benchmarking for BCIs. J. Neural Eng. 15 066011. doi:10.1088/1741-2552/aadea0',
    'Chevallier S et al 2024 The largest EEG-based BCI reproducibility study for open science: the MOABB benchmark. arXiv:2404.15319',
    'Kapoor S et al 2024 REFORMS: consensus-based recommendations for machine-learning-based science. Sci. Adv. 10 eadk3452. doi:10.1126/sciadv.adk3452',
]


def ref_blocks():
    return [('p', f'[{i}] {r}.') for i, r in enumerate(REFS, 1)]
