"""Download and preprocess the Lee2019 (OpenBMI) motor-imagery recordings, as fixed in
analysis_plan/lee2019_analysis_plan.md.

For every participant (1-54) and session (1-2): download sessS_subjNN_EEG_MI.mat, record its SHA-256,
keep the 20 motor channels, filter each phase (offline = EEG_MI_train, online = EEG_MI_test) on its own
with MNE's default 7-32 Hz FIR band-pass, epoch 0.5-3.5 s after cue onset (inclusive), decimate
1000 Hz -> 250 Hz, save float32 epochs, then delete the raw file.
Usage: python -I lee2019_prepare.py <work_dir> <out_dir>
"""
import os
for k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[k] = '1'
import sys, hashlib, subprocess, time, csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy.io import loadmat
import mne

mne.set_log_level('ERROR')
WORK, OUT = Path(sys.argv[1]), Path(sys.argv[2])
WORK.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
BASE = 'https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/10.5524/100001_101000/100542'
CHANS = ['FC5', 'FC3', 'FC1', 'FC2', 'FC4', 'FC6', 'C5', 'C3', 'C1', 'Cz', 'C2', 'C4', 'C6',
         'CP5', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 'CP6']
JOBS = [(sess, subj) for subj in range(1, 55) for sess in (1, 2)]


def fname(sess, subj):
    return f'sess{sess:02d}_subj{subj:02d}_EEG_MI.mat'


def download(job):
    sess, subj = job
    f = WORK / fname(sess, subj)
    out = OUT / f'lee_s{subj:02d}_sess{sess}.npz'
    if out.exists():
        return job, None, 'done'
    url = f'{BASE}/session{sess}/s{subj}/{fname(sess, subj)}'
    for attempt in range(4):
        r = subprocess.run(['curl', '-s', '-f', '--retry', '3', '-o', str(f), url])
        if r.returncode == 0 and f.exists() and f.stat().st_size > 1e6:
            return job, f, 'ok'
        time.sleep(5)
    return job, None, f'download failed ({r.returncode})'


def phase_epochs(s):
    ch = [str(c) for c in s.chan]
    idx = [ch.index(c) for c in CHANS]
    data = np.asarray(s.x, dtype=np.float64)[:, idx].T * 1e-6
    info = mne.create_info(CHANS, float(s.fs), 'eeg')
    raw = mne.io.RawArray(data, info)
    raw.filter(7., 32.)
    onsets = np.asarray(s.t, dtype=int).ravel()
    order = np.argsort(onsets, kind='stable')
    onsets = onsets[order]
    y = (np.asarray(s.y_dec).ravel()[order] == 1).astype(int)  # 1 = right, 2 = left in OpenBMI
    events = np.c_[onsets, np.zeros_like(onsets), y + 1]
    ep = mne.Epochs(raw, events, tmin=0.5, tmax=3.5, baseline=None, decim=4, preload=True,
                    reject_by_annotation=False)
    keep = ep.selection
    return ep.get_data().astype(np.float32), y[keep], int(len(onsets))


def process(job, f):
    sess, subj = job
    h = hashlib.sha256()
    with open(f, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b''):
            h.update(chunk)
    size = f.stat().st_size
    d = loadmat(str(f), squeeze_me=True, struct_as_record=False, verify_compressed_data_integrity=False)
    Xo, yo, no = phase_epochs(d['EEG_MI_train'])
    Xn, yn, nn = phase_epochs(d['EEG_MI_test'])
    np.savez(OUT / f'lee_s{subj:02d}_sess{sess}.npz', X_off=Xo, y_off=yo, X_on=Xn, y_on=yn)
    del d
    f.unlink()
    return dict(file=f.name, sha256=h.hexdigest(), bytes=size, n_off=len(yo), n_on=len(yn),
                off_right=int(yo.sum()), on_right=int(yn.sum()), events_off=no, events_on=nn)


if __name__ == '__main__':
    man_path = OUT / 'download_manifest.csv'
    rows = []
    if man_path.exists():
        rows = list(csv.DictReader(open(man_path)))
    t0 = time.time()
    with ThreadPoolExecutor(3) as pool:
        futures = []
        pending = list(JOBS)
        # keep at most 4 downloads in flight / on disk
        while pending or futures:
            while pending and len(futures) < 4:
                futures.append(pool.submit(download, pending.pop(0)))
            fut = futures.pop(0)
            job, f, status = fut.result()
            if status == 'done':
                continue
            if f is None:
                rows.append(dict(file=fname(*job), sha256='', bytes=0, n_off=0, n_on=0, off_right=0,
                                 on_right=0, events_off=0, events_on=0, status=status))
            else:
                try:
                    r = process(job, f); r['status'] = 'ok'; rows.append(r)
                except Exception as e:  # unreadable file -> excluded, reported
                    rows.append(dict(file=fname(*job), sha256='', bytes=0, n_off=0, n_on=0, off_right=0,
                                     on_right=0, events_off=0, events_on=0, status=f'error: {e}'))
                    if f.exists():
                        f.unlink()
            with open(man_path, 'w', newline='') as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[-1].keys())); w.writeheader(); w.writerows(rows)
            print(f'{len(rows)}/{len(JOBS)} {job} {rows[-1]["status"]} {time.time() - t0:.0f}s', flush=True)
    print('finished', time.time() - t0)
