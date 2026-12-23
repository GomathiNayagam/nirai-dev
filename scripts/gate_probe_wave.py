"""(updated) Three models are compared: W+S, W-only and W+spec (waveform + 12 per-read frequency features, no run reference, no kit).
Does the gate need its 7 run-relative summary numbers (and so the 500-read warm-up for the MODEL)?  Same data, same seeds, same 6 epochs, two models:
  W+S   : waveform + 7 summary numbers + kit one-hot (the shipped design)       W-only: waveform only (Net with no extra inputs; no reference reads needed)
Train: 5 base runs + 5 species (native barcode MinION; each non-base set capped at 30,000 reads).  Test (both never in training): melb2 (MinION) and the 4 HG002 PromethION runs (pass/fail folder labels).
Reported: AUC, catch@98 and catch@99.8 with each test set's own good-read threshold.  2 seeds.   usage: gate_probe_wave.py -> results/nirai_gate_probe3_waveform_only.jsonl"""
import os, sys, json, time, numpy as np, torch, torch.nn as nn
REPO = os.path.dirname(os.path.abspath(__file__)).rsplit('/scripts', 1)[0]; sys.path.insert(0, REPO)
from nirai.gate_cnn import Net, normalize, scalars, relative
from sklearn.metrics import roc_auc_score
torch.set_num_threads(8); W = os.path.expanduser('~/rawsamble_work/'); V = W + 'varied/'; CAP = 30000; EP = 6; QC = 10; rng = np.random.default_rng(0); DS = {}
RUNS = {'0424': '20230424_1302_3H_PAO89685_2264ba8c', '0428': '20230428_1310_3H_PAO89685_c9d0d53f', '0429': '20230429_1600_2E_PAO83395_124388f5', '0503': '20230503_1206_2E_PAO83395_ba06e1bb'}
BANDS = [(1, 5), (5, 20), (20, 50), (50, 100), (100, 200), (200, 400), (400, 800), (800, 1600), (1600, 2500)]
def specfeat(raw):
    return np.concatenate([specfeat1(raw[i:i + 4000]) for i in range(0, len(raw), 4000)])      # chunks keep the FFT memory small
def specfeat1(raw):
    """12 per-read features from the raw pA window: log10 share of power in 9 bands (1 Hz-2.5 kHz), log10 total power, log10 jitter (MAD of sample differences), log10 sd.  Needs no run reference."""
    raw = np.asarray(raw, np.float32); x = raw - np.median(raw, 1, keepdims=True); F = np.abs(np.fft.rfft(x * np.hanning(x.shape[1]), axis=1)) ** 2; fr = np.fft.rfftfreq(x.shape[1], 1 / 5000); tot = F[:, 1:].sum(1) + 1e-9
    d = np.diff(raw, axis=1); jit = np.median(np.abs(d - np.median(d, 1, keepdims=True)), 1)
    return np.column_stack([np.log10(F[:, (fr >= a) & (fr < b)].sum(1) / tot + 1e-9) for a, b in BANDS] + [np.log10(tot), np.log10(jit + 1e-6), np.log10(raw.std(1) + 1e-6)]).astype(np.float32)
def add(name, raw, y, kit, ref_idx, group):
    S = scalars(raw); ref = np.median(S[ref_idx], axis=0); DS[name] = dict(X=normalize(raw), S=relative(S, ref), F=specfeat(raw), y=y.astype(np.float32), kit=kit, group=group); print(f'{name:<16} {len(y):6d} reads, bad/fail {100 * y.mean():4.1f}%', flush=True)
z = np.load(W + 'gate_loro/kit_data.npz', allow_pickle=True); e = np.load(W + 'gate_loro/failaug/extra.npz', allow_pickle=True)
for run in ('KPC2_FAX39616', 'ECOLI_ATCC25922', 'RDH275', 'KPC2_FAX76295', 'KPC2_FAX39617'):
    m = z['R'] == run; raw, Q, I = z['XR'][m], z['Q'][m].astype(float), z['I'][m]
    if run == 'RDH275': raw = np.concatenate([raw, e['XE']]); Q = np.concatenate([Q, e['QE']]); I = np.concatenate([I, 100000 + np.arange(len(e['QE']))])
    ok = ~np.isnan(Q); raw, Q, I = raw[ok], Q[ok], I[ok]; add(run, raw, Q < QC, 0, np.argsort(I)[:500], 'base')
for n in ('CJEJ_33560', 'LIVAN_19119', 'SAUR_BPH2947', 'MTB_AMtb1', 'SALM_10708'):
    p = np.load(V + n + '/prefix5000.npz', allow_pickle=True); Q = p['Q'].astype(float); ok = ~np.isnan(Q); add(n, p['X'][ok], Q[ok] < QC, 0, np.argsort(p['I'][ok])[:500], 'hac')
m5 = np.load(W + 'melb2/gate_eval/lc/melb2_prefix5000.npz', allow_pickle=True); Q = m5['QM'].astype(float); ok = ~np.isnan(Q); add('MELB2_Vpara', m5['XM'][ok], Q[ok] < QC, 0, np.argsort(m5['IM'][ok])[:500], 'test')
for k, d in RUNS.items(): p = np.load(V + 'HG002_ALL/' + d + '/prefix5000.npz'); add(f'HG002_{k}', p['X'], p['FAIL'], 2, np.random.default_rng(1).choice(len(p['FAIL']), 500, replace=False), 'test')
train = [n for n in DS if DS[n]['group'] in ('base', 'hac')]; tests = [n for n in DS if DS[n]['group'] == 'test']
def stack(names):
    X, S, F, y, K = [], [], [], [], []
    for n in names:
        d = DS[n]; idx = np.arange(len(d['y']))
        if d['group'] != 'base' and len(idx) > CAP: idx = np.sort(rng.choice(idx, CAP, replace=False))
        X.append(d['X'][idx]); S.append(d['S'][idx]); F.append(d['F'][idx]); y.append(d['y'][idx]); K.append(np.full(len(idx), d['kit']))
    return np.concatenate(X), np.concatenate(S), np.concatenate(F), np.concatenate(y), np.concatenate(K)
def side(mode, S, F, K, st):
    """extra inputs next to the waveform: WS = 7 run-relative summary numbers + kit; spec = 12 frequency features; W = none"""
    if mode == 'WS': return np.hstack([(S - st['S'][0]) / st['S'][1], np.eye(3, dtype=np.float32)[K]]).astype(np.float32)
    if mode == 'spec': return ((F - st['F'][0]) / st['F'][1]).astype(np.float32)
    return np.zeros((len(S), 0), np.float32)
def fit(mode, seed):
    X, S, F, y, K = stack(train); st = {'S': (S.mean(0), S.std(0) + 1e-9), 'F': (F.mean(0), F.std(0) + 1e-9)}; SC = side(mode, S, F, K, st); torch.manual_seed(seed); np.random.seed(seed)
    m = Net(SC.shape[1]); pw = min((1 - y.mean()) / y.mean(), 20.0); opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-2); lf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw)); t0 = time.time()
    for ep in range(EP):
        m.train(); perm = np.random.permutation(len(y)); tot = 0
        for i in range(0, len(perm), 256):
            b = perm[i:i+256]; loss = lf(m(torch.from_numpy(X[b].astype(np.float32))[:, None], torch.from_numpy(SC[b])), torch.from_numpy(y[b])); opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(b)
        print(f'   epoch {ep + 1}/{EP} loss {tot / len(y):.4f} ({time.time() - t0:.0f}s)', flush=True)
    return m, st
def predict(m, X, SC):
    m.eval(); o = []
    with torch.no_grad():
        for i in range(0, len(X), 1024): o.append(torch.sigmoid(m(torch.from_numpy(X[i:i+1024].astype(np.float32))[:, None], torch.from_numpy(SC[i:i+1024]))).numpy())
    return np.concatenate(o)
OUT = open(REPO + '/results/nirai_gate_probe3_waveform_only.jsonl', 'a')
for seed in (0, 1):
    for mode, tag in (('WS', 'W+S (waveform + summary numbers + kit)'), ('W', 'W-only (waveform only)'), ('spec', 'W+spec (waveform + 12 frequency features)')):
        print(f'== {tag} seed {seed}', flush=True); m, st = fit(mode, seed)
        for t in tests:
            d = DS[t]; p = predict(m, d['X'], side(mode, d['S'], d['F'], np.full(len(d['y']), d['kit']), st)); y = d['y']; gd, bd = p[y == 0], p[y == 1]
            o = dict(model=tag, seed=seed, test=t, n=int(len(y)), bad_pct=round(100 * float(y.mean()), 1), auc=round(float(roc_auc_score(y, p)), 3), **{f'catch@{k}': round(float(100 * (bd > np.percentile(gd, k)).mean()), 1) for k in (98, 99.8)})
            OUT.write(json.dumps(o) + '\n'); OUT.flush(); print('  ', o, flush=True)
