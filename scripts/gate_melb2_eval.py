"""Gate on a NEW held-out run: melb2 (ATCC 17802, V. parahaemolyticus, FLO-MIN114, SQK-NBD114-96), first 50,000 reads in arrival order.
Labels: mean Q < 10 from the PUBLIC NanoVarBench Dorado hac calls (SRR28370669), same Q<10 definition as the other runs.  1,975 reads have no public call:
primary eval excludes them; a sensitivity eval treats them as low (unknown, probably fail-folder reads).  melb2 is NEVER in training.
 base = every other run's stream reads (as in gate_rdh275_failaug.py T2 'base'), aug = base + extra RDH275 fail/pass reads (T2 'aug').
Also: saved scalar gate (rdh275_gate_0.4s.joblib) AUC, and CalibratedGate (label-free rolling threshold) in arrival order.
Reuses gate_loro/kit_data.npz and gate_loro/failaug/extra.npz.   usage: gate_melb2_eval.py  (nice it)"""
import os, sys, numpy as np, pandas as pd, pod5, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)).rsplit('/scripts', 1)[0])
from nirai.features import read_pa, signal_features
from nirai.gate import CalibratedGate
from sklearn.metrics import roc_auc_score
torch.set_num_threads(8)
W = os.path.expanduser('~/rawsamble_work/'); D = W + 'gate_loro/'; MB = W + 'melb2/fc50k/stream/'; NP = 2000; QC = 10; SEEDS = (0, 1, 2)
z = np.load(D + 'kit_data.npz', allow_pickle=True); XR, Q, R, I = z['XR'][:, :NP], z['Q'], z['R'], z['I']
e = np.load(D + 'failaug/extra.npz', allow_pickle=True); XE, QE, SE = e['XE'][:, :NP], e['QE'], e['SE']
# ---- melb2: signal prefix + Q label from public calls
qmap = {}
with open(MB + 'first50000_hac.fastq') as f:
    while True:
        h = f.readline()
        if not h: break
        s = f.readline().strip(); f.readline(); ql = f.readline().strip()
        if len(s) == len(ql) and ql:
            a = np.frombuffer(ql.encode(), np.uint8).astype(float) - 33; qmap[h[1:].split()[0]] = -10 * np.log10(np.mean(10 ** (-a / 10)))
XM, QM, IM, NS, RID = [], [], [], [], []; nshort = 0
with pod5.Reader(MB + 'sorted.pod5') as r:
    for k, rec in enumerate(r.reads()):
        x = read_pa(rec)
        if len(x) < NP: nshort += 1; continue
        rid = str(rec.read_id); XM.append(x[:NP].astype(np.float16)); QM.append(qmap.get(rid, np.nan)); IM.append(k); NS.append(len(x)); RID.append(rid)
XM = np.stack(XM); QM = np.array(QM); NS = np.array(NS)
print(f'melb2: {len(QM)} reads with >= 0.4 s of signal ({nshort} shorter, dropped); public-call labels for {int((~np.isnan(QM)).sum())}; low (Q<10) {int((QM < QC).sum())}; no call {int(np.isnan(QM).sum())}', flush=True)
n0 = len(Q); XR = np.concatenate([XR, XE, XM]); Q = np.concatenate([Q, QE, QM])
R = np.concatenate([R, np.array(['RDH275'] * len(QE)), np.array(['MELB2'] * len(QM))]); I = np.concatenate([I, 100000 + np.arange(len(QE)), np.array(IM)])
SRC = np.concatenate([np.array(['base'] * n0), SE, np.array(['melb2'] * len(QM))]); NSA = np.concatenate([np.full(n0 + len(QE), 10 ** 6), NS])
raw = XR.astype(np.float32); med = np.median(raw, 1, keepdims=True); mad = np.median(np.abs(raw - med), 1, keepdims=True) + 1e-3
X = np.clip((raw - med) / (1.4826 * mad), -6, 6).astype(np.float16)
S = np.array([signal_features(r) + [float(np.median(r))] for r in raw], np.float32); S2 = np.zeros_like(S)
for run in np.unique(R):
    m = R == run; ref = np.median(S[m][np.argsort(I[m])[:500]], axis=0); S2[m, :3] = S[m, :3] / (ref[:3] + 1e-9); S2[m, 3] = (S[m, 3] - ref[3]) / 10
S2 = np.hstack([S2, np.log(S[:, :3] + 1e-6)]); S2 = (S2 - S2.mean(0)) / (S2.std(0) + 1e-9)
KIT = {'RDH275': 0, 'MELB2': 0, 'KPC2_FAX76295': 0, 'KPC2_FAX39616': 0, 'KPC2_FAX39617': 0, 'ECOLI_ATCC25922': 0, 'KPC2_FAV69578': 1, 'ZYMO': 2, 'LADDER_Oct': 2}
KS = np.eye(3, dtype=np.float32)[[KIT[r] for r in R]]; SC = np.hstack([S2, KS]); have = ~np.isnan(Q); y = np.where(have, Q < QC, True).astype(np.float32)   # y=1: low; no-call -> 1 only used in the sensitivity eval
class Net(nn.Module):
    def __init__(s, ns):
        super().__init__(); c = lambda i, o, k, st: nn.Sequential(nn.Conv1d(i, o, k, st, k // 2), nn.BatchNorm1d(o), nn.ReLU())
        s.conv = nn.Sequential(c(1, 16, 9, 2), c(16, 32, 9, 4), c(32, 48, 9, 4), c(48, 64, 5, 2), nn.AdaptiveAvgPool1d(1), nn.Flatten())
        s.head = nn.Sequential(nn.Linear(64 + ns, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 1))
    def forward(s, x, sc): return s.head(torch.cat([s.conv(x), sc], 1)).squeeze(1)
def predict(m, idx):
    m.eval(); o = []
    with torch.no_grad():
        for i in range(0, len(idx), 1024): b = idx[i:i+1024]; o.append(torch.sigmoid(m(torch.from_numpy(X[b].astype(np.float32))[:, None], torch.from_numpy(SC[b]))).numpy())
    return np.concatenate(o)
def fit(tri, seed, epochs=6):
    torch.manual_seed(seed); np.random.seed(seed)
    m = Net(SC.shape[1]); pw = min((1 - y[tri].mean()) / y[tri].mean(), 20.0); opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-2); lf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw))
    for ep in range(epochs):
        m.train(); perm = np.random.permutation(tri)
        for i in range(0, len(perm), 256):
            b = perm[i:i+256]; loss = lf(m(torch.from_numpy(X[b].astype(np.float32))[:, None], torch.from_numpy(SC[b])), torch.from_numpy(y[b])); opt.zero_grad(); loss.backward(); opt.step()
    return m
mel = np.where(R == 'MELB2')[0]; te_lab = mel[have[mel]]; te_long = te_lab[NSA[te_lab] >= 5000]
notr = ~np.isin(R, ['LADDER_Oct']); other = notr & (R != 'MELB2'); res = {}
def ev(tag, ptr, tri, pte_all):
    """pte_all: scores for `mel` (same order).  carried thresholds = percentile of TRAIN good-read scores; own-run = percentile of melb2's own good-read scores (ceiling)."""
    sc = dict(zip(mel, pte_all)); out = {}
    for name, idx, lab in (('all>=0.4s', te_lab, y), ('>=1s', te_long, y)):
        p = np.array([sc[i] for i in idx]); yy = lab[idx]; g = p[yy == 0]; l = p[yy == 1]; o = {'n': len(idx), 'low': int(yy.sum()), 'auc': roc_auc_score(yy, p)}
        for pc in (99, 98, 95):
            thr = np.percentile(ptr[y[tri] == 0], pc); o[f'c{pc}'] = (100 * (g <= thr).mean(), 100 * (l > thr).mean(), 100 * (l > np.percentile(g, pc)).mean())
        out[name] = o
    pa = np.array([sc[i] for i in mel]); ya = np.where(have[mel], y[mel], 1.0); out['nocall-as-low'] = {'auc': roc_auc_score(ya, pa), 'n': len(mel), 'low': int(ya.sum())}
    return out
allp = {}
for tag, tri in (('base (other runs, stream reads only)', np.where(other & (SRC == 'base'))[0]), ('aug  (+ extra RDH275 fail/pass reads)', np.where(other)[0])):
    res[tag] = []
    for sd in SEEDS:
        m = fit(tri, sd); ptr = predict(m, tri); pm = predict(m, mel); res[tag].append(ev(tag, ptr, tri, pm)); allp[(tag, sd)] = pm
        r0 = res[tag][-1]['all>=0.4s']; print(f'{tag} seed {sd}: train {len(tri)} | test n {r0["n"]} low {r0["low"]} AUC {r0["auc"]:.3f} | 99%: good kept {r0["c99"][0]:.0f}% low caught {r0["c99"][1]:.0f}% (own-run {r0["c99"][2]:.0f}%) | 98%: {r0["c98"][0]:.0f}% / {r0["c98"][1]:.0f}% (own-run {r0["c98"][2]:.0f}%)', flush=True)
print('\n== summary over seeds (mean +- sd), melb2 held out ==')
for tag, rr in res.items():
    for sub in ('all>=0.4s', '>=1s'):
        a = np.array([r[sub]['auc'] for r in rr]); line = f'{tag:<40} {sub:<10} n {rr[0][sub]["n"]:5d} low {rr[0][sub]["low"]:4d} AUC {a.mean():.3f}+-{a.std():.3f}'
        for pc in (99, 98, 95):
            gk = np.array([r[sub][f'c{pc}'][0] for r in rr]); lc = np.array([r[sub][f'c{pc}'][1] for r in rr]); oc = np.array([r[sub][f'c{pc}'][2] for r in rr])
            line += f' | {pc}%: good kept {gk.mean():.0f}% low caught {lc.mean():.0f}% (own-run {oc.mean():.0f}%)'
        print(line)
    a = np.array([r['nocall-as-low']['auc'] for r in rr]); print(f'{tag:<40} no-call reads counted as low: n {rr[0]["nocall-as-low"]["n"]} low {rr[0]["nocall-as-low"]["low"]} AUC {a.mean():.3f}+-{a.std():.3f}')
# ---- rolling label-free threshold (CalibratedGate) in arrival order, aug seed 0 scores = P(low) -> pass score = 1 - p
print('\n== CalibratedGate on melb2 in arrival order (aug, seed 0; labelled reads only; low = Q<10) ==')
pm = allp[('aug  (+ extra RDH275 fail/pass reads)', 0)]; order = np.argsort(I[mel]); lab_pos = {i: k for k, i in enumerate(mel)}
for keep in (0.99, 0.98):
    for rolling in (False, True):
        cg = CalibratedGate(keep=keep, rolling=rolling); dec = []
        for k in order:
            if not have[mel[k]]: continue
            dec += cg.push(int(mel[k]), 1 - float(pm[k]))
        dec += cg.flush(); d = {r: ds for r, s, ds in dec}; idx = np.array(list(d)); skip = np.array([d[i] == 'skip' for i in idx]); yy = y[idx]
        print(f'keep {keep:.2f} rolling={rolling!s:<5}: good kept {100*(1-skip[yy==0].mean()):.1f}%  low caught {100*skip[yy==1].mean():.1f}%  (n {len(idx)}, low {int(yy.sum())})')
# ---- saved scalar gate (trained on RDH275 pass/fail folders)
try:
    from nirai.gate import load_model, score_pod5
    mdl = load_model(W + 'nirai_models/rdh275_gate_0.4s.joblib'); sc = {r: s for r, s, _ in score_pod5(mdl, [MB + 'sorted.pod5'])}
    ids = np.array(RID); s = np.array([sc.get(r, np.nan) for r in ids]); lab = have[mel]; ok = lab & ~np.isnan(s)
    print(f'\n== saved scalar gate (RDH275 pass/fail folders, 0.4 s) on melb2: AUC {roc_auc_score(y[mel][ok], 1 - s[ok]):.3f} (n {int(ok.sum())}, low {int(y[mel][ok].sum())}) ==')
except Exception as ex:
    print('scalar gate eval failed:', repr(ex))
