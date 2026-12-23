"""Does the CNN gate beat a plain read-length rule on the close-pair mixes? Labels: mean Q < 10 of the public hac calls. Thresholds are picked WITH labels (good reads kept = 98%), so this is a ceiling for each rule.
Scores: gate = nirai 1.0 s CNN P(pass) (needs >= 5000 samples, shorter reads are 'unscored'); length = number of samples of the whole read; combined = logistic regression on gate logit + log length (5-fold CV)."""
import os, sys, glob, pickle, numpy as np, pod5
sys.path.insert(0, os.path.expanduser('~/thusumbu_repo'))
from nirai.gate_cnn import load_cnn_gate
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
R0 = os.path.expanduser('~/rawsamble_work/'); MD = R0 + 'strepmix/'; NP = 5000
POD = {'kleb': (R0 + 'varied/AJ292_KVAR/raw/**/*.pod5', R0 + 'kpc2_pool/pooled.pod5'), 'strep': (R0 + 'varied/MMC234_DYSG/raw/**/*.pod5', R0 + 'rdh275/raw/**/*.pod5'), 'gut': (R0 + 'varied/ECOLI_25922/raw/**/*.pod5', R0 + 'varied/SALM_10708/raw/**/*.pod5')}
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_gate_vs_length_mixes.txt'), 'a')
def P(s): print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
g = load_cnn_gate(os.path.expanduser('~/thusumbu_repo/models/nirai_gate_cnn_1.0s.pt'))
def catch(score_low, low, k=0.98):   # higher score_low = more suspicious; threshold so that k of good reads stay
    good = score_low[~low]; thr = np.quantile(good, k); return 100 * (score_low[low] > thr).mean()
P('\n=== gate vs plain length rule (labels used to pick thresholds; good reads kept = 98%) ===')
for pair, tag in [('kleb', 'kleb_r6'), ('strep', 'r6'), ('kleb', 'kleb_r20'), ('gut', 'gut_r6')]:
    M = pickle.load(open(MD + f'mix_{tag}.pkl', 'rb')); names, org, fq = M['names'], M['org'], M['fq']; ns = {}; win = {}
    for pat, tg in zip(POD[pair], 'DR'):
        sel = {n for n in names if org[n] == tg}
        for f in sorted(glob.glob(pat, recursive=True)):
            with pod5.Reader(f) as rd:
                have = [i for i in map(str, rd.read_ids) if i in sel]
                if not have: continue
                for rec in rd.reads(selection=have):
                    x = rec.signal; i = str(rec.read_id); ns[i] = len(x)
                    if len(x) >= NP: win[i] = (x[:NP].astype(np.float32) * rec.calibration.scale).astype(np.float16)
    nm = [n for n in names if n in ns]; have = [n for n in nm if n in win]
    ref = g.run_reference(np.stack([win[n] for n in have[:500]]).astype(np.float32)); sc = dict(zip(have, g.score(np.stack([win[n] for n in have]).astype(np.float32), ref, 'native')))
    Q = np.array([-10 * np.log10(np.mean(10.0 ** (-(np.frombuffer(fq[n].split('\n')[3].encode(), np.uint8).astype(float) - 33) / 10))) for n in nm]); low = Q < 10
    L = np.array([ns[n] for n in nm], float); isS = np.array([n in sc for n in nm]); gs = np.array([sc.get(n, np.nan) for n in nm]); o = np.array([org[n] for n in nm])
    lg = np.log(np.clip(gs, 1e-6, 1 - 1e-6) / (1 - np.clip(gs, 1e-6, 1 - 1e-6)))
    for lab, m in (('pathogen', o == 'R'), ('abundant', o == 'D')):
        if low[m].sum() < 20: continue
        a_len = roc_auc_score(low[m], -L[m]); ms = m & isS; a_g = roc_auc_score(low[ms], -lg[ms]) if low[ms].sum() > 5 else float('nan')
        X = np.c_[np.where(isS, lg, 0.0), np.log(L), (~isS).astype(float)][m]; pr = cross_val_predict(LogisticRegression(max_iter=500, C=1.0), X, low[m], cv=5, method='decision_function'); a_c = roc_auc_score(low[m], pr)
        P(f'{tag} {lab:<8} n {int(m.sum())}, low {int(low[m].sum())} ({100*low[m].mean():.1f}%), unscored {100*(~isS[m]).mean():.0f}% | AUC: length {a_len:.3f}, gate (scored only) {a_g:.3f}, gate+length {a_c:.3f} | catch of low reads at 98% good kept: length {catch(-L[m], low[m]):.1f}%, gate {catch(np.where(isS, -lg, -1e9)[m], low[m]):.1f}% (unscored never caught), gate+length {catch(pr, low[m]):.1f}%')
P('LENGTHDONE')
