"""Why does the gate's P(pass) drift down over the melb2 run?  And does a longer rolling window help?
Inputs (from gate_dryrun_fullrun.py + the public-call Q table): per-read scores (full model, CNN-only = scalars zeroed, scalars-only = waveform zeroed), raw scalar features,
length, channel, and mean Q from the PUBLIC hac calls for every read that has one (Q labels are used for the ANALYSIS only, never by the gate).
Part 1: per-block table + Spearman correlation of block-median score with real quality, features, length, channel mix.
Part 2: longer rolling windows / warm-up / update strides on the SAME scores, scored against labels over the whole run and per segment.
usage: gate_drift_analysis.py [block=20000]"""
import os, sys, numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)).rsplit('/scripts', 1)[0])
from nirai.gate import CalibratedGate
from nirai.features import FEATURES
BLOCK = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
W = os.path.expanduser('~/rawsamble_work/melb2/'); z = np.load(W + 'gate_eval/dryrun_features.npz', allow_pickle=True)
ids, st, ns, ch, SM, ps, pc, pf = (z[k] for k in ('ids', 'st', 'ns', 'ch', 'SM', 'ps', 'ps_cnn', 'ps_scal')); N = len(ids); hrs = (st - st[0]) / 5000 / 3600
q = pd.read_csv(W + 'drift/q_all.tsv', sep='\t').drop_duplicates('read_id').set_index('read_id').meanQ; Q = pd.Series(ids).map(q).values; have = ~np.isnan(Q); low = have & (Q < 10)
print(f'{N} reads; {int(have.sum())} with a public call ({100*have.mean():.1f}%), {int(low.sum())} low (Q<10) = {100*low.sum()/have.sum():.2f}% of called reads; features = {list(FEATURES)} + median pA')
print('\n== PART 1: block table (block = %d reads) ==' % BLOCK)
hdr = f'{"reads":>13} {"hours":>10} | {"med P(pass)":>11} {"CNN-only":>8} {"scal-only":>9} {"|good-read med":>14} | {"med Q":>6} {"low %":>6} {"nocall %":>8} | {"f1 sd":>6} {"f2":>6} {"f3":>6} {"pA":>6} | {"len s":>5} {"<3s %":>6} {"chan":>5} | {"AUC full":>8} {"CNN":>6} {"scal":>6}'
print(hdr); rows = []
for a in range(0, N, BLOCK):
    b = min(N, a + BLOCK); s = slice(a, b); h = have[s]; g = h & ~low[s]
    auc = lambda sc: roc_auc_score(low[s][h], 1 - sc[s][h]) if low[s][h].any() and (~low[s][h]).any() else np.nan
    r = dict(a=a, b=b, h0=hrs[a], h1=hrs[b - 1], ps=np.nanmedian(ps[s]), pc=np.nanmedian(pc[s]), pf=np.nanmedian(pf[s]), psg=np.nanmedian(ps[s][g]), q=np.nanmedian(Q[s][h]) if h.any() else np.nan,
             low=100 * low[s][h].mean() if h.any() else np.nan, nc=100 * (~h).mean(), f=[np.nanmedian(SM[s][:, j]) for j in range(4)], ln=np.median(ns[s]) / 5000, sh=100 * (ns[s] < 15000).mean(),
             chn=len(np.unique(ch[s])), auc=auc(ps), aucc=auc(pc), aucf=auc(pf)); rows.append(r)
    print(f'{a:>7}-{b:<5} {r["h0"]:>4.1f}-{r["h1"]:<5.1f} | {r["ps"]:>11.3f} {r["pc"]:>8.3f} {r["pf"]:>9.3f} {r["psg"]:>14.3f} | {r["q"]:>6.2f} {r["low"]:>6.2f} {r["nc"]:>8.1f} | {r["f"][0]:>6.2f} {r["f"][1]:>6.2f} {r["f"][2]:>6.3f} {r["f"][3]:>6.1f} | {r["ln"]:>5.2f} {r["sh"]:>6.1f} {r["chn"]:>5} | {r["auc"]:>8.3f} {r["aucc"]:>6.3f} {r["aucf"]:>6.3f}')
R = pd.DataFrame(rows); print('\nSpearman correlation across blocks (n=%d) of the block-median P(pass) with:' % len(R))
for name, col in (('real median Q', R.q), ('real low-Q share', R.low), ('no-call share', R.nc), (f'feature 1 ({FEATURES[0]})', R.f.str[0]), (f'feature 2 ({FEATURES[1]})', R.f.str[1]), (f'feature 3 ({FEATURES[2]})', R.f.str[2]), ('median pA', R.f.str[3]), ('median length', R.ln), ('share <3 s', R.sh), ('active channels', R.chn), ('hours', R.h0)):
    for sc_name, sc in (('full', R.ps), ('CNN-only', R.pc), ('scalars-only', R.pf)):
        pass
    r1 = spearmanr(R.ps, col, nan_policy='omit'); r2 = spearmanr(R.pc, col, nan_policy='omit'); r3 = spearmanr(R.pf, col, nan_policy='omit'); print(f'  {name:<40} full {r1[0]:+.2f}   CNN-only {r2[0]:+.2f}   scalars-only {r3[0]:+.2f}')
print(f'\nreal quality over the run: median Q first block {R.q.iloc[0]:.2f} -> last {R.q.iloc[-1]:.2f}; low share {R.low.iloc[0]:.2f}% -> {R.low.iloc[-1]:.2f}%;  P(pass) of GOOD reads (Q>=10) {R.psg.iloc[0]:.3f} -> {R.psg.iloc[-1]:.3f}')
# channel stability: do the channels the gate skips early keep being skipped later (pore-specific) and do they really have low Q?
half = N // 2; thr = np.nanquantile(ps, 0.02); sk = ps < thr; c1 = pd.Series(sk[:half]).groupby(ch[:half]).mean(); c2 = pd.Series(sk[half:]).groupby(ch[half:]).mean(); cm = pd.concat([c1, c2], axis=1, keys=['a', 'b']).dropna()
cq = pd.Series(Q).groupby(ch).median(); cl = pd.Series(low[have]).groupby(ch[have]).mean()
print(f'\nchannel effect: per-channel skip rate (2% of reads with lowest P(pass)) first half vs second half: Spearman {spearmanr(cm.a, cm.b)[0]:+.2f} over {len(cm)} channels;'
      f' per-channel skip rate vs per-channel real low-Q share: {spearmanr(pd.Series(sk).groupby(ch).mean().reindex(cl.index), cl)[0]:+.2f}')
print('\n== PART 2: rolling-window variants on the same scores (labels used only to score, whole run; per-segment worst case = worst of %d-read blocks) ==' % BLOCK)
print(f'{"keep":>5} {"warmup":>7} {"window":>7} {"update":>7} {"rolling":>8} | {"good kept %":>11} {"low caught %":>12} | {"skip % mean":>11} {"sd":>5} {"max":>5} | {"worst-block good kept %":>23} | {"thr sd (log10)":>14}')
cfgs = [(0.98, 300, 1000, 100, False)] + [(0.98, w0, w, u, True) for w0, w, u in ((300, 1000, 100), (300, 2000, 100), (300, 5000, 100), (1000, 5000, 100), (1000, 10000, 100), (1000, 20000, 500), (3000, 50000, 500))]
for keep, w0, w, u, roll in cfgs:
    cg = CalibratedGate(keep=keep, warmup=w0, window=w, update=u, rolling=roll); skip = np.zeros(N, bool); thr = np.full(N, np.nan)
    for k in range(N):
        for rid, s_, d in cg.push(k, float(ps[k])): skip[rid] = d == 'skip'; thr[rid] = cg.thr
    for rid, s_, d in cg.flush(): skip[rid] = d == 'skip'
    sb = [100 * skip[a:min(N, a + BLOCK)].mean() for a in range(0, N, BLOCK)]
    gk = [100 * (1 - skip[a:min(N, a + BLOCK)][have[a:min(N, a + BLOCK)] & ~low[a:min(N, a + BLOCK)]].mean()) for a in range(0, N, BLOCK)]
    print(f'{keep:>5.2f} {w0:>7} {w:>7} {u:>7} {str(roll):>8} | {100 * (1 - skip[have & ~low].mean()):>11.2f} {100 * skip[low].mean():>12.1f} | {np.mean(sb):>11.2f} {np.std(sb):>5.2f} {np.max(sb):>5.2f} | {min(gk):>23.2f} | {np.nanstd(np.log10(np.clip(thr, 1e-4, None))):>14.2f}')
