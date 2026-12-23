"""Threshold rules compared on saved gate scores (labels used only to score).  keep = 0.98.  Score = P(pass) = 1 - P(low) from the leave-one-run-out CNN (aug) models.
 fixed       : cutoff = (1-keep) quantile of the first K=300 scores, never updated
 roll-quant  : CalibratedGate (window W, update 100) = (1-keep) quantile of the last W scores   [current default, W=1000]
 med-offset  : cutoff = rolling MEDIAN of the last W scores (logit scale) minus a fixed offset d0 = median0 - quantile0 learned from the first K reads
 med-mad     : same but the offset is c0 x rolling MAD (c0 = d0 / MAD of the first K reads), so it also follows a change in spread
Runs: melb2 whole run (568k reads, 509k labelled) and the four held-out streams in gate_loro/failaug/scores_*.npz (7k to 25k reads).
Reports good-read retention, low-read catch, and how the per-block skip rate behaves (block = 2000 reads, 20000 for melb2); worst block = lowest good-kept over blocks."""
import os, sys, glob, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)).rsplit('/scripts', 1)[0])
from nirai.gate import CalibratedGate
KEEP, K, UPD = float(os.environ.get("KEEP", 0.98)), 300, 100
lg = lambda x: np.log(np.clip(x, 1e-5, 1 - 1e-5) / (1 - np.clip(x, 1e-5, 1 - 1e-5)))
def r_fixed(ps): return ps < np.nanquantile(ps[:K], 1 - KEEP)
def r_roll(ps, W):
    cg = CalibratedGate(keep=KEEP, warmup=K, window=W, update=UPD); skip = np.zeros(len(ps), bool)
    for k in range(len(ps)):
        for rid, s, d in cg.push(k, float(ps[k])): skip[rid] = d == 'skip'
    for rid, s, d in cg.flush(): skip[rid] = d == 'skip'
    return skip
def r_med(ps, W, mad=False, K0=None, cap=None):
    """K0: the offset (median - (1-keep) quantile) is re-learned from the first min(t, K0) reads until K0 reads are in (default K0 = K = 300, i.e. frozen after 300).
    cap: never let the cutoff skip more than `cap` of the last-W scores (cutoff = min(median rule, cap-quantile of the window))."""
    u = lg(ps); N = len(u); K0 = K0 or K; u0 = u[:K]; med0 = np.nanmedian(u0); d0 = med0 - np.nanquantile(u0, 1 - KEEP); mad0 = np.nanmedian(np.abs(u0 - med0)) + 1e-6; c0 = d0 / mad0
    thr = np.empty(N); thr[:K] = med0 - d0
    for t in range(K, N, UPD):
        if t <= K0: uu = u[:t][~np.isnan(u[:t])]; d0 = np.median(uu) - np.quantile(uu, 1 - KEEP)    # offset keeps being refined until K0 reads are seen, then frozen
        w = u[max(0, t - W):t]; w = w[~np.isnan(w)]; m = np.median(w); c = m - (c0 * (np.median(np.abs(w - m)) + 1e-6) if mad else d0)
        if cap: c = min(c, np.quantile(w, cap))
        thr[t:t + UPD] = c
    return u < thr
def score(skip, low, have, blk):
    g = have & ~low; l = have & low; N = len(skip); gk = []; sr = []
    for a in range(0, N, blk):
        b = min(N, a + blk); sr.append(100 * skip[a:b].mean()); gb = g[a:b]
        if gb.sum() >= 50: gk.append(100 * (1 - skip[a:b][gb].mean()))
    return 100 * (1 - skip[g].mean()), 100 * skip[l].mean() if l.any() else np.nan, np.mean(sr), np.std(sr), np.max(sr), min(gk) if gk else np.nan
runs = []
W0 = os.path.expanduser('~/rawsamble_work/melb2/'); z = np.load(W0 + 'gate_eval/dryrun_features.npz', allow_pickle=True); ids, ps = z['ids'], z['ps']
q = pd.read_csv(W0 + 'drift/q_all.tsv', sep='\t').drop_duplicates('read_id').set_index('read_id').meanQ; Q = pd.Series(ids).map(q).values; have = ~np.isnan(Q)
runs.append(('melb2 (whole run)', ps, (Q < 10) & have, have, 20000))
for f in sorted(glob.glob(os.path.expanduser('~/rawsamble_work/gate_loro/failaug/scores_*.npz'))):
    d = np.load(f); runs.append((os.path.basename(f)[7:-4], 1 - d['p'], d['y'] > 0.5, np.ones(len(d['y']), bool), 2000))
print(f'keep={KEEP}, K={K}, update every {UPD} reads.   good kept / low caught in %; skip%: mean, sd, max over blocks; worst-block good kept')
print(f'{"run":<20}{"n":>8}{"low %":>7} | {"rule":<22}{"good kept":>10}{"low caught":>11} | {"skip mean":>9}{"sd":>6}{"max":>6} | {"worst blk good kept":>19}')
SUMM = {}
for name, ps_, low, have_, blk in runs:
    rules = [('fixed (first 300)', r_fixed(ps_)), ('roll-quant W=1000', r_roll(ps_, 1000)), ('roll-quant W=5000', r_roll(ps_, 5000)), ('med-offset K0=300', r_med(ps_, 1000)),
             ('med K0=1000', r_med(ps_, 1000, K0=1000)), ('med K0=3000', r_med(ps_, 1000, K0=3000)), ('med K0=1000 cap3.5%', r_med(ps_, 1000, K0=1000, cap=0.035)),
             ('med K0=3000 cap3.5%', r_med(ps_, 1000, K0=3000, cap=0.035)), ('med K0=1000 cap3.0%', r_med(ps_, 1000, K0=1000, cap=0.03)), ('med K0=3000 cap3.0%', r_med(ps_, 1000, K0=3000, cap=0.03))]
    for j, (rn, sk) in enumerate(rules):
        a = score(sk, low, have_, blk); n_s = str(len(ps_)) if j == 0 else ''; l_s = f'{100 * (low & have_).sum() / have_.sum():.1f}' if j == 0 else ''; SUMM.setdefault(rn, []).append(a)
        print(f'{name if j == 0 else "":<20}{n_s:>8}{l_s:>7} | {rn:<22}{a[0]:>10.2f}{a[1]:>11.1f} | {a[2]:>9.2f}{a[3]:>6.2f}{a[4]:>6.1f} | {a[5]:>19.2f}')
    print()
print('SUMMARY over the 5 runs (each run weighted equally): mean good kept, WORST run good kept, mean low caught, worst-block good kept (lowest over runs), mean skip-rate sd')
for rn, L in SUMM.items(): A = np.array(L, float); print(f'  {rn:<22} good kept mean {A[:,0].mean():.2f} min {A[:,0].min():.2f} | low caught mean {np.nanmean(A[:,1]):.1f} | worst block {A[:,5].min():.2f} | skip sd mean {A[:,3].mean():.2f}')
