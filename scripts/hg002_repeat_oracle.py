"""Ceiling test for a repeat-aware rule on human chr20 candidate pairs (rows saved by hg002_repeat_check.py with ROWS=file).
ORACLE soft rule: the score threshold depends on the TRUE repeat share of the matched regions from RepeatMasker (a label the real run would not have): T_unique for pairs where neither region is >=50% repeat, T_repeat otherwise
(three-class version: neither / one / both).  Optionally plus a fan-out term a*log2(1+fan_i) (fan_i = number of earlier reads the query has candidate pairs with at S>=0.4, label-free).
Compared with the label-free rules (fixed S; S + a*log2(1+fan_i)) on the same rows.  Output: best 4k+ and 2-4k recall at precision >= 70/80/90 per family, with recall by overlap length 500-1k/1-2k/2-4k/4k+.
usage: ROWS=file TAG=real|sim hg002_repeat_oracle.py -> results/nirai_seeder_hg002_repeat_oracle.txt"""
import os, pickle, itertools, numpy as np
d = pickle.load(open(os.environ['ROWS'], 'rb')); rows, tp, TAG = d['rows'], d['tp'], os.environ.get('TAG', '?'); N = d['n']
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_seeder_hg002_repeat_oracle.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
I = np.array([r[0] for r in rows]); J = np.array([r[1] for r in rows]); S = np.array([r[2] for r in rows]); RI = np.array([r[3] for r in rows]); RJ = np.array([r[4] for r in rows]); ISP = np.array([r[5] for r in rows], bool)
fan = np.bincount(I, minlength=N)[I]; nrep = (RI >= .5).astype(int) + (RJ >= .5).astype(int)   # 0 neither, 1 one, 2 both
bins = [(500, 1000), (1000, 2000), (2000, 4000), (4000, 10 ** 9)]; tpk = list(tp.items()); idx = {(int(i), int(j)): k for k, (i, j) in enumerate(zip(I, J))}
tpb = [[k for k, o in tpk if lo <= o < hi] for lo, hi in bins]; res = []
def ev(fam, name, m):
    if m.sum() < 50: return
    R = set(zip(I[m & ISP].tolist(), J[m & ISP].tolist())); rc = [100 * np.mean([k in R for k in kk]) for kk in tpb]; res.append((fam, name, 100 * ISP[m].mean(), rc, int(m.sum())))
for T in (0.4, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0): ev('S (label-free)', f'S>={T}', S >= T)
for T in (0.4, 0.6, 0.8, 1.0):
    for al in (0.1, 0.2, 0.3, 0.5): ev('S+fan_i (label-free)', f'S>={T}+{al}*log2(1+fan_i)', S >= T + al * np.log2(1 + fan))
TU = (0.4, 0.5, 0.6, 0.8, 1.0); TR = (0.6, 0.8, 1.0, 1.3, 1.6, 2.0, 2.5, 3.0)
for tu, tr in itertools.product(TU, TR):
    if tr >= tu: ev('ORACLE unique/repeat', f'S>={tu} if neither repeat else S>={tr}', np.where(nrep == 0, S >= tu, S >= tr))
T3 = (0.4, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0, 2.5)
for t0, t1, t2 in itertools.product((0.4, 0.5, 0.6), (0.8, 1.0, 1.3, 1.6), (1.0, 1.3, 1.6, 2.0, 2.5, 3.0)):
    if t0 <= t1 <= t2: ev('ORACLE neither/one/both', f'S>={t0}/{t1}/{t2}', np.choose(nrep, [S >= t0, S >= t1, S >= t2]))
for tu, tr, al in itertools.product((0.4, 0.6), (0.8, 1.3, 2.0), (0.1, 0.2, 0.3)): ev('ORACLE + fan_i', f'S>={tu}/{tr} + {al}*log2(1+fan_i)', np.where(nrep == 0, S >= tu, S >= tr) + 0 * S if False else np.where(nrep == 0, S >= tu + al * np.log2(1 + fan), S >= tr + al * np.log2(1 + fan)))
P(f'\n=== repeat oracle [{TAG}]: {len(rows)} candidate pairs S>=0.4, true {int(ISP.sum())} (of {len(tp)} true region pairs) ===')
for X in (70, 80, 90):
    for fam in dict.fromkeys(r[0] for r in res):
        c = [r for r in res if r[0] == fam and r[2] >= X]
        if c: r = max(c, key=lambda r: r[3][3] + r[3][2]); P(f'precision>={X}% {fam:24s}: {r[1]:42s} -> precision {r[2]:.1f}% recall 500-1k/1-2k/2-4k/4k+ ' + '/'.join(f'{x:.0f}' for x in r[3]) + f' (reported {r[4]})')
P('REPEATORACLE_DONE ' + TAG)
