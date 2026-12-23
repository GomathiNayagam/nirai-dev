"""Adaptive (label-free) rules against repeats on full-scale human (chr20, 25k reads, stride 500, v4 votes at sim >= 0.70).
Per candidate pair: chain score S = sum(sim-0.70) over best slope chain; extra label-free context features:
  fan_i = number of earlier reads the query read i has candidate pairs with (S >= 0.4); fan_j = number of later queries that list target j; gap = mean crowd gap over the chain.
Rules: S >= T + a*log2(1+fan_i) (+ b*log2(1+fan_j)); gap >= g.  Output: best 4k+ / 2-4k recall at precision >= 70/80/90 for each family; Rawsamble numbers for comparison are in nirai_rawsamble_hg002.txt (same truth).
usage: VOTES=file hg002_adaptive.py -> results/nirai_seeder_hg002_adaptive.txt (features cached to FEAT)"""
import os, pickle, numpy as np
d = pickle.load(open(os.environ['VOTES'], 'rb')); votes, ext, inreg = d['votes'], d['ext'], np.array(d['inreg']); STEP = 500
OUT = open(os.path.expanduser(os.environ.get('OUTF', '~/thusumbu_repo/results/nirai_seeder_hg002_adaptive.txt')), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
ch = np.array([e[0] for e in ext]); sd = np.array([e[1] for e in ext]); a = np.array([e[2] for e in ext]); b = np.array([e[3] for e in ext]); reg = np.flatnonzero(inreg); tp = {}
for k, i in enumerate(reg):
    js = reg[:k]; ok = (sd[js] == sd[i]) & (np.minimum(b[js], b[i]) - np.maximum(a[js], a[i]) > 0)
    for j in js[ok]: tp[(int(i), int(j))] = int(min(b[i], b[j]) - max(a[i], a[j]))
def chain(pts, tol=0.1, slack=600, smin=0.55, smax=1.8):
    n = len(pts); P_, Q_ = pts[:, 0], pts[:, 1]; best = (1, None)
    for x in range(n):
        di, dj = P_ - P_[x], Q_ - Q_[x]; ys = np.flatnonzero((di > 0) & (dj > 0) & (dj >= smin * di) & (dj <= smax * di))
        if len(ys) == 0: continue
        s = dj[ys] / di[ys]; M = (di[None, :] > 0) & (dj[None, :] > 0) & (np.abs(dj[None, :] - s[:, None] * di[None, :]) <= tol * di[None, :] + slack)
        cnt = M.sum(1) + 1
        if cnt.max() > best[0]: m = M[cnt.argmax()].copy(); m[x] = True; best = (int(cnt.max()), m)
    return best[1] if best[1] is not None else np.zeros(n, bool)
F = []
for i, tg in votes.items():
    for j, vv in tg.items():
        u = {}
        for r in vv:
            if r[2] < 3 and r[4] > 0.08:
                k = (int(r[0]), int(r[1]))
                if k not in u or r[3] > u[k][0]: u[k] = (float(r[3]), float(r[4]))
        if len(u) < 3: continue
        pts = np.array(sorted((x, y, s, g) for (x, y), (s, g) in u.items()))[:int(os.environ.get('MAXM', 40))]; m = chain(pts)
        if m.sum() < 3: continue
        c = pts[m]; F.append((i, j, int(m.sum()), float((c[:, 2] - 0.70).clip(0).sum()), float(c[:, 3].mean())))
F = np.array(F); fi, fj = F[:, 0].astype(int), F[:, 1].astype(int); S = F[:, 3]; gp = F[:, 4]
base = S >= 0.4; fan_i = np.bincount(fi[base], minlength=len(ext))[fi]; fan_j = np.bincount(fj[base], minlength=len(ext))[fj]
isp = np.array([(ch[i] == ch[j]) and (sd[i] == sd[j]) and min(b[i], b[j]) - max(a[i], a[j]) >= 100 for i, j in zip(fi, fj)])
bins = [(500, 1000), (1000, 2000), (2000, 4000), (4000, 10 ** 9)]; tpk = list(tp.items())
P(f'\n=== adaptive rules, human chr20 v4 sim>=0.70: candidate pairs {len(F)}, true region pairs {len(tp)}; fan_i quantiles (true / false pairs): ' + ' '.join(f'{np.percentile(fan_i[isp], q):.0f}/{np.percentile(fan_i[~isp], q):.0f}' for q in (25, 50, 75, 90)) + ' ===')
res = []
def ev(fam, name, m):
    if m.sum() < 50: return
    R = set(zip(fi[m].tolist(), fj[m].tolist())); pr = 100 * isp[m].mean(); rc = [100 * np.mean([k in R for k, o in tpk if lo <= o < hi]) for lo, hi in bins]
    res.append((fam, name, pr, rc, int(m.sum())))
for T in [float(x) for x in os.environ.get('TS', '0.4,0.6,0.8,1.0,1.3,1.6,2.0').split(',')]: ev('S', f'S>={T}', S >= T)
for T in (0.2, 0.4, 0.6, 0.8, 1.0):
    for al in (0.1, 0.2, 0.3, 0.5):
        ev('S+fan_i', f'S>={T}+{al}*log2(1+fan_i)', S >= T + al * np.log2(1 + fan_i)); ev('S+fan_i+fan_j', f'S>={T}+{al}*log2(1+fan_i)+{al}*log2(1+fan_j)', S >= T + al * np.log2(1 + fan_i) + al * np.log2(1 + fan_j))
for T in (0.4, 0.6, 0.8):
    for g in (0.10, 0.12, 0.15, 0.2): ev('S+gap', f'S>={T} & meangap>={g}', (S >= T) & (gp >= g))
for r in res:
    if r[0] == 'S': P(f'fixed {r[1]:8s}: precision {r[2]:.1f}% recall 500-1k/1-2k/2-4k/4k+ ' + '/'.join(f'{x:.0f}' for x in r[3]) + f' (reported {r[4]})')
for X in (70, 80, 90):
    for fam in ('S', 'S+fan_i', 'S+fan_i+fan_j', 'S+gap'):
        c = [r for r in res if r[0] == fam and r[2] >= X]
        if c: r = max(c, key=lambda r: r[3][3] + r[3][2]); P(f'precision>={X}% {fam:14s}: {r[1]} -> precision {r[2]:.1f}% recall 500-1k/1-2k/2-4k/4k+ ' + '/'.join(f'{x:.0f}' for x in r[3]) + f' (reported {r[4]})')
pickle.dump({'F': F, 'fan_i': fan_i, 'fan_j': fan_j, 'isp': isp}, open(os.environ.get('FEAT', '/data/nirai/hg002_time/adaptive_feat.pkl'), 'wb'))
P('ADAPTIVE_DONE')
