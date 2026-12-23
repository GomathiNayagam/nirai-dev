"""Neighbour-consistency ('triangle') check against repeat-driven false pairs (idea from HARICOT's second overlap classifier), label-free, offline on the saved human votes (chr20, v4, sim >= 0.70, same data as hg002_adaptive.py).
Every candidate pair (i = query, j = earlier read) has a line  x_j = s*x_i + b  from its best slope chain (signal samples).  For a pair (i, j) and every third read k that has candidate pairs with BOTH i and j, compose the lines i->k->j and compare with the
direct line i->j at the two ends of the pair's chain span: consistent if both ends agree within 600 + 0.1*span samples.  A true overlap gets partners that agree; a pair of repeat copies gets partners that split (inconsistent or none).
Features: Tc = consistent third reads, Ti = inconsistent third reads.  Edge set for third reads: chain score S >= E (E = 0.2 and 0.4).  Evaluated on pairs with S >= 0.4, same truth/bins as the other human tests.
usage: hg002_triangle.py -> results/nirai_seeder_hg002_triangle.txt"""
import os, pickle, collections, numpy as np
d = pickle.load(open('/data/nirai/hg002_time/zs_votes_v4_sim70.pkl', 'rb')); votes, ext, inreg = d['votes'], d['ext'], np.array(d['inreg'])
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_seeder_hg002_triangle.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
ch = np.array([e[0] for e in ext]); sd = np.array([e[1] for e in ext]); a_ = np.array([e[2] for e in ext]); b_ = np.array([e[3] for e in ext]); reg = np.flatnonzero(inreg); tp = {}
for k, i in enumerate(reg):
    js = reg[:k]; ok = (sd[js] == sd[i]) & (np.minimum(b_[js], b_[i]) - np.maximum(a_[js], a_[i]) > 0)
    for j in js[ok]: tp[(int(i), int(j))] = int(min(b_[i], b_[j]) - max(a_[i], a_[j]))
def chain(pts, tol=0.1, slack=600, smin=0.55, smax=1.8):
    n = len(pts); P_, Q_ = pts[:, 0], pts[:, 1]; best = (1, None)
    for x in range(n):
        di, dj = P_ - P_[x], Q_ - Q_[x]; ys = np.flatnonzero((di > 0) & (dj > 0) & (dj >= smin * di) & (dj <= smax * di))
        if len(ys) == 0: continue
        s = dj[ys] / di[ys]; M = (di[None, :] > 0) & (dj[None, :] > 0) & (np.abs(dj[None, :] - s[:, None] * di[None, :]) <= tol * di[None, :] + slack)
        cnt = M.sum(1) + 1
        if cnt.max() > best[0]: m = M[cnt.argmax()].copy(); m[x] = True; best = (int(cnt.max()), m)
    return best[1] if best[1] is not None else np.zeros(n, bool)
E_ = {}   # (i, j) -> dict(S, s, b, lo, hi)
for i, tg in votes.items():
    for j, vv in tg.items():
        u = {}
        for r in vv:
            if r[2] < 3 and r[4] > 0.08:
                k = (int(r[0]), int(r[1])); u[k] = max(u.get(k, 0), float(r[3]))
        if len(u) < 3: continue
        pts = np.array(sorted((x, y, s) for (x, y), s in u.items()))[:40]; m = chain(pts)
        if m.sum() < 3: continue
        c = pts[m]; S = float((c[:, 2] - 0.70).clip(0).sum())
        if S < 0.2: continue
        s_, b0 = np.polyfit(c[:, 0], c[:, 1], 1); E_[(int(i), int(j))] = dict(S=S, s=float(s_), b=float(b0), lo=float(c[:, 0].min()), hi=float(c[:, 0].max()), n=int(m.sum()))
P(f'\n=== triangle check, human chr20 v4: edges with S >= 0.2: {len(E_)}; true region pairs {len(tp)} ===')
def build(thr):
    nb = collections.defaultdict(dict)
    for (i, j), e in E_.items():
        if e['S'] >= thr:
            nb[i][j] = (e['s'], e['b']); nb[j][i] = (1 / e['s'], -e['b'] / e['s'])   # x_j = s x_i + b  and the inverse
    return nb
cand = [(k, e) for k, e in E_.items() if e['S'] >= 0.4]; fi = np.array([k[0] for k, _ in cand]); fj = np.array([k[1] for k, _ in cand]); S = np.array([e['S'] for _, e in cand]); NN = np.array([e['n'] for _, e in cand])
isp = np.array([(ch[i] == ch[j]) and (sd[i] == sd[j]) and min(b_[i], b_[j]) - max(a_[i], a_[j]) >= 100 for i, j in zip(fi, fj)])
bins = [(500, 1000), (1000, 2000), (2000, 4000), (4000, 10 ** 9)]; tpk = list(tp.items()); res = []
def ev(fam, name, m):
    if m.sum() < 30: return
    R = set(zip(fi[m].tolist(), fj[m].tolist())); pr = 100 * isp[m].mean(); rc = [100 * np.mean([k in R for k, o in tpk if lo <= o < hi]) for lo, hi in bins]; res.append((fam, name, pr, rc, int(m.sum())))
fan_i = np.bincount(fi, minlength=len(ext))[fi]
for ethr in (0.2, 0.4):
    nb = build(ethr); Tc = np.zeros(len(cand), int); Ti = np.zeros(len(cand), int)
    for q, ((i, j), e) in enumerate(cand):
        com = set(nb[i]) & set(nb[j]); com.discard(i); com.discard(j); span = e['hi'] - e['lo']; tol = 600 + 0.1 * span
        for k in com:
            s1, b1 = nb[i][k]; s2, b2 = nb[k][j]
            ok = all(abs(s2 * (s1 * x + b1) + b2 - (e['s'] * x + e['b'])) <= tol for x in (e['lo'], e['hi']))
            if ok: Tc[q] += 1
            else: Ti[q] += 1
    P(f'-- edge threshold S>={ethr}: candidate pairs {len(cand)}; share with >=1 common partner: true {100*np.mean((Tc+Ti>0)[isp]):.0f}% false {100*np.mean((Tc+Ti>0)[~isp]):.0f}%; with >=1 consistent: true {100*np.mean((Tc>0)[isp]):.0f}% false {100*np.mean((Tc>0)[~isp]):.0f}%')
    for t in (0, 1, 2, 3): P(f'   Tc={t}{"+" if t==3 else ""}: pairs {int(((Tc==t) if t<3 else (Tc>=3)).sum())}, precision {100*isp[(Tc==t) if t<3 else (Tc>=3)].mean():.1f}%')
    P(f'   Ti>=1 and Tc=0: pairs {int(((Ti>=1)&(Tc==0)).sum())}, precision {100*isp[(Ti>=1)&(Tc==0)].mean():.1f}%')
    for T0 in (0.4, 0.6, 0.8, 1.0, 1.3):
        for n in (1, 2): ev(f'E{ethr}', f'S>={T0} & Tc>={n}', (S >= T0) & (Tc >= n))
        ev(f'E{ethr}', f'S>={T0} & Tc>=1 & Ti<=Tc', (S >= T0) & (Tc >= 1) & (Ti <= Tc))
        for w in (0.3, 0.6, 1.0): ev(f'E{ethr}', f'S+{w}*log2(1+Tc)-{w}*log2(1+Ti)>={T0}', S + w * np.log2(1 + Tc) - w * np.log2(1 + Ti) >= T0 + 0.0)
        ev(f'E{ethr}', f'S>={T0} (no triangle)', S >= T0)
    for T0 in (0.4, 0.5, 0.6, 0.8, 1.0):
        for c in (0, 1, 2, 3, 5): ev(f'E{ethr}', f'REVERSE S>={T0} & Tc<={c}', (S >= T0) & (Tc <= c))
        for c in (2, 3, 5): ev(f'E{ethr}', f'REVERSE S>={T0} & Tc+Ti<={c}', (S >= T0) & (Tc + Ti <= c))
    for T0 in (0.4, 0.6, 0.8, 1.0): ev(f'E{ethr}+fan', f'S>={T0}+0.2*log2(1+fan_i) & Tc>=1', (S >= T0 + 0.2 * np.log2(1 + fan_i)) & (Tc >= 1))
for X in (70, 80, 90):
    for fam in ('E0.2', 'E0.4'):
        c = [r for r in res if r[0] == fam and r[2] >= X and 'REVERSE' in r[1]]
        if c: r = max(c, key=lambda r: r[3][3] + r[3][2]); P(f'REVERSE precision>={X}% {fam:5s}: {r[1]} -> precision {r[2]:.1f}% recall ' + '/'.join(f'{x:.0f}' for x in r[3]) + f' (reported {r[4]})')
    pass
for X in (70, 80, 90):
    for fam in ('E0.2', 'E0.4', 'E0.2+fan', 'E0.4+fan'):
        c = [r for r in res if r[0] == fam and r[2] >= X]
        if c: r = max(c, key=lambda r: r[3][3] + r[3][2]); P(f'precision>={X}% {fam:9s}: {r[1]} -> precision {r[2]:.1f}% recall 500-1k/1-2k/2-4k/4k+ ' + '/'.join(f'{x:.0f}' for x in r[3]) + f' (reported {r[4]})')
P('TRIANGLE_DONE')
