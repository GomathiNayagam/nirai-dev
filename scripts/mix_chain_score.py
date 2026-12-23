"""One FIXED similarity-weighted chain score on every organism of the mix test (label-free rule, same number everywhere).
score = sum over the best slope chain (crowd ON, ranks<3, first 40 matches) of clip(sim - 0.70, 0); a pair is reported if chain >= 3 and score >= T.  Baseline: cutoff 0.85 + V=3 (the old rule).
Per organism group (window of the query read): precision (reported pair is a true overlap >= 100 bases, same chromosome+strand) and recall by overlap length.
usage: VOTES=/data/nirai/mix/votes_sim70.pkl TAG=v4 mix_chain_score.py -> results/nirai_seeder_mix_chain_score.txt"""
import os, pickle, numpy as np
D = pickle.load(open(os.environ['VOTES'], 'rb')); votes, order, wid = D['votes'], D['order'], D['wid']; N = len(order); TAG = os.environ.get('TAG', 'x')
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_seeder_mix_chain_score.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
def chain(pts, tol=0.1, slack=600, smin=0.55, smax=1.8):
    n = len(pts); P_, Q_ = pts[:, 0], pts[:, 1]; best = (1, None)
    for x in range(n):
        di, dj = P_ - P_[x], Q_ - Q_[x]; ys = np.flatnonzero((di > 0) & (dj > 0) & (dj >= smin * di) & (dj <= smax * di))
        if len(ys) == 0: continue
        s = dj[ys] / di[ys]; M = (di[None, :] > 0) & (dj[None, :] > 0) & (np.abs(dj[None, :] - s[:, None] * di[None, :]) <= tol * di[None, :] + slack)
        cnt = M.sum(1) + 1
        if cnt.max() > best[0]: m = M[cnt.argmax()].copy(); m[x] = True; best = (int(cnt.max()), m)
    return best[1] if best[1] is not None else np.zeros(n, bool)
chs = np.array([x[1] for x in order]); sts = np.array([x[2] for x in order]); st_ = np.array([x[3] for x in order]); en_ = np.array([x[4] for x in order]); wi = np.array(wid)
grp = np.array([f'{c}|{s}' for c, s in zip(chs, sts)]); TI, TJ, TO = [], [], []
for g in np.unique(grp):
    ix = np.flatnonzero(grp == g)
    for p in range(1, len(ix)):
        e = ix[:p]; ov = np.minimum(en_[e], en_[ix[p]]) - np.maximum(st_[e], st_[ix[p]]); m = ov >= 100
        if m.any(): TI.append(np.full(int(m.sum()), ix[p])); TJ.append(e[m]); TO.append(ov[m])
TI, TJ, TO = np.concatenate(TI), np.concatenate(TJ), np.concatenate(TO); code = lambda a, b: a.astype(np.int64) * N + b; tcode = code(TI, TJ)
G = {'bacteria(M1)': ['M1'], 'KPC2(K2,K3)': ['K2', 'K3'], 'human(H4,H5)': ['H4', 'H5'], 'yeast(Y6)': ['Y6']}
F = []   # i, j, n, score, maxsim-count>=0.85 (for baseline)
for i, tg in votes.items():
    for j, vv in tg.items():
        u = {}
        for r in vv:
            if r[2] < 3 and r[4] > 0.08: u[(int(r[0]), int(r[1]))] = max(u.get((int(r[0]), int(r[1])), 0), float(r[3]))
        if len(u) < 3: continue
        pts = np.array(sorted((x, y, s) for (x, y), s in u.items()))[:40]; m = chain(pts)
        if m.sum() < 3: continue
        c = pts[m]; hi = pts[pts[:, 2] >= 0.85]; nh = int(chain(hi).sum()) if len(hi) >= 3 else 0
        F.append((i, j, int(m.sum()), float((c[:, 2] - 0.70).clip(0).sum()), nh))
F = np.array(F); fi, fj = F[:, 0].astype(int), F[:, 1].astype(int); ok = np.isin(code(fi, fj), tcode); fw = wi[fi]
P(f'\n=== fixed score threshold ({TAG}); candidate pairs {len(F)}; votes {os.environ["VOTES"]} ===')
def ev(name, mask):
    out = []
    for gname, ws in G.items():
        gm = np.isin(fw, ws)
        if not gm.any() and not np.isin(wi[TI], ws).any(): continue
        sel = mask & gm; rep = set(code(fi[sel], fj[sel]).tolist()); tm = np.isin(wi[TI], ws); tc = tcode[tm]; to = TO[tm]; f = np.isin(tc, np.array(sorted(rep), dtype=np.int64))
        pr = 100 * ok[sel].mean() if sel.any() else float('nan'); rc = [100 * f[(to >= a) & (to < b)].mean() for a, b in ((500, 1000), (1000, 2000), (2000, 4000), (4000, 10**9))]
        out.append(f'{gname}: P {pr:4.1f} R {rc[0]:.0f}/{rc[1]:.0f}/{rc[2]:.0f}/{rc[3]:.0f}')
    P(f'{name:18s} ' + ' | '.join(out))
P('(P = precision %, R = recall % at overlap 500-1k / 1-2k / 2-4k / 4k+)')
ev('cutoff0.85 V=3', F[:, 4] >= 3)
for T in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0): ev(f'score>={T}', F[:, 3] >= T)
P('MIXCHAIN_DONE')
