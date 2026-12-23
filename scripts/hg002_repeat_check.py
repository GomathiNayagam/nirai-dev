"""Repeat check on human chr20 candidate pairs: how much do FALSE pairs depend on repeat content, and what would a perfect repeat mask fix?  Runs on any votes file (real or simulated reads; same layout).
For each candidate pair (best slope chain, score S, crowd ON) the matched region of each read is placed on GRCh38 (linear map from chunk positions to the read's aligned extent) and annotated with RepeatMasker (rmsk, any class): rep_i, rep_j = repeat share of the matched region.
Reports at fixed S thresholds: precision by repeat share (both regions repeat / one / none), the repeat class mix of false pairs, and an ORACLE repeat mask (drop pairs whose matched region is >=50% repeat in either read): precision and recall by overlap length after masking.
usage: VOTES=votes.pkl TAG=sim|real hg002_repeat_check.py -> results/nirai_seeder_hg002_repeat_check.txt"""
import os, gzip, pickle, collections, numpy as np
d = pickle.load(open(os.environ['VOTES'], 'rb')); votes, ext, inreg, TL = d['votes'], d['ext'], np.array(d['inreg']), np.array(d['tot_len']); TAG = os.environ.get('TAG', '?')
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_seeder_hg002_repeat_check.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
ch = np.array([e[0] for e in ext]); sd = np.array([e[1] for e in ext]); a = np.array([e[2] for e in ext]); b = np.array([e[3] for e in ext]); need = set(ch.tolist())
iv = collections.defaultdict(list); cls = collections.defaultdict(list)
for l in gzip.open('/data/nirai/ref/rmsk.txt.gz', 'rt'):
    f = l.split('\t')
    if f[5] in need: iv[f[5]].append((int(f[6]), int(f[7]), f[11]))
M = {}
for c, v in iv.items():
    v.sort(); st = np.array([x[0] for x in v]); en = np.array([x[1] for x in v]); cl = np.array([x[2] for x in v]); mg = []
    for s_, e_ in zip(st, en):
        if mg and s_ <= mg[-1][1]: mg[-1][1] = max(mg[-1][1], e_)
        else: mg.append([int(s_), int(e_)])
    ms = np.array([x[0] for x in mg]); me = np.array([x[1] for x in mg]); cum = np.r_[0, np.cumsum(me - ms)]; M[c] = (ms, me, cum, st, en, cl)
def covered_upto(c, x):
    ms, me, cum = M[c][:3]; k = np.searchsorted(ms, x, 'right') - 1
    if k < 0: return 0
    return cum[k] + min(x, me[k]) - ms[k]
def rep_share(c, lo, hi):
    if c not in M or hi <= lo: return 0.0
    return (covered_upto(c, hi) - covered_upto(c, lo)) / (hi - lo)
def dom_class(c, lo, hi):
    if c not in M: return 'none'
    st, en, cl = M[c][3:]; m = (st < hi) & (en > lo)
    if not m.any(): return 'none'
    ov = np.minimum(en[m], hi) - np.maximum(st[m], lo); k = collections.Counter()
    for o, x in zip(ov, cl[m]): k[x] += o
    return k.most_common(1)[0][0]
def place(i, cs):
    lo, hi = float(min(cs)), float(max(cs)) + 2000; fr0, fr1 = lo / TL[i], min(1.0, hi / TL[i]); L = b[i] - a[i]
    return (a[i] + fr0 * L, a[i] + fr1 * L) if sd[i] == '+' else (b[i] - fr1 * L, b[i] - fr0 * L)
def chain(pts, tol=0.1, slack=600, smin=0.55, smax=1.8):
    n = len(pts); P_, Q_ = pts[:, 0], pts[:, 1]; best = (1, None)
    for x in range(n):
        di, dj = P_ - P_[x], Q_ - Q_[x]; ys = np.flatnonzero((di > 0) & (dj > 0) & (dj >= smin * di) & (dj <= smax * di))
        if len(ys) == 0: continue
        s = dj[ys] / di[ys]; Mx = (di[None, :] > 0) & (dj[None, :] > 0) & (np.abs(dj[None, :] - s[:, None] * di[None, :]) <= tol * di[None, :] + slack)
        cnt = Mx.sum(1) + 1
        if cnt.max() > best[0]: m = Mx[cnt.argmax()].copy(); m[x] = True; best = (int(cnt.max()), m)
    return best[1] if best[1] is not None else np.zeros(n, bool)
reg = np.flatnonzero(inreg); tp = {}
for k, i in enumerate(reg):
    js = reg[:k]; ok = (sd[js] == sd[i]) & (np.minimum(b[js], b[i]) - np.maximum(a[js], a[i]) > 0)
    for j in js[ok]: tp[(int(i), int(j))] = int(min(b[i], b[j]) - max(a[i], a[j]))
rows = []
for i, tg in votes.items():
    for j, vv in tg.items():
        u = {}
        for r in vv:
            if r[2] < 3 and r[4] > 0.08:
                k = (int(r[0]), int(r[1]))
                if k not in u or r[3] > u[k]: u[k] = float(r[3])
        if len(u) < 3: continue
        pts = np.array(sorted((x, y, s) for (x, y), s in u.items()))[:40]; m = chain(pts)
        if m.sum() < 3: continue
        c = pts[m]; S = float((c[:, 2] - 0.70).clip(0).sum())
        if S < 0.4: continue
        li, hi_ = place(i, c[:, 0]); lj, hj = place(j, c[:, 1]); ri = rep_share(ch[i], li, hi_); rj = rep_share(ch[j], lj, hj)
        isp = (ch[i] == ch[j]) and (sd[i] == sd[j]) and min(b[i], b[j]) - max(a[i], a[j]) >= 100
        rows.append((i, j, S, ri, rj, isp, dom_class(ch[i], li, hi_)))
S = np.array([r[2] for r in rows]); RI = np.array([r[3] for r in rows]); RJ = np.array([r[4] for r in rows]); ISP = np.array([r[5] for r in rows]); CL = np.array([r[6] for r in rows]); both = (RI >= .5) & (RJ >= .5); one = ((RI >= .5) ^ (RJ >= .5)); none_ = (RI < .5) & (RJ < .5)
P(f'\n=== repeat check [{TAG}] {os.environ["VOTES"].split("/")[-1]}: candidate pairs S>=0.4: {len(rows)}; true {int(ISP.sum())}; share of pairs with both regions >=50% repeat {100*both.mean():.1f}%, one {100*one.mean():.1f}%, none {100*none_.mean():.1f}% ===')
bins = [(500, 1000), (1000, 2000), (2000, 4000), (4000, 10 ** 9)]; tpk = list(tp.items())
for T in (0.4, 1.0, 2.0):
    m = S >= T; P(f'S>={T}: pairs {int(m.sum())}, precision {100*ISP[m].mean():.1f}%; by repeat share of the matched regions: ' + ' | '.join(f'{nm}: precision {100*ISP[m&g].mean():.1f}% (n {int((m&g).sum())}, {100*(m&g).sum()/m.sum():.0f}% of pairs)' for nm, g in (('both repeat', both), ('one repeat', one), ('neither', none_)) if (m & g).sum() >= 20))
    f = m & ~ISP; P(f'   false pairs: share with both regions repeat {100*both[f].mean():.0f}%, at least one {100*(both|one)[f].mean():.0f}%; dominant repeat class of query region (false / true pairs): ' + ', '.join(f'{k} {100*v/f.sum():.0f}%/{100*(m&ISP&(CL==k)).sum()/max(1,(m&ISP).sum()):.0f}%' for k, v in collections.Counter(CL[f]).most_common(5)))
    keep = m & (RI < .5) & (RJ < .5); R = set((int(rows[k][0]), int(rows[k][1])) for k in np.flatnonzero(keep & ISP)); R0 = set((int(rows[k][0]), int(rows[k][1])) for k in np.flatnonzero(m & ISP))
    rc = lambda RR: '/'.join(f'{100*np.mean([k in RR for k, o in tpk if lo <= o < hi]):.0f}' for lo, hi in bins)
    P(f'   ORACLE repeat mask (drop pairs with either matched region >=50% repeat): precision {100*ISP[keep].mean():.1f}% (before {100*ISP[m].mean():.1f}%), recall 500-1k/1-2k/2-4k/4k+ {rc(R)} (before {rc(R0)}), pairs kept {int(keep.sum())} of {int(m.sum())}')
if os.environ.get('ROWS'): pickle.dump(dict(rows=rows, tp=tp, n=len(ext)), open(os.environ['ROWS'], 'wb'))
P('REPEATCHECK_DONE ' + TAG)
