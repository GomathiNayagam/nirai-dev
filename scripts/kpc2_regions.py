"""Region test for the triage rule (D=5, frozen v4 seeder, zero-shot): does Nirai thin the over-covered regions and keep the thinly covered ones?
Mix from the pooled KPC2 reads (mapped to the reference with minimap2, mapq>=10, >=50% of read aligned): BASE = random reads added while their span has mean depth < 10 (about 10x over the whole genome);
SPIKE = 3 regions of 150 kb (chromosome 1.00-1.15, 2.60-2.75, 4.20-4.35 Mb) get reads that overlap the region by >=50% until the region mean depth reaches base+10 (about 20x).  Random arrival order.
Arms (D=5, tau 0.25, shorts basecalled, no length correction): seeder score>=1.0 (crowd ON), seeder score>=0.5, ORACLE (true same-strand overlaps from the alignments), plus first-come and random with the same bases.
Report per arm: bases kept, depth and breadth (>=1x/>=5x/>=10x) in spike regions, background and whole genome, share of spike vs base reads kept.
usage: kpc2_regions.py [D] -> results/nirai_kpc2_regions.txt, caches in regtest/"""
import os, sys, re, glob, pickle, collections, numpy as np, pod5, torch
from multiprocessing import Pool
sys.path.append(os.path.expanduser('~/rawsamble_work/pylibs')); import faiss
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)).rsplit('/scripts', 1)[0])
from nirai.triage import triage
MAXM = int(os.environ.get('MAXM', 40)); DS = [int(x) for x in sys.argv[1:]] or [5]; CH = 2000; STRIDE = 500; BLOCK = 400; K = 10; RK = 3
torch.set_num_threads(16); faiss.omp_set_num_threads(16); R0 = os.path.expanduser('~/rawsamble_work/'); WD = R0 + 'regtest/'; PD = R0 + 'kpc2_pool/'; REFFAI = R0 + 'kpc2_truth/KPC2__202310/reference.fna.fai'
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_kpc2_regions.txt'), 'a')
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
def feat(job):
    i, j, vv = job; u = {}
    for cq, ct, s, g in vv:
        if g <= 0.08: continue
        k = (cq, ct)
        if k not in u or s > u[k]: u[k] = s
    if len(u) < 3: return None
    pts = np.array(sorted((x, y, s) for (x, y), s in u.items()))[:MAXM]; m = chain(pts)
    if m.sum() < 3: return None
    c = pts[m]; hi = pts[pts[:, 2] >= 0.85]; n85 = int(chain(hi).sum()) if len(hi) >= 3 else 0
    return (i, j, int(m.sum()), float((c[:, 2] - 0.70).clip(0).sum()), int(c[:, 0].min()), int(c[:, 0].max()), n85)

cl = {}; off = {}; o = 0
for l in open(REFFAI): f = l.split(); cl[f[0]] = int(f[1]); off[f[0]] = o; o += int(f[1])
G = o; SPIKE = [(1000000, 1150000), (2600000, 2750000), (4200000, 4350000)]
# ---- alignments: one primary per read
with pod5.Reader(PD + 'pooled.pod5') as rd: HAVE = set(map(str, rd.read_ids))
AL = {}
for l in open(WD + 'pooled_ref.paf'):
    f = l.split('\t'); q = f[0]
    if q in AL or q not in HAVE or int(f[11]) < 10 or (int(f[3]) - int(f[2])) < 0.5 * int(f[1]): continue
    AL[q] = (int(f[1]), int(f[2]), int(f[3]), f[4], off[f[5]] + int(f[7]), off[f[5]] + int(f[8]))   # qlen, qs, qe, strand, gstart, gend
SEL = WD + 'sel.pkl'
if not os.path.exists(SEL):
    rng = np.random.default_rng(11); pool = sorted(AL); rng.shuffle(pool); dep = np.zeros(G + 1, np.int32); cur = np.zeros(G, np.float64); base = []; rest = []
    def mean_depth(s, e): return cur[s:e].mean()
    for q in pool:
        s, e = AL[q][4], AL[q][5]
        if mean_depth(s, e) < 10: base.append(q); cur[s:e] += 1
        else: rest.append(q)
    bcov = cur.copy(); spike = []
    for (a, b) in SPIKE:
        for q in rest:
            s, e = AL[q][4], AL[q][5]; ov = min(e, b) - max(s, a)
            if ov >= 0.5 * (e - s) and cur[a:b].mean() < bcov[a:b].mean() + 10: spike.append(q); cur[s:e] += 1
    names = base + spike; rng.shuffle(names); isspike = {q: (q in set(spike)) for q in names}
    pickle.dump(dict(names=names, spike=set(spike), base=set(base)), open(SEL, 'wb'))
S_ = pickle.load(open(SEL, 'rb')); names = S_['names']; spikeset = S_['spike']; N = len(names); qlen = {n: AL[n][0] for n in names}; real = np.array([qlen[n] for n in names]); isspike = np.array([n in spikeset for n in names])
inspike = np.zeros(G, bool)
for a, b in SPIKE: inspike[a:b] = True
def depth_of(sel):
    d = np.zeros(G + 1, np.int64)
    for i in sel: d[AL[names[i]][4]] += 1; d[AL[names[i]][5]] -= 1
    return np.cumsum(d)[:G]
dall = depth_of(np.arange(N))
P(f'\n=== region test (max chunk matches per pair {MAXM}): {N} reads ({int((~isspike).sum())} base + {int(isspike.sum())} spike), {real.sum()/1e6:.0f} Mb; all reads: spike regions mean depth {dall[inspike].mean():.1f}x, rest {dall[~inspike].mean():.1f}x, rest >=10x {100*(dall[~inspike]>=10).mean():.1f}%, rest >=5x {100*(dall[~inspike]>=5).mean():.1f}%, min rest depth {dall[~inspike].min()} ===')
# ---- seeder pairs
CACHE = WD + ('pairs.pkl' if MAXM == 40 else f'pairs_m{MAXM}.pkl')
if not os.path.exists(CACHE):
    s = open(os.path.dirname(os.path.abspath(__file__)) + '/overlap_train.py').read(); ns = {}
    exec(re.search(r'class Enc\(nn\.Module\):.*?\n(?=net = )', s, re.S).group(0), {'nn': torch.nn, 'F': torch.nn.functional, 'torch': torch}, ns)
    net = ns['Enc'](); net.load_state_dict(torch.load(R0 + 'melb2/moves/overlap_enc_v4.pt')); net.eval(); sig = {}
    with pod5.Reader(PD + 'pooled.pod5') as rd:
        for rec in rd.reads(selection=names):
            x = rec.signal.astype(np.float32); m = np.median(x); sig[str(rec.read_id)] = np.clip((x - m) / (1.4826 * np.median(np.abs(x - m)) + 1e-6), -4, 4).astype(np.float16)
    P(f'signals loaded {len(sig)} of {N}')
    index = faiss.IndexFlatIP(64); RID = []; CP = []; PAIRS = []; siglen = {}; pool = Pool(12)
    for b0 in range(0, N, BLOCK):
        E, rr, cc = [], [], []
        with torch.no_grad():
            for i in range(b0, min(N, b0 + BLOCK)):
                if names[i] not in sig: continue
                x = sig[names[i]]; siglen[i] = len(x); cs = np.arange(CH // 2, len(x) - CH // 2, STRIDE)
                if len(cs) == 0: continue
                E.append(net(torch.tensor(np.stack([x[c - CH // 2: c + CH // 2].astype(np.float32) for c in cs]))[:, None]).numpy()); rr += [i] * len(cs); cc += list(cs)
        if not E: continue
        E = np.ascontiguousarray(np.concatenate(E), dtype=np.float32)
        if index.ntotal:
            D_, I_ = index.search(E, K); RIDa = np.array(RID); CPa = np.array(CP); votes = collections.defaultdict(list)
            for q in range(len(E)):
                gap = float(D_[q, 0] - D_[q, K - 1])
                for rk in range(RK):
                    t = I_[q, rk]
                    if t >= 0 and D_[q, rk] >= 0.70: votes[(rr[q], int(RIDa[t]))].append((int(cc[q]), int(CPa[t]), float(D_[q, rk]), gap))
            for o in pool.imap_unordered(feat, [(i, j, vv) for (i, j), vv in votes.items() if len(vv) >= 3], chunksize=64):
                if o is not None: PAIRS.append(o)
        index.add(E); RID += rr; CP += cc
        if (b0 // BLOCK) % 5 == 0: P(f'  block {b0 // BLOCK}/{N // BLOCK}: bank {index.ntotal} chunks, pairs {len(PAIRS)}')
    pickle.dump(dict(PAIRS=PAIRS, siglen=siglen), open(CACHE, 'wb')); pool.close()
D = pickle.load(open(CACHE, 'rb')); F = np.array(D['PAIRS']); siglen = D['siglen']; idx = {n: i for i, n in enumerate(names)}
def recs_from(mask):
    out = {r: [] for r in names}
    for k in np.flatnonzero(mask):
        i, j, n, S, lo, hi, n85 = F[k]; i, j = int(i), int(j); f = qlen[names[i]] / siglen[i]; out[names[i]].append((names[j], int(max(0, lo - CH // 2) * f), int(min(siglen[i], hi + CH // 2) * f)))
    return out
def oracle():
    out = {r: [] for r in names}; gs = np.array([AL[n][4] for n in names]); ge = np.array([AL[n][5] for n in names]); st = np.array([AL[n][3] for n in names])
    for i, n in enumerate(names):
        ql, qs, qe, sd, rs, re_ = AL[n]; ov = np.minimum(ge[:i], re_) - np.maximum(gs[:i], rs)
        for j in np.flatnonzero((ov >= 100) & (st[:i] == sd)):
            a, b = max(gs[j], rs), min(ge[j], re_)
            lo, hi = (qs + (a - rs), qs + (b - rs)) if sd == '+' else (qs + (re_ - b), qs + (re_ - a)); out[n].append((names[j], int(lo), int(hi)))
    return out
ARMS = {'seeder score>=1.0 (crowd ON)': recs_from(F[:, 3] >= 1.0), 'seeder score>=0.5 (crowd ON)': recs_from(F[:, 3] >= 0.5), 'ORACLE true overlaps': oracle()}
def report(label, sel):
    d = depth_of(sel); sp = d[inspike]; bg = d[~inspike]; f = lambda x, t: 100 * (x >= t).mean()
    P(f'{label:<34} {real[sel].sum()/1e6:6.0f} Mb ({100*real[sel].sum()/real.sum():4.1f}%) | spike mean {sp.mean():5.1f}x  >=5x {f(sp,5):5.1f}% >=10x {f(sp,10):5.1f}% | rest mean {bg.mean():5.1f}x >=1x {f(bg,1):5.1f}% >=5x {f(bg,5):5.1f}% >=10x {f(bg,10):5.1f}% | spike reads kept {100*isspike[sel].mean()*len(sel)/isspike.sum():4.1f}% base reads kept {100*(~isspike[sel]).mean()*len(sel)/(~isspike).sum():4.1f}%')
def at_bases(order, b): return order[: int(np.searchsorted(np.cumsum(real[order]), b)) + 1]
rng = np.random.default_rng(1); report('ALL reads', np.arange(N))
for Dd in DS:
    P(f'--- D={Dd}')
    for lab, sr in ARMS.items():
        ch = triage(names, qlen, sr, Dd, length_correct=False); sel = np.flatnonzero(ch); b = real[sel].sum()
        report(lab, sel); report('  first-come, same bases', at_bases(np.arange(N), b)); report('  random, same bases', at_bases(rng.permutation(N), b))
P('REGTEST_DONE')
