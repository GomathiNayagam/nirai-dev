"""Yeast (S. cerevisiae, R10.4.1 PromethION-style run, Zenodo 18860968) zero-shot test of the frozen v4 seeder: pair precision/recall of fixed score rules (and fan rules for reference).
Reads: first NREAD labelled reads (arrival order = label file order) of the first yeast label file(s); labels (from hg002_label.py: Dorado moves + minimap2 to sacCer3) give truth only: same chrom, same strand, reference overlap >= 100 bases, earlier read.
Seeder as in mockmix_saur.py: exact faiss search K=10, rank<3, sim>=0.70, crowd gap, slope chain, S = sum(clip(sim-0.70,0)).  No yeast data ever used for v4 training.
usage: yeast_pairs.py [NREAD] -> results/nirai_seeder_yeast.txt, cache yeast_pairs/pairs_N.pkl"""
import os, sys, re, glob, pickle, collections, numpy as np, pod5, torch
from multiprocessing import Pool
sys.path.append(os.path.expanduser('~/rawsamble_work/pylibs')); import faiss
MAXM = int(os.environ.get('MAXM', 40)); HNSW = int(os.environ.get('HNSW_EF', 0)); NOCROWD = os.environ.get('NOCROWD') == '1'; NREAD = int(sys.argv[1]) if len(sys.argv) > 1 else 30000; CH = 2000; STRIDE = 500; BLOCK = 400; K = 10; RK = 3
torch.set_num_threads(16); faiss.omp_set_num_threads(16); R0 = os.path.expanduser('~/rawsamble_work/'); WD = R0 + 'yeast_pairs/'; os.makedirs(WD, exist_ok=True)
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_seeder_yeast.txt'), 'a')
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
        if g <= 0.08 and not NOCROWD: continue
        k = (cq, ct)
        if k not in u or s > u[k]: u[k] = s
    if len(u) < 3: return None
    pts = np.array(sorted((x, y, s) for (x, y), s in u.items()))[:MAXM]; m = chain(pts)
    if m.sum() < 3: return None
    c = pts[m]; hi = pts[pts[:, 2] >= 0.85]; n85 = int(chain(hi).sum()) if len(hi) >= 3 else 0
    return (i, j, int(m.sum()), float((c[:, 2] - 0.70).clip(0).sum()), int(c[:, 0].min()), int(c[:, 0].max()), n85)

LD = '/data/nirai/yeast_labels/'; PDIR = '/data/nirai/yeast/raw/ygDNA_raw_1/pod5_skip_1/'
files = sorted(glob.glob(LD + '*.pkl'), key=lambda f: int(f.rsplit('_', 1)[1].split('.')[0])); lab = {}; src_of = {}
for f in files:
    d = pickle.load(open(f, 'rb'))
    for r, v in d.items():
        if len(lab) >= NREAD: break
        lab[r] = (v['chrom'], v['strand'], int(v['ref'].min()), int(v['ref'].max())); src_of[r] = PDIR + os.path.basename(f)[:-4] + '.pod5'
    if len(lab) >= NREAD: break
names = list(lab); N = len(names); idx = {n: i for i, n in enumerate(names)}
RUNONCE = os.environ.get('RUNONCE') == '1'   # option-3 test: frozen v4 conv stack run once per read, windows pooled from frame features (stride 480)
CACHE = WD + f'pairs_{NREAD}' + ('_runonce' if RUNONCE else '') + (f'_hnsw{HNSW}' if HNSW else '') + ('_nocrowd' if NOCROWD else '') + ('' if MAXM == 40 else '_nocap') + '.pkl'
if not os.path.exists(CACHE):
    s = open(os.path.dirname(os.path.abspath(__file__)) + '/overlap_train.py').read(); ns = {}
    exec(re.search(r'class Enc\(nn\.Module\):.*?\n(?=net = )', s, re.S).group(0), {'nn': torch.nn, 'F': torch.nn.functional, 'torch': torch}, ns)
    net = ns['Enc'](); net.load_state_dict(torch.load(R0 + 'melb2/moves/overlap_enc_v4.pt')); net.eval(); sig = {}
    byf = collections.defaultdict(list)
    for r in names: byf[src_of[r]].append(r)
    for pf, rs in byf.items():
        with pod5.Reader(pf) as rd:
            for rec in rd.reads(selection=rs):
                x = rec.signal.astype(np.float32); m = np.median(x); sig[str(rec.read_id)] = np.clip((x - m) / (1.4826 * np.median(np.abs(x - m)) + 1e-6), -4, 4).astype(np.float16)
    P(f'signals loaded {len(sig)} of {N}')
    index = faiss.IndexFlatIP(64)
    if HNSW: index = faiss.IndexHNSWFlat(64, 32, faiss.METRIC_INNER_PRODUCT); index.hnsw.efConstruction = 200; index.hnsw.efSearch = HNSW   # approximate search test
    RID = []; CP = []; PAIRS = []; siglen = {}; pool = Pool(12)
    for b0 in range(0, N, BLOCK):
        E, rr, cc = [], [], []
        with torch.no_grad():
            for i in range(b0, min(N, b0 + BLOCK)):
                if names[i] not in sig: continue
                x = sig[names[i]]; siglen[i] = len(x)
                if RUNONCE:
                    if len(x) < 2016: continue
                    f = net.f[:15](torch.tensor(x.astype(np.float32))[None, None])[0]; st = list(range(0, f.shape[1] - 63 + 1, 15))
                    if not st or st[-1] * 32 + 2000 > len(x): st = [a for a in st if a * 32 + 2000 <= len(x)]
                    if not st: continue
                    w = torch.stack([torch.nn.functional.adaptive_avg_pool1d(f[:, a:a + 63][None], 8)[0].flatten() for a in st]); cs = np.array(st) * 32 + CH // 2
                    E.append(torch.nn.functional.normalize(net.f[17](w), dim=1).numpy()); rr += [i] * len(cs); cc += list(cs); continue
                cs = np.arange(CH // 2, len(x) - CH // 2, STRIDE)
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
F = np.array(pickle.load(open(CACHE, 'rb'))['PAIRS']); F = F[F[:, 3] >= 0.4]; I = F[:, 0].astype(int); J = F[:, 1].astype(int); S = F[:, 3]
# truth: earlier read, same chrom+strand, overlap in reference >= 100
truth = {}; grp = collections.defaultdict(list)
for i, n in enumerate(names): grp[lab[n][:2]].append(i)
for g, ii in grp.items():
    a = np.array([lab[names[i]][2] for i in ii]); b = np.array([lab[names[i]][3] for i in ii]); ii = np.array(ii)
    for k in range(1, len(ii)):
        ov = np.minimum(b[:k], b[k]) - np.maximum(a[:k], a[k])
        for t in np.flatnonzero(ov >= 100): truth[(int(ii[k]), int(ii[t]))] = int(ov[t])
ISP = np.array([(i, j) in truth for i, j in zip(I, J)]); fan = np.bincount(I, minlength=N)[I]; mito = np.array([lab[names[i]][0] == 'chrM' for i in range(N)])
bl = np.array([lab[n][3] - lab[n][2] for n in names]); P(f'\n=== yeast zero-shot, frozen v4{" RUN-ONCE trunk" if RUNONCE else ""}{f", HNSW efSearch {HNSW}" if HNSW else ""}, crowd filter {"OFF" if NOCROWD else "ON"}, max chunk matches {MAXM}: {N} reads, aligned {bl.sum()/1e6:.0f} Mb (nuclear {bl[~mito].sum()/12.07e6:.1f}x), chrM reads {100*mito.mean():.0f}%; candidate pairs S>=0.4: {len(F)}, true {int(ISP.sum())} ({100*ISP.mean():.1f}%); true overlap pairs >=100 b: {len(truth)} ===')
bins = [(500, 1000), (1000, 2000), (2000, 4000), (4000, 10 ** 9)]
def run(gname, gi):
    gm = gi[I]; tg = [[k for k, o in truth.items() if lo <= o < hi and gi[k[0]]] for lo, hi in bins]
    for nm, rule in (('S>=0.4', S >= 0.4), ('S>=0.5', S >= 0.5), ('S>=1.0', S >= 1.0), ('S>=2.0', S >= 2.0), ('S>=0.4+0.2*log2(1+fan) [human fan]', S >= 0.4 + 0.2 * np.log2(1 + fan)), ('S>=0.8+0.5*log2(1+nf) n/a', S >= 1e9)):
        if 'n/a' in nm: continue
        m = rule & gm; R = set(zip(I[m & ISP].tolist(), J[m & ISP].tolist())); rc = [100 * np.mean([k in R for k in kk]) if kk else float('nan') for kk in tg]
        P(f'  {gname:<14} {nm:<36} reported {int(m.sum()):6d} precision {100*ISP[m].mean():5.1f}% recall 500-1k/1-2k/2-4k/4k+ ' + '/'.join(f'{x:.0f}' for x in rc))
run('nuclear', ~mito); run('chrM', mito); run('all', np.ones(N, bool))
m = (S >= 1.0) & ~ISP & ~mito[I]; P(f'false pairs at S>=1.0 (nuclear): {int(m.sum())}; of which the two reads are on the same chrom+strand but overlap <100 b: {int(np.mean([(lab[names[i]][:2] == lab[names[j]][:2]) for i, j in zip(I[m], J[m])]) * m.sum())}')
P('YEAST_DONE')
