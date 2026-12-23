"""Second check on candidate pairs: align the raw SIGNALS of the two reads around the chain anchors (banded DTW) and see whether the alignment cost separates true overlaps from repeat-driven false pairs.
Candidates = pairs with chain score S >= 0.4 (human chr20, v4 votes at sim >= 0.70, same run as hg002_adaptive.py: 100 label files, distractor share 0.05).  Read signals are re-read from the pod5 files (read identity rebuilt by replaying the
selection of hg002_zeroshot_pairs.py and checked against the saved extents).  For up to 6 chain anchors per pair: 2000-sample window of read i around the anchor vs the window of read j around its matching anchor, stretched by the chain slope
(2000*slope samples), both z-scored per window and reduced 5x (400 points), banded DTW (band +-15%), cost = mean |difference| along the path.  NULL: same query window against a j window 4000-9000 samples away on the same read (a wrong place on the same read).
Features: cost (mean over anchors), margin = null - cost.  Label-free at run time; the reference only scores them here.
usage: hg002_sigalign.py -> results/nirai_seeder_hg002_sigalign.txt"""
import os, glob, pickle, ctypes, subprocess, tempfile, numpy as np, pod5
VOTES = '/data/nirai/hg002_time/zs_votes_v4_sim70.pkl'; LAB = '/data/nirai/hg002_labels_0428/'; POD = '/data/nirai/hg002_0428/pod5_pass/'; CHROM = 'chr20'; DISTR = 0.05; NF = 100; STEP = 500; DS = 5; NP = 400; BAND = 60; NANC = 6
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_seeder_hg002_sigalign.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
# ---- C banded DTW
C = r'''
#include <math.h>
#include <stdlib.h>
void dtw_batch(const float*A,const float*B,int N,int n,int W,float*out){
  for(int k=0;k<N;k++){const float*a=A+(size_t)k*n,*b=B+(size_t)k*n;int w=2*W+1;float*D=(float*)malloc(sizeof(float)*n*w);
    for(int i=0;i<n;i++)for(int c=0;c<w;c++)D[(size_t)i*w+c]=1e30f;
    for(int i=0;i<n;i++)for(int c=0;c<w;c++){int j=i-W+c;if(j<0||j>=n)continue;float d=fabsf(a[i]-b[j]);float best;
      if(i==0&&j==0)best=0;else{best=1e30f;
        if(i>0){int cj=j-(i-1)+W;if(cj>=0&&cj<w&&D[(size_t)(i-1)*w+cj]<best)best=D[(size_t)(i-1)*w+cj];}
        if(i>0&&j>0){int cj=(j-1)-(i-1)+W;if(cj>=0&&cj<w&&D[(size_t)(i-1)*w+cj]<best)best=D[(size_t)(i-1)*w+cj];}
        if(j>0){int cj=(j-1)-i+W;if(cj>=0&&cj<w&&D[(size_t)i*w+cj]<best)best=D[(size_t)i*w+cj];}}
      D[(size_t)i*w+c]=best+d;}
    out[k]=D[(size_t)(n-1)*w+W]/(2.0f*n);free(D);}}
'''
td = tempfile.mkdtemp(); open(td + '/d.c', 'w').write(C); subprocess.check_call(['gcc', '-O3', '-shared', '-fPIC', td + '/d.c', '-o', td + '/d.so', '-lm']); lib = ctypes.CDLL(td + '/d.so')
def dtw(A, B):
    A = np.ascontiguousarray(A, np.float32); B = np.ascontiguousarray(B, np.float32); o = np.zeros(len(A), np.float32)
    lib.dtw_batch(A.ctypes.data_as(ctypes.c_void_p), B.ctypes.data_as(ctypes.c_void_p), len(A), NP, BAND, o.ctypes.data_as(ctypes.c_void_p)); return o
# ---- candidate pairs with chain anchors
d = pickle.load(open(VOTES, 'rb')); votes, ext, inreg = d['votes'], d['ext'], np.array(d['inreg'])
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
Pairs = []   # i, j, n, S, slope, anchors(list of (ci,cj))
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
        if S < 0.4: continue
        sl = float(np.polyfit(c[:, 0], c[:, 1], 1)[0]) if len(c) >= 2 else 1.0; sl = min(max(sl, 0.55), 1.8)
        ix = np.unique(np.linspace(0, len(c) - 1, min(NANC, len(c))).round().astype(int)); Pairs.append((int(i), int(j), int(m.sum()), S, sl, [(int(c[k, 0]), int(c[k, 1])) for k in ix]))
P(f'\n=== signal alignment check: candidates (chain>=3, S>=0.4) {len(Pairs)} ===')
# ---- replay read identity and load needed signals
need = set(p[0] for p in Pairs) | set(p[1] for p in Pairs); rng = np.random.default_rng(0); files = sorted(glob.glob(LAB + '*.pkl'), key=lambda f: int(f.rsplit('_', 1)[1].split('.')[0]))[:NF]; SIG = {}; n = 0; bad = 0
for lf in files:
    lab = pickle.load(open(lf, 'rb')); name = os.path.basename(lf)[:-4]; sel = [r for r, v in lab.items() if v['chrom'] == CHROM or rng.random() < DISTR]
    if not sel: continue
    with pod5.Reader(POD + name + '.pod5') as rd:
        for rec in rd.reads(selection=sel):
            v = lab[str(rec.read_id)]
            if (v['chrom'], v['strand'], int(v['ref'].min()), int(v['ref'].max())) != ext[n]: bad += 1
            if n in need:
                x = rec.signal.astype(np.float32); m = np.median(x); x = np.clip((x - m) / (1.4826 * np.median(np.abs(x - m)) + 1e-6), -4, 4); L = len(x) // DS * DS; SIG[n] = x[:L].reshape(-1, DS).mean(1).astype(np.float32)
            n += 1
P(f'replayed {n} reads (saved {len(ext)}), extent mismatches {bad}, signals loaded {len(SIG)}')
assert n == len(ext) and bad == 0, 'read identity replay failed'
def win(sig, center, span):
    """NP points covering [center-span/2, center+span/2] (original sample units) from the 5x reduced signal; None if outside"""
    lo = (center - span / 2) / DS; hi = (center + span / 2) / DS
    if lo < 0 or hi > len(sig) - 1: return None
    w = np.interp(np.linspace(lo, hi, NP), np.arange(len(sig)), sig); w = w - w.mean(); return w / (w.std() + 1e-6)
rg = np.random.default_rng(1); A, B, N_, own = [], [], [], []
for pi, (i, j, nn, S, sl, anc) in enumerate(Pairs):
    for ci, cj in anc:
        wa = win(SIG[i], ci, 2000); wb = win(SIG[j], cj, 2000 * sl)
        off = rg.choice([-1, 1]) * rg.integers(4000, 9000); wn = win(SIG[j], cj + off, 2000 * sl)
        if wa is None or wb is None or wn is None: continue
        A.append(wa); B.append(wb); N_.append(wn); own.append(pi)
P(f'windows {len(A)}'); cb = dtw(np.array(A), np.array(B)); cn = dtw(np.array(A), np.array(N_)); own = np.array(own)
cost = np.full(len(Pairs), np.nan); null = np.full(len(Pairs), np.nan)
for pi in np.unique(own): cost[pi] = cb[own == pi].mean(); null[pi] = cn[own == pi].mean()
fi = np.array([p[0] for p in Pairs]); fj = np.array([p[1] for p in Pairs]); S = np.array([p[3] for p in Pairs]); margin = null - cost; ratio = cost / null
isp = np.array([(ch[i] == ch[j]) and (sd[i] == sd[j]) and min(b_[i], b_[j]) - max(a_[i], a_[j]) >= 100 for i, j in zip(fi, fj)]); ok = np.isfinite(cost)
from sklearn.metrics import roc_auc_score
P(f'pairs with >=1 usable window {int(ok.sum())}; true {int(isp[ok].sum())}; median cost true/false {np.median(cost[ok & isp]):.3f}/{np.median(cost[ok & ~isp]):.3f}; median null {np.median(null[ok]):.3f}')
for nm, f in (('cost (low = true)', -cost), ('margin null-cost', margin), ('ratio cost/null (low = true)', -ratio), ('score S', S)): P(f'AUC true vs false, {nm}: {roc_auc_score(isp[ok], f[ok]):.3f}')
bins = [(500, 1000), (1000, 2000), (2000, 4000), (4000, 10 ** 9)]; tpk = list(tp.items()); res = []
def ev(name, m):
    m = m & ok
    if m.sum() < 30: return
    R = set(zip(fi[m].tolist(), fj[m].tolist())); pr = 100 * isp[m].mean(); rc = [100 * np.mean([k in R for k, o in tpk if lo <= o < hi]) for lo, hi in bins]; res.append((name, pr, rc, int(m.sum()))); P(f'{name}: reported {int(m.sum())} precision {pr:.1f}% recall 500-1k/1-2k/2-4k/4k+ ' + '/'.join(f'{x:.0f}' for x in rc))
for T in (0.4, 0.6, 1.0): ev(f'S>={T}', S >= T)
for T in (0.4, 0.6, 1.0):
    for c in np.quantile(cost[ok], (0.2, 0.35, 0.5, 0.65)): ev(f'S>={T} & cost<={c:.3f}', (S >= T) & (cost <= c))
    for mg in (0.02, 0.05, 0.08): ev(f'S>={T} & margin>={mg}', (S >= T) & (margin >= mg))
    for rt in (0.7, 0.8, 0.9): ev(f'S>={T} & cost/null<={rt}', (S >= T) & (ratio <= rt))
pickle.dump(dict(Pairs=[(p[0], p[1], p[2], p[3]) for p in Pairs], cost=cost, null=null, isp=isp), open('/data/nirai/hg002_time/sigalign_feat.pkl', 'wb')); P('SIGALIGN_DONE')
