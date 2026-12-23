"""Triage payoff with the FROZEN v4 seeder on the pooled KPC2 stream (31,222 reads, 271 Mb, 44.6x, 4 flow cells): v4 never saw K. pneumoniae, so this is zero-shot (the melb2 payoff cannot be used: v4 trained on most of melb2).
Stage 1 (cached, moves/kpc2_v4_pairs.pkl): embed chunks (2000 samples, stride STRIDE), exact search (faiss, K=10) of chunks of EARLIER reads (blocks of 400 reads do not see each other); keep matches with sim >= 0.70, ranks < 3;
per (query, target) pair: best slope chain (slope 0.55-1.8, tol 0.1+600, first 40 matches); features n, S = sum(sim-0.70) over chain, span in query samples; computed with the crowd filter ON (gap > 0.08) and OFF.
Stage 2: arms = rules on the cached pairs, then nirai.triage.triage (shorts always basecalled) at D=3,5,10 and variant calling (var_eval_lib, KPC2 truth), compared with first-come and random subsets of the SAME real bases.
Arms: old rule (sim>=0.85 matches only, chain>=3), S>=0.5, S>=1.0, adaptive S >= 0.4+0.2*log2(1+fan_i), S>=0.5 with crowd filter OFF.
Reference numbers for all reads: 271 Mb, SNP F1 99.97, indel F1 92.41.  usage: triage_seeder_kpc2_payoff_v4.py [D ...] -> results/nirai_triage_seeder_payoff_kpc2_v4.txt"""
import os, sys, re, pickle, collections, numpy as np, pod5, torch
from multiprocessing import Pool
sys.path.append(os.path.expanduser('~/rawsamble_work/pylibs')); import faiss
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)).rsplit('/scripts', 1)[0])
import var_eval_lib as V
from nirai.triage import read_paf, triage
MAXM = int(os.environ.get('MAXM', 40)); RUNONCE = os.environ.get('RUNONCE') == '1'; NC = ('' if MAXM == 40 else '_nocap') + ('_runonce' if RUNONCE else ''); DS = [int(x) for x in sys.argv[1:]] or [3, 5, 10]; CH = 2000; STRIDE = int(os.environ.get('STRIDE', 500)); BLOCK = 400; K = 10; RK = 3
torch.set_num_threads(16); faiss.omp_set_num_threads(16); R0 = os.path.expanduser('~/rawsamble_work/'); PD = R0 + 'kpc2_pool/'
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_triage_seeder_payoff_kpc2_v4' + NC + '.txt'), 'a')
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
    """job = (i, j, matches [(cq, ct, sim, gap)]) -> {crowd: (i, j, n, S, lo, hi, n85)} for crowd True/False"""
    i, j, vv = job; out = {}
    for crowd in (True, False):
        u = {}
        for cq, ct, s, g in vv:
            if crowd and g <= 0.08: continue
            k = (cq, ct)
            if k not in u or s > u[k]: u[k] = s
        if len(u) < 3: continue
        pts = np.array(sorted((x, y, s) for (x, y), s in u.items()))[:MAXM]; m = chain(pts)
        if m.sum() < 3: continue
        c = pts[m]; hi = pts[pts[:, 2] >= 0.85]; n85 = int(chain(hi).sum()) if len(hi) >= 3 else 0
        out[crowd] = (i, j, int(m.sum()), float((c[:, 2] - 0.70).clip(0).sum()), int(c[:, 0].min()), int(c[:, 0].max()), n85)
    return out
names, qlen, recs0 = read_paf(PD + 'online.paf'); N = len(names); CACHE = PD + f'moves/kpc2_v4_pairs_s{STRIDE}{NC}.pkl'
if not os.path.exists(CACHE):
    src = open(os.path.dirname(os.path.abspath(__file__)) + '/overlap_train.py').read(); ns = {}
    exec(re.search(r'class Enc\(nn\.Module\):.*?\n(?=net = )', src, re.S).group(0), {'nn': torch.nn, 'F': torch.nn.functional, 'torch': torch}, ns)
    net = ns['Enc'](); net.load_state_dict(torch.load(R0 + 'melb2/moves/overlap_enc_v4.pt')); net.eval(); sig = {}
    with pod5.Reader(PD + 'pooled.pod5') as rd:
        for rec in rd.reads(selection=names):
            x = rec.signal.astype(np.float32); m = np.median(x); sig[str(rec.read_id)] = np.clip((x - m) / (1.4826 * np.median(np.abs(x - m)) + 1e-6), -4, 4).astype(np.float16)
    P(f'\n=== KPC2 pooled {N} reads, v4 zero-shot: signals loaded {len(sig)}; exact search stride {STRIDE}, blocks of {BLOCK} ===')
    index = faiss.IndexFlatIP(64); RID = []; CP = []; PAIRS = {True: [], False: []}; siglen = {}; pool = Pool(12)
    for b0 in range(0, N, BLOCK):
        E, rr, cc = [], [], []
        with torch.no_grad():
            for i in range(b0, min(N, b0 + BLOCK)):
                x = sig[names[i]]; siglen[i] = len(x)
                if RUNONCE:   # option-3 test: frozen v4 conv stack run once per read, windows pooled from frame features (stride 480)
                    if len(x) < 2016: continue
                    f = net.f[:15](torch.tensor(x.astype(np.float32))[None, None])[0]; st = [a for a in range(0, f.shape[1] - 63 + 1, 15) if a * 32 + 2000 <= len(x)]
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
            jobs = [(i, j, vv) for (i, j), vv in votes.items() if len(vv) >= 3]
            for o in pool.imap_unordered(feat, jobs, chunksize=64):
                for crowd, f in o.items(): PAIRS[crowd].append(f)
        index.add(E); RID += rr; CP += cc
        if (b0 // BLOCK) % 5 == 0: P(f'  block {b0 // BLOCK}/{N // BLOCK}: bank {index.ntotal} chunks, pairs crowd-ON {len(PAIRS[True])} OFF {len(PAIRS[False])}')
    pickle.dump(dict(PAIRS=PAIRS, siglen=siglen), open(CACHE, 'wb')); pool.close()
D = pickle.load(open(CACHE, 'rb')); PAIRS, siglen = D['PAIRS'], D['siglen']
def recs_from(F, mask):
    out = {r: [] for r in names}
    for k in np.flatnonzero(mask):
        i, j, n, S, lo, hi, n85 = F[k]; i, j = int(i), int(j); r = names[i]; f = qlen[r] / siglen[i]; out[r].append((names[j], int(max(0, lo - CH // 2) * f), int(min(siglen[i], hi + CH // 2) * f)))
    return out
Fon = np.array(PAIRS[True]); Foff = np.array(PAIRS[False]); fan = np.bincount(Fon[:, 0].astype(int)[Fon[:, 3] >= 0.4], minlength=N)[Fon[:, 0].astype(int)]
ARMS = {'old rule (sim>=0.85, chain>=3, crowd ON)': recs_from(Fon, Fon[:, 6] >= 3), 'score>=0.5 (crowd ON)': recs_from(Fon, Fon[:, 3] >= 0.5), 'score>=1.0 (crowd ON)': recs_from(Fon, Fon[:, 3] >= 1.0),
        'adaptive S>=0.4+0.2*log2(1+fan_i) (crowd ON)': recs_from(Fon, Fon[:, 3] >= 0.4 + 0.2 * np.log2(1 + fan)), 'score>=0.5 (crowd OFF)': recs_from(Foff, Foff[:, 3] >= 0.5)}
P('pairs per arm: ' + '; '.join(f'{k}: {sum(len(v) for v in r.values())}' for k, r in ARMS.items()))
fq = {}
with open(PD + 'pooled.fastq') as f:
    rec = []
    for l in f:
        rec.append(l)
        if len(rec) == 4: fq[rec[0][1:].split()[0]] = ''.join(rec); rec = []
keep = [i for i, n in enumerate(names) if n in fq]; real = np.array([len(fq[names[i]].split('\n')[1]) for i in keep]); P(f'{len(keep)} reads with basecalls, {real.sum()/1e6:.0f} Mb')
def score(sel, tag):
    d = PD + 'ds/seeder_v4_' + tag; os.makedirs(d, exist_ok=True)
    with open(d + '/reads.fastq', 'w') as o: o.writelines(fq[names[keep[i]]] for i in sel)
    r = V.score(d + '/reads.fastq', d, threads=16); r['Mb'] = real[sel].sum() / 1e6; return r
def line(label, r): P(f"{label:<28}{r['Mb']:6.0f} Mb  depth {r['mean_depth']:5.1f}x | SNP F1 {r['SNP']['F1']:6.2f} | indel P {r['indel']['P']:6.2f} R {r['indel']['R']:6.2f} F1 {r['indel']['F1']:6.2f}")
def at_bases(order, b): return order[: int(np.searchsorted(np.cumsum(real[order]), b)) + 1]
rng = np.random.default_rng(1); P('(reference: all reads 271 Mb 44.6x SNP F1 99.97 indel F1 92.41; v2 + 0.85 numbers in nirai_triage_seeder_payoff_kpc2.txt)')
for Dd in DS:
    for ai, (lab, sr) in enumerate(ARMS.items()):
        ch = triage(names, qlen, sr, Dd, length_correct=False); sel = np.array([j for j, i in enumerate(keep) if ch[i]]); b = real[sel].sum(); tag = f'a{ai}D{Dd}'
        P(f'-- v4 {lab}, D={Dd}: chosen {100*ch.mean():.1f}% of reads, saving {100*(1-b/real.sum()):.1f}% of bases')
        line('  seeder', score(sel, tag)); line('  first-come, same bases', score(at_bases(np.arange(len(keep)), b), tag + '_fc'))
        rr = [score(at_bases(rng.permutation(len(keep)), b), f'{tag}_r{k}') for k in range(2)]
        P(f"{'  random, same bases (mean 2)':<28}{np.mean([x['Mb'] for x in rr]):6.0f} Mb  depth {np.mean([x['mean_depth'] for x in rr]):5.1f}x | SNP F1 {np.mean([x['SNP']['F1'] for x in rr]):6.2f} | indel F1 {np.mean([x['indel']['F1'] for x in rr]):6.2f}")
P('KPC2_V4_PAYOFF_DONE')
