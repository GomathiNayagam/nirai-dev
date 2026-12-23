"""Proof of concept for the learned multi-read basecaller (idea 2). Question: does a model that sees the ALIGNED signals of N overlapping reads at one locus call the bases better than the same model seeing one read, at about one decoding pass?
Data: melb2 labels (Dorado moves + minimap2: per base reference position and signal sample) give the exact signal stretch of every read for a reference window of L=80 bases. The first read (backbone) keeps its own timing, resampled to T=1000 samples; every other read is warped onto the backbone's time axis base by base (through the reference positions of the move-table labels; this stands in for the DTW path of the seeder alignment, error of that path is injected with JITTER). Target = the reference bases of the window (reverse complement for minus-strand reads; only SAME-strand reads are stacked).
Model: shared per-read conv encoder (stride 4 -> 250 frames), fuse the N reads by mean and max over reads (works for any N), 2-layer BiGRU, CTC over A,C,G,T,blank. One model trained with N drawn from 1..NMAX (NMAX=1 trains the single-read baseline).
Test: 1,500 loci in the held-out last quarter of chromosome_1 (+-3 kb never trained on), each with 4 reads; accuracy = 1 - edit distance / 80 of the greedy CTC call, reported for the first n = 1, 2, 3, 4 reads of each stack. ORACLE alignment (truth positions); alignment noise is a later stage.
usage: multiread_poc.py [steps]   env: NMAX (default 4), THREADS (12), TAG, SMOKE=1, JITTER (alignment error in samples: random offset sd plus slow drift on every warped read, default 0), JITRAND=1 (draw the error uniformly from 0..JITTER per warped read instead of using JITTER), MODEL_OUT -> results/nirai_multiread_poc.txt"""
import os, sys, time, pickle, numpy as np, pod5, torch, torch.nn as nn, torch.nn.functional as F, edlib, pysam, collections
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 20000; NMAX = int(os.environ.get('NMAX', 4)); TH = int(os.environ.get('THREADS', 12)); TAG = os.environ.get('TAG', f'n{NMAX}'); SMOKE = os.environ.get('SMOKE') == '1'; JIT = int(os.environ.get('JITTER', 0)); JITRAND = os.environ.get('JITRAND') == '1'
torch.set_num_threads(TH); rng = np.random.default_rng(0); torch.manual_seed(0); L = 80; T = 1000; B = 48; W = os.path.expanduser('~/rawsamble_work/melb2/'); TS = 'ACGT'
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_multiread_poc.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
KP = os.environ.get('DATA') == 'kpc2'; CHR = 'chromosome' if KP else 'chromosome_1'   # DATA=kpc2: K. pneumoniae KPC2 pooled run (44x, long reads), a different organism from the training data
lab = pickle.load(open((os.path.expanduser('~/rawsamble_work/kpc2_pool/') if KP else W) + 'moves/labels.pkl', 'rb')); fa = pysam.FastaFile(os.path.expanduser('~/rawsamble_work/kpc2_truth/KPC2__202310/reference.fna') if KP else W + 'truth/ATCC_17802__202309/reference.fna'); REF = {c: fa.fetch(c).upper() for c in fa.references}
TEST_LO = int(0.75 * len(REF[CHR])); names = list(lab)[:20000] if SMOKE else list(lab); sig = {}
def norm(x): m = np.median(x); return np.clip((x - m) / (1.4826 * np.median(np.abs(x - m)) + 1e-6), -4, 4).astype(np.float16)
with pod5.Reader(os.path.expanduser('~/rawsamble_work/kpc2_pool/pooled.pod5') if KP else W + 'fc50k/stream/sorted.pod5') as rd:
    for rec in (rd.reads() if (KP and os.environ.get('SEEDER') == '1') else rd.reads(selection=names)): sig[str(rec.read_id)] = norm(rec.signal.astype(np.float32))
R = {}; IDX = collections.defaultdict(list)
for r in names:
    if r not in sig: continue
    v = lab[r]; ok = np.flatnonzero(v['base_ref'] >= 0)
    if len(ok) < 100: continue
    u = v['base_ref'][ok].astype(np.int64); u = u if v['strand'] == '+' else -u
    if np.any(np.diff(u) < 0): continue   # keep reads with a monotone alignment only
    R[r] = (u, ok, v['base_sample'], v['strand'], v['chrom'])
    lo, hi = (u[0], u[-1]) if v['strand'] == '+' else (-u[-1], -u[0])
    for b in range(int(lo) // 500, int(hi) // 500 + 1): IDX[(v['chrom'], v['strand'], b)].append(r)
RN = list(R); RT = [r for r in RN if R[r][4] == CHR and (R[r][0][-1] if R[r][3] == '+' else -R[r][0][0]) > TEST_LO];  P(f'[{TAG}] reads usable {len(R)} of {len(names)}, steps {STEPS}, NMAX {NMAX}, jitter {JIT}, threads {TH}')
def in_test(ch, p): return ch == CHR and TEST_LO - 3000 <= p
def segment(r, p, jit=0):
    """signal stretch of read r for reference window [p, p+L), resampled to T samples, or None"""
    u, ok, bs, st, ch = R[r]; lo, hi = (p, p + L - 1) if st == '+' else (-(p + L - 1), -p)
    i0 = np.searchsorted(u, lo, 'left'); i1 = np.searchsorted(u, hi, 'right')
    if i1 - i0 < L * 0.6 or u[i0] > lo + 2 or u[i1 - 1] < hi - 2: return None
    s0 = int(bs[ok[i0]]); j = ok[i1 - 1] + 1; s1 = int(bs[j]) if j < len(bs) else len(sig[r])
    if jit: s0 += int(rng.integers(-jit, jit + 1)); s1 += int(rng.integers(-jit, jit + 1))
    if s0 < 0 or s1 > len(sig[r]) or not (0.4 * T < s1 - s0 < 3 * T): return None
    x = sig[r][s0:s1].astype(np.float32); return np.interp(np.linspace(0, len(x) - 1, T), np.arange(len(x)), x).astype(np.float32)
def seg_range(r, p):
    """sample range [s0, s1) of read r for reference window [p, p+L), or None"""
    u, ok, bs, st, ch = R[r]; lo, hi = (p, p + L - 1) if st == '+' else (-(p + L - 1), -p)
    i0 = np.searchsorted(u, lo, 'left'); i1 = np.searchsorted(u, hi, 'right')
    if i1 - i0 < L * 0.6 or u[i0] > lo + 2 or u[i1 - 1] < hi - 2: return None
    s0 = int(bs[ok[i0]]); j = ok[i1 - 1] + 1; s1 = int(bs[j]) if j < len(bs) else len(sig[r])
    if s0 < 0 or s1 > len(sig[r]) or not (0.4 * T < s1 - s0 < 3 * T): return None
    return s0, s1
def warped(rb, rk, sb0, sb1):
    """signal of read rk on the time axis of the backbone read rb over its samples [sb0, sb1): per-base alignment through the reference positions (stands in for the DTW path of the seeder alignment)"""
    ub, okb, bsb = R[rb][0], R[rb][1], R[rb][2]; uk, okk, bsk = R[rk][0], R[rk][1], R[rk][2]
    g = np.linspace(sb0, sb1 - 1, T); x = np.interp(g, bsb[okb].astype(np.float64), ub.astype(np.float64)); sk = np.interp(x, uk.astype(np.float64), bsk[okk].astype(np.float64))
    j = rng.uniform(0, JIT) if JITRAND else JIT
    if j: sk = sk + rng.normal(0, j) + np.cumsum(rng.normal(0, j / 30.0, T))   # alignment error (samples): offset plus slow drift
    if sk[0] < 0 or sk[-1] > len(sig[rk]) - 1 or not (0.4 * T < sk[-1] - sk[0] < 3 * T) or np.any(np.diff(sk) < -1): return None
    return np.interp(sk, np.arange(len(sig[rk])), sig[rk].astype(np.float32)).astype(np.float32)
def tgt(ch, st, p):
    s = REF[ch][p:p + L]
    if st == '-': s = s[::-1].translate(str.maketrans('ACGT', 'TGCA'))
    return np.array([TS.find(c) + 1 for c in s], np.int64)
def covering(ch, st, p):
    return [r for r in IDX[(ch, st, p // 500)] + (IDX[(ch, st, (p + L) // 500)] if (p + L) // 500 != p // 500 else []) if R[r][3] == st]
def sample_locus(nmax, test=False, tries=100000):
    for _ in range(tries):
        a = (RT if test else RN)[rng.integers(len(RT if test else RN))]; u, ok, bs, st, ch = R[a]; lo, hi = (u[0], u[-1]) if st == '+' else (-u[-1], -u[0])
        if hi - lo < L + 10: continue
        plo = max(lo, TEST_LO) if test else lo
        if hi - L <= plo: continue
        p = int(rng.integers(plo, hi - L)); t = in_test(ch, p) or in_test(ch, p + L)
        if t != test or 'N' in REF[ch][p:p + L]: continue
        if not test and (in_test(ch, p - 800) or in_test(ch, p + L + 800)): continue
        rg = seg_range(a, p)
        if rg is None: continue
        xb = sig[a][rg[0]:rg[1]].astype(np.float32); segs = [np.interp(np.linspace(0, len(xb) - 1, T), np.arange(len(xb)), xb).astype(np.float32)]
        cands = list({r for r in covering(ch, st, p) if r != a}); rng.shuffle(cands)
        for r in cands:
            if len(segs) == nmax: break
            x = warped(a, r, *rg)
            if x is not None: segs.append(x)
        if len(segs) < (nmax if test else 1): continue
        return segs, tgt(ch, st, p)
    raise RuntimeError('no locus')
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.enc = nn.Sequential(nn.Conv1d(1, 32, 9, 1, 4), nn.BatchNorm1d(32), nn.GELU(), nn.Conv1d(32, 64, 9, 2, 4), nn.BatchNorm1d(64), nn.GELU(), nn.Conv1d(64, 128, 9, 2, 4), nn.BatchNorm1d(128), nn.GELU())
        s.fuse = nn.Linear(256, 128); s.rnn = nn.GRU(128, 128, 2, batch_first=True, bidirectional=True); s.out = nn.Linear(256, 5)
    def forward(s, x, m):   # x [B,N,T] float, m [B,N] bool valid
        b, n, t = x.shape; fv = s.enc(x[m][:, None, :])   # only real reads go through the encoder (padding rows would distort batch norm)
        f = torch.zeros(b, n, fv.shape[1], fv.shape[2]); f[m] = fv; mm = m[:, :, None, None]
        mean = (f * mm).sum(1) / mm.sum(1).clamp(min=1); mx = f.masked_fill(~mm, -1e4).max(1).values
        h = F.gelu(s.fuse(torch.cat([mean, mx], 1).transpose(1, 2))); h, _ = s.rnn(h); return s.out(h).log_softmax(-1)   # [B,F,5]
def batch(nmax):
    X = np.zeros((B, nmax, T), np.float32); M = np.zeros((B, nmax), bool); Y = []
    for i in range(B):
        n = int(rng.integers(1, nmax + 1)); segs, y = sample_locus(n)
        for k, x in enumerate(segs): X[i, k] = x; M[i, k] = True
        Y.append(y)
    return torch.from_numpy(X), torch.from_numpy(M), torch.from_numpy(np.stack(Y))
def decode(lp):
    out = []
    for s in lp.argmax(-1).numpy():
        prev = 0; o = []
        for c in s:
            if c != prev and c != 0: o.append(TS[c - 1])
            prev = c
        out.append(''.join(o))
    return out
def evaluate(net, test):
    net.eval(); acc = {}
    with torch.no_grad():
        for n in range(1, min(NMAX, 4) + 1 if NMAX > 1 else 2):
            X = torch.from_numpy(np.stack([np.stack(s[:n] + [np.zeros(T, np.float32)] * (4 - n)) for s, _ in test])); M = torch.from_numpy(np.array([[True] * n + [False] * (4 - n)] * len(test)))
            pred = []
            for i in range(0, len(test), 100): pred += decode(net(X[i:i + 100], M[i:i + 100]))
            ed = [edlib.align(p, ''.join(TS[c - 1] for c in y), mode='NW')['editDistance'] for p, (_, y) in zip(pred, test)]; acc[n] = 1 - np.mean(ed) / L
    net.train(); return acc
if os.environ.get('EVAL_CKPT') and os.environ.get('ALIGN') == 'dtw':
    import ctypes
    lib = ctypes.CDLL(os.path.expanduser('~/rawsamble_work/signal_poc/libdtw.so')); lib.dtw_band.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p]
    DEC = 3; SLK = 800; ERR0 = 600; NCAND = 8; SEEDER = os.environ.get('SEEDER') == '1'
    if SEEDER: SLK = 1600; ERR0 = 1200   # the seeder's coarse start is only good to about a chunk (2000 samples), so a wider band
    def robust(x): m = np.median(x); return m, 1.4826 * np.median(np.abs(x - m)) + 1e-6
    def dec(x): n = len(x) // DEC; return x[:n * DEC].reshape(n, DEC).mean(1).astype(np.float32)
    def dtw_stack(rb, rk, sb0, sb1, start=None):
        """align read rk to the backbone window by banded DTW; coarse start = truth + uniform(-600, 600) samples. -> (signal on the T-grid of the backbone, cost per point, error in bases vs truth) or None"""
        n = sb1 - sb0; A = sig[rb][sb0:sb1].astype(np.float32); ma, sda = robust(A); ad = dec((A - ma) / sda)
        ub, okb, bsb = R[rb][0], R[rb][1], R[rb][2]; uk, okk, bsk = R[rk][0], R[rk][1], R[rk][2]
        g = np.linspace(sb0, sb1 - 1, T); x = np.interp(g, bsb[okb].astype(np.float64), ub.astype(np.float64)); truth = np.interp(x, uk.astype(np.float64), bsk[okk].astype(np.float64))
        covers = not (truth[0] < 0 or truth[-1] > len(sig[rk]) - 1 or not (0.4 * T < truth[-1] - truth[0] < 3 * T))
        if start is None:
            if not covers: return None   # the read must really cover the window
            s0 = max(0, int(truth[0]) + int(rng.integers(-ERR0, ERR0 + 1)) - SLK)
        else: s0 = max(0, int(start) - SLK)   # start from the seeder anchors; truth is used only to report the error
        seg = sig[rk][s0:s0 + int(1.3 * n) + 2 * SLK].astype(np.float32)
        if len(seg) < n // 2: return None
        mb, sdb = robust(seg); bd = dec((seg - mb) / sdb); B = int((ERR0 + 0.15 * n) // DEC); jp = np.full(len(ad), -1, np.float32); tot = ctypes.c_float()
        if lib.dtw_band(ad.ctypes.data, len(ad), bd.ctypes.data, len(bd), SLK // DEC, B, ctypes.c_float(0.3), jp.ctypes.data, ctypes.byref(tot)) != 0: return None
        good = jp >= 0
        if good.sum() < 20: return None
        tt = np.arange(n); jj = np.interp(tt / DEC, np.flatnonzero(good) + 0.5, jp[good] * DEC + DEC / 2); sk = s0 + np.interp(np.linspace(0, n - 1, T), tt, jj)
        if sk[0] < 0 or sk[-1] > len(sig[rk]) - 1: return None
        return np.interp(sk, np.arange(len(sig[rk])), sig[rk].astype(np.float32)).astype(np.float32), tot.value / len(ad), (float(np.median(np.abs(sk - truth)) / 12.5) if covers else 99.0), (float(abs(start - truth[0])) if (start is not None and covers) else 0.0)
    net = Net(); net.load_state_dict(torch.load(os.environ['EVAL_CKPT'])); P(f'[{TAG}] EVAL with REAL DTW alignment of {os.environ["EVAL_CKPT"]} (coarse start = ' + ('SEEDER ANCHORS' if SEEDER else 'truth +-600 samples') + ')'); rng = np.random.default_rng(123); items = []
    if SEEDER:   # candidates AND coarse starts come from the frozen seeder v4 (bank = all usable reads, exact search), not from the truth
        sys.path.insert(0, os.path.expanduser('~/nirai')); sys.path.append(os.path.expanduser('~/rawsamble_work/pylibs'))
        import nirai.seeder as NS; import faiss
        sd = NS.Seeder(threads=TH, run_once=True); SC = sd.score_scale; t0 = time.time(); ids = list(sig); emb = {}; allE = []; rid = []; pos = []
        for i, r in enumerate(ids):
            E, cs = sd._embed(sig[r].astype(np.float32)); emb[r] = (E, cs)
            if len(E): allE.append(E); rid += [i] * len(E); pos += [int(c) for c in cs]
            if i % 5000 == 0: P(f'[{TAG}] seeder encode {i}/{len(ids)} {time.time()-t0:.0f}s')
        fx = faiss.IndexFlatIP(64); fx.add(np.ascontiguousarray(np.concatenate(allE), np.float32)); rid = np.array(rid); pos = np.array(pos); idx_of = {r: i for i, r in enumerate(ids)}
        P(f'[{TAG}] seeder bank {fx.ntotal} windows from {len(ids)} reads ({time.time()-t0:.0f}s)')
        loci = []
        while len(loci) < (150 if SMOKE else int(os.environ.get('NLOCI', 1500))):
            a = RT[rng.integers(len(RT))]; u, ok, bs, st, ch = R[a]; lo, hi = (u[0], u[-1]) if st == '+' else (-u[-1], -u[0]); plo = max(lo, TEST_LO)
            if hi - L <= plo: continue
            p = int(rng.integers(plo, hi - L))
            if not (in_test(ch, p) and in_test(ch, p + L)) or 'N' in REF[ch][p:p + L]: continue
            rg = seg_range(a, p)
            if rg is not None: loci.append((a, p, rg, ch, st))
        ub = sorted({l[0] for l in loci}); Eq = np.ascontiguousarray(np.concatenate([emb[a][0] for a in ub]), np.float32); D_, I_ = fx.search(Eq, NS.K); off = np.r_[0, np.cumsum([len(emb[a][0]) for a in ub])]; hits = {}
        for k, a in enumerate(ub):   # chain the neighbour votes of every backbone read exactly like the seeder does
            Dk, Ik = D_[off[k]:off[k + 1]], I_[off[k]:off[k + 1]]; cs = emb[a][1]; votes = collections.defaultdict(list)
            for q in range(len(cs)):
                gap = float(Dk[q, 0] - Dk[q, NS.K - 1])
                for rk in range(NS.RANK):
                    t = Ik[q, rk]
                    if t >= 0 and Dk[q, rk] >= NS.MIN_SIM and rid[t] != idx_of[a]: votes[int(rid[t])].append((int(cs[q]), int(pos[t]), float(Dk[q, rk]), gap))
            out = []
            for j, vv in votes.items():
                if len(vv) < 3: continue
                uu = {}
                for cq, ct, sm, g in vv:
                    if g <= NS.CROWD_GAP: continue
                    if (cq, ct) not in uu or sm > uu[(cq, ct)]: uu[(cq, ct)] = sm
                if len(uu) < 3: continue
                pts = np.array(sorted((x, y, sm) for (x, y), sm in uu.items()))[:40]; m = NS.chain(pts)
                if m.sum() < 3: continue
                c = pts[m]; S = float((c[:, 2] - NS.MIN_SIM).clip(0).sum()) * SC
                if S < float(os.environ.get('SMIN', 1.0)): continue
                sl, ic = np.polyfit(c[:, 0], c[:, 1], 1) if len(c) > 2 and np.ptp(c[:, 0]) > 0 else (1.0, 0.0)
                out.append((S, ids[j], float(c[:, 0].min() - NS.CH // 2), float(c[:, 0].max() + NS.CH // 2), sl, ic))
            hits[a] = sorted(out, key=lambda o: -o[0])
        P(f'[{TAG}] seeder: {len(ub)} backbone reads searched ({time.time()-t0:.0f}s)')
        nfound = []; nh = []; ninspan = []; nnear = []; nfalse = 0; ncov = 0; cerr = []; items = []
        for a, p, (sb0, sb1), ch, st in loci:
            segs = [None]; costs = [0.0]; errs = [0.0]; xb = sig[a][sb0:sb1].astype(np.float32); segs[0] = np.interp(np.linspace(0, len(xb) - 1, T), np.arange(len(xb)), xb).astype(np.float32); nc = 0
            for S, r, qlo, qhi, sl, ic in hits.get(a, []):
                if len(segs) == 1 + NCAND: break
                if not (qlo <= sb0 and sb1 <= qhi) or r not in R: continue   # the window must lie inside the overlap the seeder reports
                nc += 1; o = dtw_stack(a, r, sb0, sb1, start=sl * sb0 + ic)
                if o is None: continue
                segs.append(o[0]); costs.append(o[1]); errs.append(o[2]); cerr.append(o[3])
            nfound.append(nc); nh.append(len(hits.get(a, []))); ninspan.append(sum(1 for h in hits.get(a, []) if h[2] <= sb0 and sb1 <= h[3] and h[1] in R)); nnear.append(sum(1 for h in hits.get(a, []) if h[2] - 1000 <= sb0 and sb1 <= h[3] + 1000 and h[1] in R))
            if len(segs) >= 4: items.append((segs, tgt(ch, st, p), np.array(costs), np.array(errs)))
        P(f'[{TAG}] per locus: reported overlaps median {np.median(nh):.0f} (mean {np.mean(nh):.1f}); window inside reported span median {np.median(ninspan):.0f}; within 1000 samples of the span median {np.median(nnear):.0f}; loci with none inside span {100*np.mean(np.array(ninspan)==0):.0f}%')
        P(f'[{TAG}] {len(loci)} loci chosen; seeder gave a usable overlap for the window to median {np.median(nfound):.0f} reads; loci with >=3 aligned reads: {len(items)}; median coarse-start error {np.median(cerr)/12.5:.2f} bases, within 12 / 48 / 100 bases: ' + ' / '.join(f'{100*np.mean(np.array(cerr) <= t*12.5):.0f}%' for t in (12, 48, 100)))
    while not SEEDER and len(items) < (150 if SMOKE else 1500):
        a = RT[rng.integers(len(RT))]; u, ok, bs, st, ch = R[a]; lo, hi = (u[0], u[-1]) if st == '+' else (-u[-1], -u[0]); plo = max(lo, TEST_LO)
        if hi - L <= plo: continue
        p = int(rng.integers(plo, hi - L))
        if not (in_test(ch, p) and in_test(ch, p + L)) or 'N' in REF[ch][p:p + L]: continue
        rg = seg_range(a, p)
        if rg is None: continue
        xb = sig[a][rg[0]:rg[1]].astype(np.float32); segs = [np.interp(np.linspace(0, len(xb) - 1, T), np.arange(len(xb)), xb).astype(np.float32)]; costs = [0.0]; errs = [0.0]
        cands = [r for r in {r for r in covering(ch, st, p)} if r != a]; rng.shuffle(cands)
        for r in cands:
            if len(segs) == 1 + NCAND: break
            o = dtw_stack(a, r, *rg)
            if o is not None: segs.append(o[0]); costs.append(o[1]); errs.append(o[2])
        if len(segs) >= 4: items.append((segs, tgt(ch, st, p), np.array(costs), np.array(errs)))
    if os.environ.get('ITEMS_OUT'): pickle.dump(items, open(os.environ['ITEMS_OUT'], 'wb'))   # aligned stacks (signals, truth, DTW costs, errors) so other models can be tested on the same loci
    allc = np.concatenate([it[2][1:] for it in items]); alle = np.concatenate([it[3][1:] for it in items]); P(f'[{TAG}] {len(items)} loci, {len(allc)} aligned reads: median alignment error {np.median(alle):.2f} bases; within 0.5 / 1 / 2 / 5 bases: ' + ' / '.join(f'{100*np.mean(alle <= t):.0f}%' for t in (0.5, 1, 2, 5)))
    from scipy.stats import spearmanr
    P(f'[{TAG}] Spearman(DTW cost, error) = {spearmanr(allc, alle)[0]:.2f}')
    def run(thr, label):
        tests = []
        for segs, y, c, e in items:
            keep = [segs[0]] + [x for x, cc in zip(segs[1:], c[1:]) if thr is None or cc <= thr]
            if len(keep) >= 4: tests.append((keep[:4], y))
        acc = evaluate(net, tests); P(f'[{TAG}] {label}: {len(tests)} loci, ' + ' '.join(f'n={k}: {100*v:.1f}%' for k, v in acc.items()))
    run(None, 'no filter')
    for q in (0.9, 0.75, 0.5): run(float(np.quantile(allc, q)), f'drop reads with DTW cost above the {int(q*100)}th percentile ({np.quantile(allc, q):.3f})')
    sys.exit()
if os.environ.get('EVAL_CKPT'):   # evaluation only: robustness of a trained model to alignment error (JITTER values in samples; 12.5 samples = 1 base)
    net = Net(); net.load_state_dict(torch.load(os.environ['EVAL_CKPT'])); P(f'[{TAG}] EVAL of {os.environ["EVAL_CKPT"]}')
    for J in [int(x) for x in os.environ.get('EVAL_JITTERS', '0,5,12,25').split(',')]:
        JIT = J; rng = np.random.default_rng(123); test = [sample_locus(4, test=True) for _ in range(150 if SMOKE else 1500)]; a = evaluate(net, test)
        P(f'[{TAG}] alignment error {J} samples: ' + ' '.join(f'n={k}: {100*v:.1f}%' for k, v in a.items()))
    sys.exit()
test = [sample_locus(4, test=True) for _ in range(150 if SMOKE else 1500)]; P(f'[{TAG}] test loci {len(test)} (held-out last quarter of chromosome_1), 4 reads each')
net = Net(); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=STEPS); t0 = time.time(); net.train()
for step in range(STEPS):
    X, M, Y = batch(NMAX); lp = net(X, M); loss = F.ctc_loss(lp.transpose(0, 1), Y, torch.full((B,), lp.shape[1], dtype=torch.long), torch.full((B,), L, dtype=torch.long), blank=0, zero_infinity=True)
    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sch.step()
    if step % 100 == 0: P(f'[{TAG}] step {step} loss {loss.item():.3f} {time.time()-t0:.0f}s')
    if (step % 2000 == 1999) or step == STEPS - 1:
        a = evaluate(net, test); P(f'[{TAG}] step {step} TEST accuracy by number of reads: ' + ' '.join(f'n={k}: {100*v:.1f}%' for k, v in a.items()))
        torch.save(net.state_dict(), W + f'moves/multiread_poc_{TAG}.pt')
P(f'[{TAG}] MULTIREAD_DONE')
