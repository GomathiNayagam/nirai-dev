"""Calibration test: v4 (frozen, read-only) on SIMULATED signals of the SAME read layout as the real HG002 chr20 zero-shot test.
Layout = the 25,492 reads of /data/nirai/hg002_time/zs_votes_v4_sim70.pkl (chr20 region reads + 5% distractors from other chromosomes; chrom, strand, start, end, arrival order identical).
Signals = squigulator 0.5.0 (-x dna-r10-prom, default noise, --full-contigs on the GRCh38 segment of each read; 12.6 samples/base vs 12.9 real); built by simhuman/ (real_extents.fa -> chr20_real_layout.blow5).
Everything after the signal is the same as hg002_zeroshot_pairs.py with PREFILTER=slope SIMMIN=0.7: HNSW (M32, efC80, efS64), K=10, top-5 kept, chunk 2000 samples, stride 500, causal bank.
Saves votes in the same format, so hg002_zeroshot_eval.py / hg002_adaptive.py read them unchanged (VOTES env).  usage: sim_chr20_pairs.py -> results/nirai_seeder_sim_chr20.txt"""
import os, sys, re, time, pickle, collections, numpy as np, torch, pyslow5
sys.path.append(os.path.expanduser('~/rawsamble_work/pylibs')); import faiss
TH = int(os.environ.get('THREADS', 6)); torch.set_num_threads(TH); faiss.omp_set_num_threads(TH); CH = 2000; STRIDE = 500; RUNONCE = os.environ.get('RUNONCE') == '1'; K = 10; KEEP = 5; SIMMIN = 0.70
REAL = os.environ.get('LAYOUT', '/data/nirai/hg002_time/zs_votes_v4_sim70.pkl'); BLOW = os.environ.get('BLOW', os.path.expanduser('~/rawsamble_work/simhuman/chr20_real_layout.blow5'))
ENC = os.path.expanduser('~/rawsamble_work/melb2/moves/overlap_enc_v4.pt'); VOT = os.environ.get('VOTES', os.path.expanduser('~/rawsamble_work/simhuman/sim_votes_v4_sim70.pkl'))
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_seeder_sim_chr20.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
src = open(os.path.expanduser('~/thusumbu_repo/scripts/overlap_train.py')).read(); ns = {}
exec(re.search(r'class Enc\(nn\.Module\):.*?\n(?=net = )', src, re.S).group(0), {'nn': torch.nn, 'F': torch.nn.functional, 'torch': torch}, ns)
net = ns['Enc'](); net.load_state_dict(torch.load(ENC)); net.eval()
for p in net.parameters(): p.requires_grad_(False)
L = pickle.load(open(REAL, 'rb')); ext, inreg, CHROM = L['ext'], L['inreg'], L['chrom']; N = len(ext)
def consistent_slope(v, tol=0.1, slack=600, smin=0.55, smax=1.8):
    v = sorted(set(v))[:30]; best = 1 if v else 0
    for x in range(len(v)):
        for y in range(x + 1, len(v)):
            di, dj = v[y][0] - v[x][0], v[y][1] - v[x][1]
            if di <= 0 or dj <= 0 or not (smin <= dj / di <= smax): continue
            s = dj / di; c = 2
            for z in range(y + 1, len(v)):
                zi, zj = v[z][0] - v[x][0], v[z][1] - v[x][1]
                if zi > 0 and zj > 0 and abs(zj - s * zi) <= tol * zi + slack: c += 1
            best = max(best, c)
    return best
sig = {}; s5 = pyslow5.Open(BLOW, 'r')
for r in s5.seq_reads():
    i = int(re.search(r'!r(\d+)!', r['read_id']).group(1)); x = np.asarray(r['signal'], np.float32); m = np.median(x); sig[i] = np.clip((x - m) / (1.4826 * np.median(np.abs(x - m)) + 1e-6), -4, 4).astype(np.float16)
s5.close(); assert len(sig) == N, (len(sig), N)
P(f'\n=== SIMULATED chr20 layout, v4 frozen, region {CHROM}, {N} reads ({sum(inreg)} region), threads {TH} ===')
index = faiss.IndexHNSWFlat(64, 32, faiss.METRIC_INNER_PRODUCT); index.hnsw.efConstruction = 80; index.hnsw.efSearch = 64
bank_rd, bank_c = [], []; allvotes = {}; t0 = time.time(); tot_len = []
for n in range(N):
    x = sig.pop(n).astype(np.float32); tot_len.append(len(x))
    if RUNONCE:   # option-3 test: frozen v4 conv stack run once per read, windows pooled from frame features (stride 480)
        if len(x) < 2016: continue
        with torch.no_grad():
            f = net.f[:15](torch.tensor(x.astype(np.float32))[None, None])[0]; st = [a for a in range(0, f.shape[1] - 63 + 1, 15) if a * 32 + CH <= len(x)]
            if not st: continue
            w = torch.stack([torch.nn.functional.adaptive_avg_pool1d(f[:, a:a + 63][None], 8)[0].flatten() for a in st]); cs = np.array(st) * 32 + CH // 2
            E = torch.nn.functional.normalize(net.f[17](w), dim=1).numpy()
    else:
        cs = np.arange(CH // 2, len(x) - CH // 2, STRIDE)
        if len(cs) == 0: continue
        with torch.no_grad(): E = net(torch.tensor(np.stack([x[c - CH // 2: c + CH // 2] for c in cs]))[:, None]).numpy()
    if index.ntotal:
        S, I = index.search(E, K); votes = collections.defaultdict(list)
        for qi in range(len(cs)):
            gap = float(S[qi][0] - S[qi][K - 1])
            for rk in range(KEEP):
                t = I[qi][rk]
                if t >= 0 and S[qi][rk] >= SIMMIN: votes[bank_rd[t]].append((int(cs[qi]), bank_c[t], rk, float(S[qi][rk]), gap))
        keep = {j: np.array(vv, np.float32) for j, vv in votes.items() if len(vv) >= 3 and consistent_slope([(a[0], a[1]) for a in vv]) >= 3}
        if keep: allvotes[n] = keep
    index.add(E); bank_rd += [n] * len(cs); bank_c += [int(c) for c in cs]
    if n % 2000 == 0: P(f'  read {n}/{N}: bank {len(bank_c)}, {time.time()-t0:.0f}s')
P(f'reads {N}; pairs with >=3 raw votes {sum(len(v) for v in allvotes.values())}; samples median {np.median(tot_len):.0f}')
pickle.dump(dict(votes=allvotes, ext=ext, inreg=inreg, tot_len=tot_len, chrom=CHROM), open(VOT, 'wb')); P('SIMCHR20_DONE')
