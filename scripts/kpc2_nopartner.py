"""Genomic test of the NO-PARTNER rule on the pooled KPC2 stream (31,222 reads, 44.6x): bank = chunks of CHOSEN reads only (HNSW); a read's depth at each chunk = number of bank chunks with similarity >= T among the top K;
choose the read if mean over chunks of (D - min(count, D)) / D >= 0.25 (same deficit rule as triage), reads < 1000 bases always chosen; blocks of 100 reads. Variant calling on the chosen reads (var_eval_lib, KPC2 truth) vs first-come at the same bases.
Reference: partner-chain results in results/nirai_triage_seeder_payoff_kpc2_v4*.txt; all reads 271 Mb, SNP F1 99.97, indel F1 92.41."""
import os, sys, time, pickle, numpy as np, torch, pod5
sys.path.insert(0, os.path.expanduser('~/rawsamble_work/pylibs')); sys.path.insert(0, os.path.expanduser('~/nirai')); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import faiss
import nirai.seeder as SD, var_eval_lib as V
from nirai.triage import read_paf
torch.set_num_threads(4); faiss.omp_set_num_threads(4)
R0 = os.path.expanduser('~/rawsamble_work/'); PD = R0 + 'kpc2_pool/'; BLK = 100; K = int(os.environ.get('KK', 64)); N = int(os.environ.get('N', 0))
DS = [int(x) for x in os.environ.get('DS', '5,10').split(',')]; TS = [float(x) for x in os.environ.get('TS', '0.75,0.8,0.85').split(',')]
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_kpc2_nopartner.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
names, qlen, _ = read_paf(PD + 'online.paf'); names = names[:N] if N else names; N = len(names)
cache = PD + f'moves/emb_run_once_{N}.pkl'
if os.path.exists(cache): EM, NS = pickle.load(open(cache, 'rb'))
else:
    sd = SD.Seeder(threads=4, run_once=True); sd._faiss = None; rd = pod5.Reader(PD + 'pooled.pod5'); EM = {}; NS = {}; t = time.perf_counter()
    for b in range(0, N, 400):
        for r in rd.reads(selection=names[b:b + 400]):
            x = r.signal.astype(np.float32); E, cs = sd._embed(x); EM[str(r.read_id)] = E.astype(np.float16); NS[str(r.read_id)] = len(x)
    P(f'embedding {N} reads: {time.perf_counter() - t:.0f} s'); pickle.dump((EM, NS), open(cache, 'wb'))
EM = [EM[n].astype(np.float32) for n in names]; NS = [NS[n] for n in names]; ql = np.array([qlen[n] for n in names], float)
fq = {}
with open(PD + 'pooled.fastq') as f:
    rec = []
    for l in f:
        rec.append(l)
        if len(rec) == 4: fq[rec[0][1:].split()[0]] = ''.join(rec); rec = []
keep = [i for i, n in enumerate(names) if n in fq]; real = np.array([len(fq[names[i]].split('\n')[1]) for i in keep]); kidx = {i: j for j, i in enumerate(keep)}
def score(sel, tag):
    d = PD + 'ds/nopartner_' + tag; os.makedirs(d, exist_ok=True)
    with open(d + '/reads.fastq', 'w') as o: o.writelines(fq[names[keep[i]]] for i in sel)
    r = V.score(d + '/reads.fastq', d, threads=16); r['Mb'] = real[sel].sum() / 1e6; return r
def line(label, r): P(f"  {label:<24}{r['Mb']:6.0f} Mb  depth {r['mean_depth']:5.1f}x | SNP F1 {r['SNP']['F1']:6.2f} | indel P {r['indel']['P']:6.2f} R {r['indel']['R']:6.2f} F1 {r['indel']['F1']:6.2f}")
def at_bases(order, b): return order[: int(np.searchsorted(np.cumsum(real[order]), b)) + 1]
P(f'\n=== KPC2 pooled {N} reads, NO partner chains, K={K}, blocks of {BLK}; all reads 271 Mb SNP F1 99.97 indel F1 92.41 ===')
for D in DS:
    for T in TS:
        ix = faiss.IndexHNSWFlat(64, 16, faiss.METRIC_INNER_PRODUCT); ix.hnsw.efConstruction = 100; ix.hnsw.efSearch = 128; chosen = np.zeros(N, bool); t0 = time.perf_counter()
        for b in range(0, N, BLK):
            blk = list(range(b, min(N, b + BLK))); cat = [i for i in blk if len(EM[i]) and ql[i] >= 1000]; dec = {}
            if ix.ntotal and cat:
                Dd, Ii = ix.search(np.concatenate([EM[i] for i in cat]), K); off = np.r_[0, np.cumsum([len(EM[i]) for i in cat])]
                for j, i in enumerate(cat):
                    cnt = ((Dd[off[j]:off[j + 1]] >= T) & (Ii[off[j]:off[j + 1]] >= 0)).sum(1); dec[i] = float(np.mean((D - np.minimum(cnt, D)) / D))
            for i in blk:
                if i in dec and dec[i] < 0.25: continue
                chosen[i] = True
                if len(EM[i]): ix.add(EM[i])
        tf = time.perf_counter() - t0; sel = np.array([kidx[i] for i in np.flatnonzero(chosen) if i in kidx]); b = real[sel].sum()
        P(f'-- D={D} T={T}: chosen {100 * chosen.mean():.1f}% of reads, saving {100 * (1 - b / real.sum()):.1f}% of bases; search+index {tf:.0f} s')
        line('no-partner', score(sel, f'D{D}T{T}')); line('first-come, same bases', score(at_bases(np.arange(len(keep)), b), f'D{D}T{T}_fc'))
P('KPC2NOPARTNEREND')
