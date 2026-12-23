"""Amplicon test WITHOUT pair/partner chains: depth of a read = median over its chunks of the number of neighbours (similarity >= T, among top K) in a bank that holds only CHOSEN reads.
Skip a read if depth >= D; skipped reads take the species of their neighbours' reads (majority). Blocks of 40 reads (a block does not see itself). Embeddings are cached once."""
import os, sys, time, collections, pickle, numpy as np, torch, pod5
sys.path.insert(0, os.path.expanduser('~/rawsamble_work/pylibs')); sys.path.insert(0, os.path.expanduser('~/nirai')); import faiss
import nirai.seeder as SD
torch.set_num_threads(4); faiss.omp_set_num_threads(4)
Z = os.path.expanduser('~/rawsamble_work/zymo16s/'); REP = os.environ.get('REP', '1'); N = int(os.environ.get('N', 30000)); BLK = 40; K = int(os.environ.get('KK', 64))
DS = [int(x) for x in os.environ.get('DS', '5,10,20,50').split(',')]; TS = [float(x) for x in os.environ.get('TS', '0.8,0.9').split(',')]
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_zymo16s_nopartner.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
TRUTH = {'Pseudomonas_aeruginosa': 4.2, 'Escherichia_coli': 10.1, 'Salmonella_enterica': 10.4, 'Lactobacillus_fermentum': 18.4, 'Enterococcus_faecalis': 9.9, 'Staphylococcus_aureus': 15.5, 'Listeria_monocytogenes': 14.1, 'Bacillus_subtilis': 17.4}; SPS = list(TRUTH)
sp = {}
for l in open(Z + f'map/rep{REP}.hits.tsv'): a = l.split('\t'); sp[a[0]] = a[1]
cache = Z + f'map/emb_rep{REP}_{N}.pkl'
if os.path.exists(cache): names, EM, NS = pickle.load(open(cache, 'rb'))
else:
    items = []
    for f in sorted(os.listdir(Z + 'pod5')):
        with pod5.Reader(Z + 'pod5/' + f) as rd:
            for r in rd.reads():
                i = str(r.read_id)
                if i in sp: items.append((int(r.start_sample), f, i))
    items.sort(); items = items[:N]; names = [i for _, _, i in items]; byfile = collections.defaultdict(list)
    for _, f, i in items: byfile[f].append(i)
    sd = SD.Seeder(threads=4, run_once=True); sd._faiss = None; raw = {}
    for f, ids in byfile.items():
        with pod5.Reader(Z + 'pod5/' + f) as rd:
            for r in rd.reads(selection=ids): raw[str(r.read_id)] = r.signal.astype(np.float32)
    t = time.perf_counter(); EM = []; NS = []
    for n in names: E, cs = sd._embed(raw[n]); EM.append(E.astype(np.float32)); NS.append(len(raw[n]))
    P(f'embedding {len(names)} reads: {time.perf_counter() - t:.0f} s'); pickle.dump((names, EM, NS), open(cache, 'wb'))
N = len(names); lab = np.array([sp[n] for n in names]); tot_s = sum(NS) / 1e6
def ab(c): t = sum(c.values()); return {k: 100 * c.get(k, 0) / t for k in SPS}
def l1(a, b): return sum(abs(a[k] - b[k]) for k in SPS)
allc = ab(collections.Counter(lab)); P(f'\n=== Zymo 16S rep {REP}, {N} reads, NO partner chains; K={K}; all-reads vs certificate {l1(allc, TRUTH):.1f} ===')
for D in DS:
    for T in TS:
        ix = faiss.IndexHNSWFlat(64, 16, faiss.METRIC_INNER_PRODUCT); ix.hnsw.efConstruction = 100; ix.hnsw.efSearch = 128; rid = []; chosen = np.zeros(N, bool); assign = {}; t0 = time.perf_counter()
        for b in range(0, N, BLK):
            blk = list(range(b, min(N, b + BLK))); cat = [i for i in blk if len(EM[i])]
            dec = {}
            if ix.ntotal and cat:
                Eb = np.concatenate([EM[i] for i in cat]); Dd, Ii = ix.search(Eb, K); off = np.r_[0, np.cumsum([len(EM[i]) for i in cat])]; ridA = np.array(rid)
                for j, i in enumerate(cat):
                    d = Dd[off[j]:off[j + 1]]; ii = Ii[off[j]:off[j + 1]]; cnt = ((d >= T) & (ii >= 0)).sum(1); dec[i] = float(np.median(cnt))
                    if dec[i] >= D:
                        m = (d >= T) & (ii >= 0); v = collections.Counter(lab[ridA[ii[m]]]); assign[i] = v.most_common(1)[0][0] if v else None
            for i in blk:
                if i in dec and dec[i] >= D: continue
                chosen[i] = True
                if len(EM[i]): ix.add(EM[i]); rid += [i] * len(EM[i])
        tf = time.perf_counter() - t0
        kept = collections.Counter(lab[chosen]); corr = collections.Counter(kept); wrong = 0
        for i, s in assign.items():
            if s: corr[s] += 1; wrong += s != lab[i]
        ka, ca = ab(kept), ab(corr); sk = tot_s * (1 - sum(NS[i] for i in np.where(chosen)[0]) / sum(NS))
        P(f'-- D={D} T={T}: kept {int(chosen.sum())} reads ({100 * chosen.mean():.1f}%); skipped {100 * (1 - chosen.mean()):.1f}% reads; time {tf:.0f} s ({tf / N:.3f} s/read, search+index only)')
        P(f'   abundance error vs all-reads: kept-only {l1(ka, allc):.1f}, corrected {l1(ca, allc):.1f}; vs certificate: kept-only {l1(ka, TRUTH):.1f}, corrected {l1(ca, TRUTH):.1f}; wrong species on skipped {wrong} of {len(assign)}; basecalling avoided fast {sk / 0.84:.0f} s, hac {sk / 0.0555:.0f} s')
P('NOPARTNEREND')
