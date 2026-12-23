"""How much does approximate search (faiss HNSW) differ from exact search for the seeder? Embeds the pooled KPC2 stream once with the release Seeder (run_once, cached), then takes queries from the last reads of the stream against ALL earlier windows (largest bank = worst case) and compares exact top-K (IndexFlatIP) with HNSW at several efSearch.
Reports, per setting: queries/s, share of queries whose top-3 list is identical, and recall of the 'useful' neighbours (exact rank<3 with sim>=0.70) -- those are the only ones the seeder uses. -> results/nirai_approx_search_agreement_kpc2.txt"""
import os, sys, time, numpy as np, pod5, torch
sys.path.insert(0, os.path.expanduser('~/nirai')); sys.path.append(os.path.expanduser('~/rawsamble_work/pylibs')); import faiss
from nirai.seeder import Seeder
from nirai.triage import read_paf
torch.set_num_threads(16); faiss.omp_set_num_threads(16); PD = os.path.expanduser('~/rawsamble_work/kpc2_pool/'); C = PD + 'moves/emb_runonce.npz'
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_approx_search_agreement_kpc2.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
names, qlen, _ = read_paf(PD + 'online.paf')
if not os.path.exists(C):
    sig = {}
    with pod5.Reader(PD + 'pooled.pod5') as rd:
        for rec in rd.reads(selection=names): sig[str(rec.read_id)] = rec.signal.astype(np.float16)
    s = Seeder(run_once=True, threads=16); Es, R = [], []; t0 = time.time()
    for i, n in enumerate(names):
        if n not in sig: continue
        E, cs = s._embed(sig[n].astype(np.float32)); Es.append(E); R += [i] * len(E)
        if i % 5000 == 0: print('embed', i, time.time() - t0, flush=True)
    np.savez(C, E=np.concatenate(Es), rid=np.array(R, np.int32))
Z = np.load(C); E, rid = Z['E'], Z['rid']; N = len(names); cut = int(0.9 * N); nb = int((rid < cut).sum())
P(f'\n=== approx search agreement: {len(E)} windows, bank = windows of reads < {cut} ({nb} vectors), queries = 20,000 windows of the last 10% of reads ===')
rng = np.random.default_rng(0); qi = rng.choice(np.flatnonzero(rid >= cut), 20000, replace=False); Q = np.ascontiguousarray(E[qi]); B = np.ascontiguousarray(E[:nb])
ex = faiss.IndexFlatIP(64); ex.add(B); t = time.time(); De, Ie = ex.search(Q, 10); te = time.time() - t; P(f'exact: {20000/te:.0f} queries/s')
use = (De[:, :3] >= 0.70)   # useful neighbours: exact rank<3 and sim>=0.70
P(f'queries with at least one useful neighbour: {100*use.any(1).mean():.1f}%; useful neighbour slots: {use.sum()}')
for M, efc in [(32, 200)]:
    t = time.time(); h = faiss.IndexHNSWFlat(64, M, faiss.METRIC_INNER_PRODUCT); h.hnsw.efConstruction = efc; h.add(B); P(f'HNSW M={M} efConstruction={efc}: build {time.time()-t:.0f} s')
    for ef in (32, 64, 128, 256, 512):
        h.hnsw.efSearch = ef; t = time.time(); Da, Ia = h.search(Q, 10); ta = time.time() - t
        same3 = (np.sort(Ia[:, :3], 1) == np.sort(Ie[:, :3], 1)).all(1).mean(); top1 = (Ia[:, 0] == Ie[:, 0]).mean()
        found = np.array([np.isin(Ie[q, :3][use[q]], Ia[q, :3]).sum() for q in range(len(Q))]).sum() / use.sum()
        # gap (crowd filter) uses the 10th neighbour similarity: compare it too
        gap_err = np.abs((Da[:, 0] - Da[:, 9]) - (De[:, 0] - De[:, 9])).mean()
        P(f'  efSearch {ef:>3}: {20000/ta:7.0f} q/s ({te/ta:.1f}x exact) | top-1 same {100*top1:.2f}% | top-3 list same {100*same3:.2f}% | useful neighbours found {100*found:.2f}% | mean |gap error| {gap_err:.4f}')
P('APPROX_AGREE_DONE')
