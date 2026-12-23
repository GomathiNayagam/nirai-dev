"""Deep-run cost test (KPC2 pooled, 31,222 reads, 44.6x): front-end time of the Nirai overlap pass with HNSW (M=16, efConstruction=100, efSearch=128), 4 cores,
arm A = every read indexed; arms B5/B10 = only reads that triage chose (D=5 / D=10, decisions taken from arm A) are added to the bank; then triage is run again on the arm's own overlaps to check the decisions.
Dorado costs per sample (4 cores, steady state, measured on strep reads): fast 0.84 M samples/s, hac 0.0555 M samples/s."""
import os, sys, time, pickle, numpy as np, torch, pod5
sys.path.insert(0, os.path.expanduser('~/rawsamble_work/pylibs')); sys.path.insert(0, os.path.expanduser('~/nirai')); import faiss
import nirai.seeder as SD
from nirai.triage import read_paf, triage
torch.set_num_threads(4); faiss.omp_set_num_threads(4)
R0 = os.path.expanduser('~/rawsamble_work/'); PD = R0 + 'kpc2_pool/'; N = int(os.environ.get('N', 0))
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_deep_frontend_cost.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
names, qlen0, _ = read_paf(PD + 'online.paf'); names = names[:N] if N else names; N = len(names)
loc = {}
rd = pod5.Reader(PD + 'pooled.pod5')
def sigs(nm): return [r.signal.astype(np.float32) for r in rd.reads(selection=nm)]
def mk():
    sd = SD.Seeder(threads=4, run_once=True, hnsw_ef=128); ix = faiss.IndexHNSWFlat(64, 16, faiss.METRIC_INNER_PRODUCT); ix.hnsw.efConstruction = 100; ix.hnsw.efSearch = 128; sd._faiss = ix; return sd
def run(tag, chosen=None):
    sd = mk(); recs = {}; t_fe = 0.0
    for b in range(0, N, 400):
        nm = names[b:b + 400]; sg = sigs(nm); od = {str(r): i for i, r in enumerate(nm)}
        t = time.perf_counter(); idx = None if chosen is None else [bool(chosen[b + k]) for k in range(len(nm))]
        recs.update(sd.add_reads(nm, sg, index=idx)); t_fe += time.perf_counter() - t
        if (b // 400) % 10 == 0: P(f'  [{tag}] {b + len(nm)}/{N} reads, {t_fe:.0f} s, bank {sd.n} chunks')
    ql = np.array([sd.qlen[n] for n in names], float); P(f'[{tag}] front end {t_fe:.0f} s = {t_fe / N:.3f} s/read; bank {sd.n} chunks'); return sd, recs, t_fe, ql
P(f'\n=== deep-run front-end cost: KPC2 pooled {N} reads, 4 cores ===')
sdA, recsA, tA, ql = run('A all indexed'); tot_samples = ql.sum() * SD.SAMPLES_PER_BASE / 1e6
P(f'total {tot_samples:.0f} M samples -> Dorado fast {tot_samples / 0.84:.0f} s, hac {tot_samples / 0.0555:.0f} s on 4 cores')
res = {'A': tA}
for D in (5, 10):
    chosen = triage(names, sdA.qlen, recsA, D=D, length_correct=False); kb = ql[chosen].sum() / ql.sum(); ks = tot_samples * kb
    P(f'\n-- D={D}: triage (all indexed) chooses {100 * chosen.mean():.1f}% of reads, {100 * kb:.1f}% of bases (saves {100 * (1 - kb):.1f}%)')
    sdB, recsB, tB, _ = run(f'B{D} chosen-only', chosen); c2 = triage(names, sdB.qlen, recsB, D=D, length_correct=False)
    P(f'   chosen-only index: {sdB.n} chunks vs {sdA.n} ({100 * sdB.n / sdA.n:.0f}%); decisions same as arm A for {100 * (c2 == chosen).mean():.2f}% of reads; kept bases {100 * ql[c2].sum() / ql.sum():.1f}%')
    sk = tot_samples - ks
    P(f'   SKIPPED by Nirai: {int((~chosen).sum())} of {N} reads ({100 * (1 - chosen.mean()):.1f}%), {100 * (1 - kb):.1f}% of bases = {sk:.0f} M samples -> basecalling avoided: fast {sk / 0.84:.0f} s, hac {sk / 0.0555:.0f} s (4 cores)')
    for lab, fe in (('all indexed', tA), ('chosen-only', tB)):
        P(f'   {lab}: front end {fe:.0f} s = {100 * fe / (sk / 0.84):.0f}% of the fast time avoided, {100 * fe / (sk / 0.0555):.0f}% of the hac time avoided')
        for bn, rate in (('fast', 0.84), ('hac', 0.0555)):
            full = tot_samples / rate; chain = fe + ks / rate
            P(f'   {lab:<12} + Dorado {bn} on kept: {fe:.0f} + {ks / rate:.0f} = {chain:.0f} s vs Dorado {bn} on all {full:.0f} s -> {100 * chain / full:.0f}% (saves {100 * (1 - chain / full):.0f}%)  [gate not included]')
P('DEEPCOSTEND')
