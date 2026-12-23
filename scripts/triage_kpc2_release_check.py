"""Check run of the RELEASE seeder with the new setting (run_once=True, one exact faiss search per 400-read block, S>=1.0, crowd ON, 40-match cap) on the pooled KPC2 stream, then the same triage + variant scoring as triage_seeder_kpc2_payoff_v4.py.
Reference (same data, older code path, run-once, per-read search): D=5 saves 48.8%, indel F1 90.12; D=10 saves 29.8%, indel F1 92.16; first-come 88.54 / 91.25.   usage: triage_kpc2_release_check.py [D ...] -> results/nirai_triage_kpc2_release_check.txt (HNSW_EF=n env: _hnswn)"""
import os, sys, time, pickle, numpy as np, pod5, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)).rsplit('/scripts', 1)[0]); sys.path.insert(0, os.path.expanduser('~/nirai')); sys.path.append(os.path.expanduser('~/rawsamble_work/pylibs'))
import var_eval_lib as V
from nirai.triage import read_paf, triage
from nirai.seeder import Seeder
EF = int(os.environ.get('HNSW_EF', 0)) or None; TAG = (f'_hnsw{EF}' if EF else '') + os.environ.get('TAGX', ''); DS = [int(x) for x in sys.argv[1:]] or [5, 10]; R0 = os.path.expanduser('~/rawsamble_work/'); PD = R0 + 'kpc2_pool/'; torch.set_num_threads(16)
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_triage_kpc2_release_check.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
names, qlen, recs0 = read_paf(PD + 'online.paf'); N = len(names); CACHE = PD + 'moves/kpc2_release_check_recs' + TAG + '.pkl'
if not os.path.exists(CACHE):
    sig = {}
    with pod5.Reader(PD + 'pooled.pod5') as rd:
        for rec in rd.reads(selection=names): sig[str(rec.read_id)] = rec.signal.astype(np.float16)
    P(f'\n=== release Seeder (run_once=True, batched exact search), KPC2 pooled {N} reads, signals {len(sig)} ==='); s = Seeder(run_once=True, threads=16, hnsw_ef=EF); recs = {}; t0 = time.time()
    for b0 in range(0, N, 400):
        nm = [n for n in names[b0:b0 + 400] if n in sig]; recs.update(s.add_reads(nm, [sig[n].astype(np.float32) for n in nm]))
        if (b0 // 400) % 10 == 0: P(f'  block {b0 // 400}/{N // 400}, {time.time()-t0:.0f} s')
    P(f'seeder time {time.time()-t0:.0f} s, reported overlaps {sum(len(v) for v in recs.values())}')
    out = {}
    for r in names:                      # seeder positions are in base-like units from sample counts: rescale to the real basecalled length
        f = qlen[r] / max(1, s.qlen.get(r, 1)); out[r] = [(t, int(a * f), int(b * f)) for t, a, b in recs.get(r, [])]
    pickle.dump(out, open(CACHE, 'wb'))
ARMS = {'release seeder run_once S>=1.0 crowd ON': pickle.load(open(CACHE, 'rb'))}
fq = {}
with open(PD + 'pooled.fastq') as f:
    rec = []
    for l in f:
        rec.append(l)
        if len(rec) == 4: fq[rec[0][1:].split()[0]] = ''.join(rec); rec = []
keep = [i for i, n in enumerate(names) if n in fq]; real = np.array([len(fq[names[i]].split('\n')[1]) for i in keep]); P(f'{len(keep)} reads with basecalls, {real.sum()/1e6:.0f} Mb')
def score(sel, tag):
    d = PD + 'ds/release_check' + TAG + '_' + tag; os.makedirs(d, exist_ok=True)
    with open(d + '/reads.fastq', 'w') as o: o.writelines(fq[names[keep[i]]] for i in sel)
    r = V.score(d + '/reads.fastq', d, threads=16); r['Mb'] = real[sel].sum() / 1e6; return r
def line(label, r): P(f"{label:<28}{r['Mb']:6.0f} Mb  depth {r['mean_depth']:5.1f}x | SNP F1 {r['SNP']['F1']:6.2f} | indel P {r['indel']['P']:6.2f} R {r['indel']['R']:6.2f} F1 {r['indel']['F1']:6.2f}")
def at_bases(order, b): return order[: int(np.searchsorted(np.cumsum(real[order]), b)) + 1]
rng = np.random.default_rng(1); P('(reference: all reads 271 Mb 44.6x SNP F1 99.97 indel F1 92.41; v2 + 0.85 numbers in nirai_triage_seeder_payoff_kpc2.txt)')
for Dd in DS:
    for ai, (lab, sr) in enumerate(ARMS.items()):
        ch = triage(names, qlen, sr, Dd, length_correct=False); sel = np.array([j for j, i in enumerate(keep) if ch[i]]); b = real[sel].sum(); tag = f'a{ai}D{Dd}'
        P(f'-- {lab}, D={Dd}: chosen {100*ch.mean():.1f}% of reads, saving {100*(1-b/real.sum()):.1f}% of bases')
        line('  seeder', score(sel, tag)); line('  first-come, same bases', score(at_bases(np.arange(len(keep)), b), tag + '_fc'))
        rr = [score(at_bases(rng.permutation(len(keep)), b), f'{tag}_r{k}') for k in range(2)]
        P(f"{'  random, same bases (mean 2)':<28}{np.mean([x['Mb'] for x in rr]):6.0f} Mb  depth {np.mean([x['mean_depth'] for x in rr]):5.1f}x | SNP F1 {np.mean([x['SNP']['F1'] for x in rr]):6.2f} | indel F1 {np.mean([x['indel']['F1'] for x in rr]):6.2f}")
P('KPC2_RELEASE_CHECK_DONE')
