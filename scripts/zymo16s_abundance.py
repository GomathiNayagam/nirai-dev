"""Amplicon test: Zymo DNA standard (SQK-MAB114.24, barcode04 = rep1), reads in arrival order. Signal-only Nirai pass (HNSW seeder, triage at several D), then species abundance from
(a) all reads, (b) kept reads only, (c) kept reads + skipped reads assigned to the species of their overlap partners (kept reads are basecalled, so their species is known).
Species labels = hac calls mapped to the Zymo 16S references (zymo16s/map/rep1.hits.tsv). Truth = Zymo D6305 datasheet, 16S-only composition."""
import os, sys, time, collections, numpy as np, torch, pod5
sys.path.insert(0, os.path.expanduser('~/rawsamble_work/pylibs')); sys.path.insert(0, os.path.expanduser('~/nirai')); import faiss
import nirai.seeder as SD
from nirai.triage import triage
torch.set_num_threads(4); faiss.omp_set_num_threads(4)
Z = os.path.expanduser('~/rawsamble_work/zymo16s/'); N = int(os.environ.get('N', 30000)); DS = [int(x) for x in os.environ.get('DS', '5,10,20,50').split(',')]
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_zymo16s_abundance.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
TRUTH = {'Pseudomonas_aeruginosa': 4.2, 'Escherichia_coli': 10.1, 'Salmonella_enterica': 10.4, 'Lactobacillus_fermentum': 18.4, 'Enterococcus_faecalis': 9.9, 'Staphylococcus_aureus': 15.5, 'Listeria_monocytogenes': 14.1, 'Bacillus_subtilis': 17.4}
sp = {}
for l in open(Z + 'map/rep' + os.environ.get('REP', '1') + '.hits.tsv'): a = l.split('\t'); sp[a[0]] = a[1]
items = []
for f in sorted(os.listdir(Z + 'pod5')):
    with pod5.Reader(Z + 'pod5/' + f) as rd:
        for r in rd.reads():
            i = str(r.read_id)
            if i in sp: items.append((int(r.start_sample), f, i))
items.sort(); items = items[:N]; names = [i for _, _, i in items]; N = len(names)
byfile = collections.defaultdict(list)
for _, f, i in items: byfile[f].append(i)
P(f'\n=== Zymo 16S, barcode (rep {os.environ.get("REP", "1")}), first {N} labelled reads in arrival order, D in {DS}, crowd filter {os.environ.get("CROWD", "1")}, K {SD.K}, RANK {SD.RANK} ===')
SD.K = int(os.environ.get('KK', 10)); SD.RANK = int(os.environ.get('RR', 3)); CROWD = os.environ.get('CROWD', '1') == '1'; sd = SD.Seeder(threads=4, run_once=True, hnsw_ef=128, crowd=CROWD); ix = faiss.IndexHNSWFlat(64, 16, faiss.METRIC_INNER_PRODUCT); ix.hnsw.efConstruction = 100; ix.hnsw.efSearch = 128; sd._faiss = ix
raw = {}; recs = {}
for f, ids in byfile.items():
    with pod5.Reader(Z + 'pod5/' + f) as rd:
        for r in rd.reads(selection=ids): raw[str(r.read_id)] = r.signal.astype(np.float32)
T0 = time.perf_counter()
for b in range(0, N, 400):
    nm = names[b:b + 400]; recs.update(sd.add_reads(nm, [raw[n] for n in nm]))
    if (b // 400) % 20 == 0: P(f'  {b + len(nm)}/{N}')
P(f'front end (encoder+search+index, K={SD.K}) {time.perf_counter() - T0:.0f} s for {N} reads = {(time.perf_counter() - T0) / N:.3f} s/read'); tot_s = sum(len(raw[n]) for n in names) / 1e6; P(f'total {tot_s:.0f} M samples -> Dorado fast {tot_s / 0.84:.0f} s, hac {tot_s / 0.0555:.0f} s on 4 cores')
ql = np.array([sd.qlen[n] for n in names], float); lab = np.array([sp[n] for n in names]); SPS = list(TRUTH)
def ab(mask_or_counts):
    c = mask_or_counts; t = sum(c.values()); return {k: 100 * c.get(k, 0) / t for k in SPS}
def l1(a, ref): return sum(abs(a[k] - ref[k]) for k in SPS)
allc = ab(collections.Counter(lab)); P(f'all reads: {N} reads; L1 vs certificate {l1(allc, TRUTH):.1f}'); P('species        certificate  all-reads')
for k in SPS: P(f'  {k:<26}{TRUTH[k]:>6.1f}{allc[k]:>9.1f}')
idx = {n: i for i, n in enumerate(names)}
for D in DS:
    ch = triage(names, sd.qlen, recs, D=D, length_correct=False); kept = collections.Counter(lab[ch]); ka = ab(kept)
    corr = collections.Counter(kept)
    for i in np.where(~ch)[0]:
        votes = collections.Counter(lab[idx[t]] for (t, a, b) in recs[names[i]] if ch[idx[t]])
        if votes: corr[votes.most_common(1)[0][0]] += 1
    ca = ab(corr); wrong = sum(1 for i in np.where(~ch)[0] if (lambda v: bool(v) and v.most_common(1)[0][0] != lab[i])(collections.Counter(lab[idx[t]] for (t, a, b) in recs[names[i]] if ch[idx[t]])))
    nov = sum(1 for i in np.where(~ch)[0] if not any(ch[idx[t]] for (t, a, b) in recs[names[i]]))
    P(f'\n-- D={D}: kept {int(ch.sum())} reads ({100 * ch.mean():.1f}%), {100 * ql[ch].sum() / ql.sum():.1f}% of bases (skipped {100 * (1 - ql[ch].sum() / ql.sum()):.1f}%)')
    P(f'   abundance error (sum of |diff|, points): kept-only vs all-reads {l1(ka, allc):.1f}; corrected vs all-reads {l1(ca, allc):.1f}; kept-only vs certificate {l1(ka, TRUTH):.1f}; corrected vs certificate {l1(ca, TRUTH):.1f}; all-reads vs certificate {l1(allc, TRUTH):.1f}')
    sk = tot_s * (1 - ql[ch].sum() / ql.sum()); P(f'   basecalling avoided: fast {sk / 0.84:.0f} s, hac {sk / 0.0555:.0f} s')
    P(f'   skipped reads: species assigned from partners wrong for {wrong}; no kept partner found for {nov} of {int((~ch).sum())}')
    P('   species                   certificate all-reads kept-only corrected'); [P(f'   {k:<26}{TRUTH[k]:>8.1f}{allc[k]:>10.1f}{ka[k]:>10.1f}{ca[k]:>10.1f}') for k in SPS]
P('ZYMOEND')
