"""Option 1 and 2 test (cheap basecaller + depth): does the FAST model on the seeder-chosen reads match hac variant quality?  KPC2 44x pooled, capped v4 setting (score >= 1.0, crowd ON), D=5 and 10.
Calls: hac = public NanoVarBench-style calls in kpc2_pool/pooled.fastq; fast = our Dorado fast v5.2.0 calls (kpc2_pool/moves/kpc2.fastq); reads present in both (31,222).
Arms per D: hac on chosen reads; fast on chosen reads; TIERED = hac for chosen reads whose depth shortfall is high (deficit >= TIER, i.e. thin regions), fast for the other chosen reads; first-come fast and hac at the same number of reads.
Reference rows: all reads hac, all reads fast.  Scores: SNP / indel F1 (var_eval_lib, KPC2 truth).  usage: kpc2_fast_vs_hac.py [D ...] -> results/nirai_kpc2_fast_vs_hac.txt"""
import os, sys, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)).rsplit('/scripts', 1)[0])
import var_eval_lib as V
from nirai.triage import read_paf, triage, window_depth, EVENTS_PER_BASE
DS = [int(x) for x in sys.argv[1:]] or [5, 10]; TIER = float(os.environ.get('TIER', 0.6)); CH = 2000
R0 = os.path.expanduser('~/rawsamble_work/'); PD = R0 + 'kpc2_pool/'; WD = PD + 'ds/fvh/'; os.makedirs(WD, exist_ok=True)
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_kpc2_fast_vs_hac.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
def readfq(path):
    d = {}
    with open(path) as f:
        rec = []
        for l in f:
            rec.append(l)
            if len(rec) == 4: d[rec[0][1:].split()[0]] = ''.join(rec); rec = []
    return d
names, qlen, recs0 = read_paf(PD + 'online.paf'); N = len(names)
D0 = pickle.load(open(PD + 'moves/kpc2_v4_pairs_s500.pkl', 'rb')); PAIRS, siglen = D0['PAIRS'], D0['siglen']; Fon = np.array(PAIRS[True]); F = Fon[Fon[:, 3] >= 1.0]
recs = {r: [] for r in names}
for i, j, n, S, lo, hi, n85 in F:
    i, j = int(i), int(j); r = names[i]; f = qlen[r] / siglen[i]; recs[r].append((names[j], int(max(0, lo - CH // 2) * f), int(min(siglen[i], hi + CH // 2) * f)))
hac = readfq(PD + 'pooled.fastq'); fast = readfq(PD + 'moves/kpc2.fastq'); ok = np.array([n in hac and n in fast for n in names]); P(f'\n=== fast vs hac on chosen reads: {N} reads in order, {int(ok.sum())} with both calls; tier threshold deficit >= {TIER} ===')
def deficits(D, tau=0.25, window=1000, min_bases=1000):
    idx_of = {r: i for i, r in enumerate(names)}; chosen = np.zeros(N, bool); dfc = np.zeros(N)
    for i, r in enumerate(names):
        if qlen[r] / EVENTS_PER_BASE < min_bases: chosen[i] = True; dfc[i] = 1.0; continue
        e = window_depth(qlen[r], recs[r], chosen, idx_of, window); dfc[i] = np.maximum(0, D - e).mean() / D
        if dfc[i] >= tau: chosen[i] = True
    return chosen, dfc
def score(sel, src, tag):
    d = WD + tag; os.makedirs(d, exist_ok=True); n = 0
    with open(d + '/reads.fastq', 'w') as o:
        for i in sel:
            s = src(i); o.write(s); n += len(s.split('\n')[1])
    r = V.score(d + '/reads.fastq', d, threads=16); r['Mb'] = n / 1e6; return r
def line(label, r): P(f"{label:<34}{r['Mb']:6.0f} Mb depth {r['mean_depth']:5.1f}x | SNP F1 {r['SNP']['F1']:6.2f} | indel P {r['indel']['P']:6.2f} R {r['indel']['R']:6.2f} F1 {r['indel']['F1']:6.2f}")
H = lambda i: hac[names[i]]; Fa = lambda i: fast[names[i]]; allr = np.flatnonzero(ok)
line('ALL reads, hac', score(allr, H, 'all_hac')); line('ALL reads, fast', score(allr, Fa, 'all_fast'))
for D in DS:
    ch, dfc = deficits(D); assert (ch == triage(names, qlen, recs, D, length_correct=False)).all(); sel = np.flatnonzero(ch & ok); hi = set(np.flatnonzero(ch & ok & (dfc >= TIER)).tolist())
    P(f'-- D={D}: chosen {len(sel)} reads ({100*len(sel)/ok.sum():.1f}% of reads); tier-hac reads {len(hi)} ({100*len(hi)/len(sel):.1f}% of chosen)')
    line('  chosen, hac', score(sel, H, f'D{D}_hac')); line('  chosen, fast', score(sel, Fa, f'D{D}_fast'))
    line('  chosen, tiered (hac thin / fast)', score(sel, lambda i: H(i) if i in hi else Fa(i), f'D{D}_tier'))
    fc = allr[:len(sel)]; line('  first-come same reads, hac', score(fc, H, f'D{D}_fc_hac')); line('  first-come same reads, fast', score(fc, Fa, f'D{D}_fc_fast'))
P('FVH_DONE')
