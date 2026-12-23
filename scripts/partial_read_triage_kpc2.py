"""Stage B/C of the partial-read triage test (idea 1): instead of basecalling a whole read when it has under-covered windows, basecall only the under-covered stretches (plus padding).
Uses the seeder overlaps WITH target spans (kpc2_overlaps_with_target.py). Sequential and causal. For read i: windows of 1000 bases; window depth = number of earlier reads that overlap the window AND whose overlapping stretch was itself basecalled (>= 80% of the mapped target stretch inside the target's basecalled mask); a window is needed when (D - depth)/D >= tau (tau 0.25).
mode 'read': the current rule (whole read when mean deficit >= tau, else nothing). mode 'window': needed windows + PAD bases each side, merged when closer than MERGE bases; reads shorter than 1000 bases are always basecalled whole.
Then the stretches are cut out of the existing hac basecalls (proportional position; real Dorado on trimmed signal would add edge errors, so this is OPTIMISTIC) and scored with the KPC2 truth variants against first-come and random reads of the same bases.
usage: partial_read_triage_kpc2.py [D ...]   env PAD (default 500), MERGE (default 1000), SIMONLY=1 (only count bases, no variant scoring), NEEDK=k (window needed when depth < k instead of the deficit rule) -> results/nirai_partial_read_triage_kpc2.txt"""
import os, sys, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)).rsplit('/scripts', 1)[0])
import var_eval_lib as V
from nirai.triage import read_paf
PD = os.path.expanduser('~/rawsamble_work/kpc2_pool/'); DS = [int(x) for x in sys.argv[1:]] or [5, 10]; PAD = int(os.environ.get('PAD', 500)); MERGE = int(os.environ.get('MERGE', 1000)); TAU = 0.25; EPB = 1.1; BIN = 100; WIN = 1000
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_partial_read_triage_kpc2.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
names, qlen, _ = read_paf(PD + 'online.paf'); R = pickle.load(open(PD + 'moves/kpc2_overlaps_target.pkl', 'rb')); N = len(names); idx = {n: i for i, n in enumerate(names)}
fq = {}
with open(PD + 'pooled.fastq') as f:
    rec = []
    for l in f:
        rec.append(l)
        if len(rec) == 4: fq[rec[0][1:].split()[0]] = rec[1].strip() + '\n' + rec[3].strip(); rec = []
WASTE = [0, 0]
def simulate(D, mode):
    """-> list of (read index, start base, end base) basecalled stretches in basecall-length units of the read (qlen units / 1.1 = bases)"""
    mask = {}; segs = []; bases = 0.0
    for i, r in enumerate(names):
        L = qlen[r]; nb = L / EPB; nbin = max(1, -(-L // BIN)); m = np.zeros(nbin, bool)
        if nb < 1000: m[:] = True
        else:
            nW = max(1, -(-L // int(WIN * EPB))); dep = np.zeros(nW, int); W = WIN * EPB
            for t in {x[0] for x in R[r]}:
                cov = np.zeros(nW, bool)
                for (_, qs, qe, ts, te) in [x for x in R[r] if x[0] == t]:
                    mt = mask.get(t)
                    if mt is None or qe <= qs: continue
                    for w in range(int(qs // W), min(nW, int(-(-qe // W)))):
                        a, b = max(w * W, qs), min((w + 1) * W, qe)
                        if b <= a: continue
                        ta, tb = ts + (a - qs) * (te - ts) / (qe - qs), ts + (b - qs) * (te - ts) / (qe - qs); ba, bb = int(ta // BIN), max(int(ta // BIN) + 1, int(-(-tb // BIN)))
                        seg = mt[ba:bb]
                        if len(seg) and seg.mean() >= 0.8: cov[w] = True
                dep += cov
            need = np.maximum(0, D - dep) / D >= TAU
            if mode == 'window' and os.environ.get('NEEDK'): need = dep < int(os.environ['NEEDK'])   # stricter window rule: needed only when fewer than K covering reads
            if mode == 'read':
                if np.maximum(0, D - dep).mean() / D >= TAU: m[:] = True; WASTE[0] += int((~need).sum()); WASTE[1] += len(need)
            else:
                for w in np.flatnonzero(need): m[int(max(0, w * W - PAD * EPB) // BIN): int(min(L, (w + 1) * W + PAD * EPB) // BIN) + 1] = True
                gap = int(MERGE * EPB // BIN); on = np.flatnonzero(m)
                for a, b in zip(on[:-1], on[1:]):
                    if 1 < b - a <= gap: m[a:b] = True
        mask[r] = m; on = np.flatnonzero(m)
        if len(on):
            br = np.flatnonzero(np.diff(on) > 1); starts = np.r_[on[0], on[br + 1]]; ends = np.r_[on[br], on[-1]] + 1
            for a, b in zip(starts, ends): segs.append((i, a * BIN / L, min(L, b * BIN) / L)); bases += (min(L, b * BIN) - a * BIN) / EPB
    return segs, bases
keep = [i for i, n in enumerate(names) if n in fq]; real = np.array([len(fq[names[i]].split('\n')[0]) for i in keep]); tot = real.sum(); P(f'\n=== partial-read triage KPC2: {N} reads, {tot/1e6:.0f} Mb, PAD {PAD}, MERGE {MERGE}, tau {TAU} ===')
def write_fq(path, pieces):
    with open(path, 'w') as o:
        for k, (i, fa, fb) in enumerate(pieces):
            if names[i] not in fq: continue
            s, q = fq[names[i]].split('\n'); a, b = int(fa * len(s)), int(fb * len(s))
            if b - a >= 200: o.write(f'@{names[i]}_{k}\n{s[a:b]}\n+\n{q[a:b]}\n')
def score(pieces, tag):
    d = PD + 'ds/partial_' + tag; os.makedirs(d, exist_ok=True); write_fq(d + '/reads.fastq', pieces); r = V.score(d + '/reads.fastq', d, threads=16)
    r['Mb'] = sum(len(fq[names[i]].split('\n')[0]) * (fb - fa) for i, fa, fb in pieces if names[i] in fq) / 1e6; return r
def line(label, r): P(f"{label:<34}{r['Mb']:6.0f} Mb  depth {r['mean_depth']:5.1f}x | SNP F1 {r['SNP']['F1']:6.2f} | indel P {r['indel']['P']:6.2f} R {r['indel']['R']:6.2f} F1 {r['indel']['F1']:6.2f}")
rng = np.random.default_rng(1)
for D in DS:
    out = {}
    for mode in ('read', 'window'):
        segs, b = simulate(D, mode); b_real = sum(len(fq[names[i]].split('\n')[0]) * (fb - fa) for i, fa, fb in segs if names[i] in fq); out[mode] = (segs, b_real)
        if mode == 'read' and WASTE[1]: P(f'   inside whole-read-chosen reads (D={D}): {100*WASTE[0]/WASTE[1]:.1f}% of 1-kb windows were already at depth (deficit < tau) = bases that stretch-level skipping could still save'); WASTE[:] = [0, 0]
        P(f'-- D={D} mode {mode}: {len(segs)} stretches, {b_real/1e6:.0f} Mb basecalled = {100*b_real/tot:.1f}% of all bases (saving {100*(1-b_real/tot):.1f}%)')
    segs_w, bw = out['window']; segs_r, br = out['read']
    if os.environ.get('SIMONLY'): continue
    line('  whole-read triage', score(segs_r, f'D{D}_read')); line('  window-level triage', score(segs_w, f'D{D}_window'))
    # first-come reads of the same bases as the window-level result
    cs = np.cumsum(real); k = int(np.searchsorted(cs, bw)) + 1; fc = [(keep[j], 0.0, 1.0) for j in range(k)]; line('  first-come, same bases as window', score(fc, f'D{D}_fc'))
    rr = [score([(keep[j], 0.0, 1.0) for j in np.random.default_rng(s).permutation(len(keep))[: int(np.searchsorted(np.cumsum(real[np.random.default_rng(s).permutation(len(keep))]), bw)) + 1]], f'D{D}_r{s}') for s in range(2)]
    P(f"{'  random reads, same bases (mean 2)':<34}{np.mean([x['Mb'] for x in rr]):6.0f} Mb  depth {np.mean([x['mean_depth'] for x in rr]):5.1f}x | SNP F1 {np.mean([x['SNP']['F1'] for x in rr]):6.2f} | indel F1 {np.mean([x['indel']['F1'] for x in rr]):6.2f}")
P('PARTIAL_DONE')
