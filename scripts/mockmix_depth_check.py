"""Is the seeder's depth estimate close to the truth?  On the mock mixes (KPC2 + rare S. aureus) every read is aligned to its genome, so the TRUE depth of each window is known.
Truth = same-strand reads (earlier in arrival order) whose aligned extents overlap the window (>=100 bases); same-strand only because the seeder, like Rawsamble, does not find opposite-strand overlaps (true total depth is about 2x that).
For the config under test (score>=1.0, crowd ON, D given) we replay the triage decisions of the seeder; at every read we compute the per-1kb-window depth from (a) the seeder's overlaps and (b) the true overlaps, counting only reads the SEEDER chose (same closed loop as the real rule).
Reports per genome: sum(estimated)/sum(true), median per-read ratio, by true-depth bin and by read length; and decision agreement with an ORACLE triage run on the true overlaps (wasted = seeder chose, oracle skipped; lost = seeder skipped, oracle chose).
usage: mockmix_depth_check.py TAG [D ...] -> results/nirai_mockmix_depth_check.txt"""
import os, sys, pickle, subprocess, numpy as np
sys.path.insert(0, os.path.expanduser('~/thusumbu_repo'))
from nirai.triage import triage, window_depth
TAG = sys.argv[1]; DS = [int(x) for x in sys.argv[2:]] or [5, 10]; R0 = os.path.expanduser('~/rawsamble_work/'); MD = R0 + 'mockmix/'; CH = 2000
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_mockmix_depth_check.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
M = pickle.load(open(MD + f'mix_{TAG}.pkl', 'rb')); names, org, fq = M['names'], M['org'], M['fq']; N = len(names); qlen = {n: len(fq[n].split('\n')[1]) for n in names}; isS = np.array([org[n] == 'S' for n in names]); idx = {n: i for i, n in enumerate(names)}
Dd = pickle.load(open(MD + f'pairs_{TAG}.pkl', 'rb')); F = np.array(Dd['PAIRS']); siglen = Dd['siglen']
rec_s = {r: [] for r in names}
for k in np.flatnonzero(F[:, 3] >= 1.0):
    i, j, n, S, lo, hi, n85 = F[k]; i, j = int(i), int(j); f = qlen[names[i]] / siglen[i]; rec_s[names[i]].append((names[j], int(max(0, lo - CH // 2) * f), int(min(siglen[i], hi + CH // 2) * f)))
# alignments of every read to its own genome
both = MD + 'both.fa'
if not os.path.exists(both):
    with open(both, 'w') as o:
        for pre, path in (('K_', R0 + 'kpc2_truth/KPC2__202310/reference.fna'), ('S_', MD + 'saur_asm/assembly.fasta')):
            for l in open(path): o.write(('>' + pre + l[1:]) if l[0] == '>' else l)
fa = MD + f'mapme_{TAG}.fastq'
with open(fa, 'w') as o: o.writelines(fq[n] for n in names)
p = subprocess.Popen(['minimap2', '-x', 'map-ont', '-t', '8', '--secondary=no', both, fa], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True); best = {}
for l in p.stdout:
    f = l.split('\t'); n = f[0]; al = int(f[3]) - int(f[2])
    if int(f[11]) >= 10 and (n not in best or al > best[n][0]): best[n] = (al, f[5], f[4], int(f[2]), int(f[3]), int(f[7]), int(f[8]))
p.wait(); mapped = np.array([n in best for n in names]); P(f'\n=== depth check {TAG}: {N} reads, {int(mapped.sum())} aligned to their genome ({int((mapped&isS).sum())} S. aureus) ===')
grp = collections = None
by = {}
for i, n in enumerate(names):
    if n in best: by.setdefault((best[n][1], best[n][2]), []).append(i)
rec_o = {r: [] for r in names}
for (ctg, st), ids in by.items():
    ids = np.array(ids); A = np.array([best[names[i]][5] for i in ids]); B = np.array([best[names[i]][6] for i in ids])
    for a_, i in enumerate(ids):
        m = (ids < i) & (A < B[a_] - 100) & (B > A[a_] + 100)
        _, _, _, qs, qe, ts, te = best[names[i]]
        for jj in np.flatnonzero(m):
            lo = max(A[a_], A[jj]); hi = min(B[a_], B[jj])
            q0, q1 = (qs + lo - ts, qs + hi - ts) if st == '+' else (qe - (hi - ts), qe - (lo - ts))
            if q1 - q0 >= 100: rec_o[names[i]].append((names[ids[jj]], int(max(0, q0)), int(min(qlen[names[i]], q1))))
real = np.array([qlen[n] for n in names])
for Dx in DS:
    ch = triage(names, qlen, rec_s, Dx, length_correct=False); orc = triage(names, qlen, rec_o, Dx, length_correct=False)
    P(f'-- D={Dx}: seeder chose {100*ch.mean():.1f}% of reads / oracle (true overlaps) {100*orc.mean():.1f}%')
    est_s = []; tru_s = []; gen = []; ln = []
    for i, n in enumerate(names):
        if not mapped[i] or real[i] < 1100: continue
        e = window_depth(qlen[n], rec_s[n], ch, idx, 1000).mean(); t = window_depth(qlen[n], rec_o[n], ch, idx, 1000).mean(); est_s.append(e); tru_s.append(t); gen.append(isS[i]); ln.append(real[i])
    est_s, tru_s, gen, ln = map(np.array, (est_s, tru_s, gen, ln))
    for gname, gm in (('KPC2', ~gen), ('S. aureus', gen)):
        m = gm & (tru_s > 0)
        if m.sum() < 30: continue
        P(f'  {gname}: reads {int(gm.sum())}; all: sum(est)/sum(true same-strand depth) {est_s[gm].sum()/max(1e-9,tru_s[gm].sum()):.2f}; median per-read ratio (true>0) {np.median(est_s[m]/tru_s[m]):.2f}; Spearman {__import__("scipy.stats").stats.spearmanr(est_s[gm], tru_s[gm])[0]:.2f}')
        bins = [(0, 1), (1, 3), (3, 6), (6, 12), (12, 1e9)]
        P('    by true depth bin (same-strand, chosen reads): ' + ' | '.join(f'{lo}-{hi if hi<1e9 else "+"}: est/true {est_s[gm&(tru_s>=lo)&(tru_s<hi)].sum()/max(1e-9,tru_s[gm&(tru_s>=lo)&(tru_s<hi)].sum()):.2f} (n {int((gm&(tru_s>=lo)&(tru_s<hi)).sum())})' for lo, hi in bins if (gm & (tru_s >= lo) & (tru_s < hi)).sum() >= 20))
        lb = [(1100, 2000), (2000, 4000), (4000, 8000), (8000, 10 ** 9)]
        P('    by read length (bases): ' + ' | '.join(f'{lo}-{hi if hi<1e9 else "+"}: est/true {est_s[gm&(ln>=lo)&(ln<hi)].sum()/max(1e-9,tru_s[gm&(ln>=lo)&(ln<hi)].sum()):.2f}' for lo, hi in lb if (gm & (ln >= lo) & (ln < hi)).sum() >= 20))
        sel = gm[:0]
    for gname, gm in (('KPC2', ~isS), ('S. aureus', isS)):
        m = gm & mapped & (real >= 1100); w = int((m & ch & ~orc).sum()); lo_ = int((m & ~ch & orc).sum()); ag = 100 * np.mean((ch == orc)[m])
        P(f'  decisions vs oracle, {gname} (reads >=1.1 kb): agree {ag:.1f}%, wasted (seeder chose, oracle skipped) {100*w/m.sum():.1f}%, lost (seeder skipped, oracle chose) {100*lo_/m.sum():.1f}%; seeder kept {100*real[m&ch].sum()/real[m].sum():.1f}% of bases, oracle {100*real[m&orc].sum()/real[m].sum():.1f}%')
P('DEPTHCHECK_DONE ' + TAG)
