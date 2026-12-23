"""Score idx_*.pkl against true alignments (same-strand overlaps, coverage) and KPC2 variant truth; random subsets with the same bases give the noise level."""
import os, sys, pickle, collections, numpy as np
R = os.path.expanduser('~/thusumbu_repo/scripts'); sys.path.insert(0, R); import var_eval_lib as V
PD = os.path.expanduser('~/rawsamble_work/kpc2_pool/'); W = os.path.dirname(os.path.abspath(__file__)) + '/'; G = 5399985
tags = sys.argv[1].split(','); novar = len(sys.argv) > 2; X = {t: pickle.load(open(W + f'idx_{t}.pkl', 'rb')) for t in tags}; names = X[tags[0]]['names']; T = {}
for l in open(PD + 'truth_bc.paf'):
    c = l.split('\t')
    if c[5] == 'chromosome' and c[0] not in T: T[c[0]] = (c[4] == '+', int(c[7]), int(c[8]))
idx = {n: i for i, n in enumerate(names)}; s = np.array([T[n][0] if n in T else False for n in names]); a = np.array([T[n][1] if n in T else -1 for n in names]); b = np.array([T[n][2] if n in T else -1 for n in names]); m = a >= 0
P = lambda *x: print(*x, flush=True)
P(f'{len(names)} reads, {m.sum()} with a chromosome alignment; truth = same-strand reference overlap >= 500 bases with a read of an earlier block')
bins = ((0, 1000), (1000, 2000), (2000, 5000), (5000, 10**9)); true = {}; tl = np.zeros(4, int)
for i in np.flatnonzero(m):
    e = i // 100 * 100; ov = np.minimum(b[:e], b[i]) - np.maximum(a[:e], a[i]); true[i] = set(np.flatnonzero(m[:e] & (s[:e] == s[i]) & (ov >= 500)))
binof = {i: next(k for k, (lo, hi) in enumerate(bins) if lo <= b[i] - a[i] < hi) for i in true}
for i, t in true.items(): tl[binof[i]] += len(t)
for t in tags:
    hit = np.zeros(4, int); rep = ok = 0
    for i in true:
        g = {idx[x[0]] for x in X[t]['recs'][names[i]]}; g = {j for j in g if m[j]}; hit[binof[i]] += len(g & true[i]); rep += len(g)
        ok += sum(1 for j in g if s[j] == s[i] and min(b[i], b[j]) > max(a[i], a[j]))
    P(f'{t:<12} reported {rep}, true {100*ok/max(rep,1):.1f}%; found of all true overlaps {100*hit.sum()/tl.sum():.1f}% (query <1 kb/1-2/2-5/5+: ' + '/'.join(f'{100*h/max(q,1):.1f}' for h, q in zip(hit, tl)) + f'); same decision as {tags[0]} {100*(X[t]["ch"]==X[tags[0]]["ch"]).mean():.1f}%')
if novar: sys.exit()
fq = {}
with open(PD + 'pooled.fastq') as f:
    while True:
        r = [f.readline() for _ in range(4)]
        if not r[0]: break
        fq[r[0][1:].split()[0]] = ''.join(r)
have = np.array([n in fq for n in names]); L = np.array([len(fq[n].split('\n')[1]) if n in fq else 0 for n in names])
def go(lab, sel):
    d = W + 'var/' + lab; os.makedirs(d, exist_ok=True)
    with open(d + '/reads.fastq', 'w') as o: o.writelines(fq[names[i]] for i in sel)
    r = V.score(d + '/reads.fastq', d, threads=12)
    for f in ('pu.bcf', 'a.bam', 'a.bam.bai', 'reads.fastq'): os.path.exists(d + '/' + f) and os.remove(d + '/' + f)
    cov = np.zeros(G + 1, int); q = [i for i in sel if m[i]]; np.add.at(cov, a[q], 1); np.add.at(cov, b[q], -1); cov = np.cumsum(cov)[:G]
    P(f'{lab:<12} {L[sel].sum()/1e6:6.1f} Mb  {r["mean_depth"]:5.1f}x  >=10x {100*(cov>=10).mean():5.1f}%  SNP F1 {r["SNP"]["F1"]:6.2f}  indel F1 {r["indel"]["F1"]:6.2f}')
go('all', np.flatnonzero(have))
for t in tags: go(t, np.flatnonzero(have & X[t]['ch']))
rng = np.random.default_rng(1); base = L[have & X[tags[0]]['ch']].sum()
for k in range(3): o = rng.permutation(np.flatnonzero(have)); go(f'random{k+1}', np.sort(o[:np.searchsorted(np.cumsum(L[o]), base) + 1]))
