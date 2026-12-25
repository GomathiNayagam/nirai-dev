"""Released `nirai merge` 0.7.0 on a mix never used to choose anything: K. pneumoniae KPC2 + K. variicola AJ292, one common and one rare, both ways round. Primary = shipped cutoff 0.70; the rest is only for comparison."""
import os, sys, random, subprocess, pysam, numpy as np
R = os.path.expanduser('~/rawsamble_work/'); sys.path.insert(0, os.path.expanduser('~/nirai')); import nirai.merge as M; assert M.MAX_DIV == .7
REF = {'kp': R + 'kpc2_truth/KPC2__202310/mutreference.fna' if 0 else R + 'kpc2_truth/KPC2__202310/reference.fna', 'kv': R + 'pairs_ref/ajvar.fa'}; NRARE = 2500; LP = M.letter_partners
print(subprocess.run(f"fastANI -q {REF['kv']} -r {REF['kp']} -o ani.txt 2>/dev/null; cat ani.txt", shell=True, capture_output=True, text=True).stdout.strip(), flush=True)
def bam(f):
    d = {}
    for r in pysam.AlignmentFile(f, check_sq=False):
        if r.query_sequence and not r.has_tag('pi') and r.query_name not in d: d[r.query_name] = (r.query_sequence, r.query_qualities)
    return d
F = {'kp': bam(R + 'mergevar10/fast_D10.bam'), 'kv': bam('kv_fast.bam')}
def fq(f): L = open(f).read().split('\n'); return {L[i].split()[0][1:]: L[i+1] for i in range(0, len(L) - 3, 4)}
H = {'kp': fq(R + 'mergevar10/hac_D10.fastq'), 'kv': {n: x[0] for n, x in bam(R + 'energyhac/A.bam').items()}}
def fa(f): L = open(f).read().split('\n'); return {L[i][1:].split()[0]: L[i+1] for i in range(0, len(L) - 1, 2)}
def paf(S, ref):
    open('q.fa', 'w').write(''.join(f'>{n}\n{s}\n' for n, s in S.items() if s)); m = {}
    for l in subprocess.run(['minimap2', '-c', '-x', 'map-ont', '-t', '14', '--secondary=no', ref, 'q.fa'], capture_output=True, text=True).stdout.splitlines():
        c = l.split('\t')
        if c[0] not in m: m[c[0]] = (int(c[9]), int(c[10]))
    return m
def write(f, sets):
    with pysam.AlignmentFile(f, 'wb', header={'HD': {'VN': '1.6'}}) as o:
        for o_, ks in sets:
            for n in ks:
                r = pysam.AlignedSegment(); r.query_name = n; r.flag = 4; r.query_sequence, r.query_qualities = F[o_][n]; o.write(r)
def merge(b, q, cut): M.letter_partners = lambda *x, **k: LP(*x, **{**k, 'max_div': cut}); r = M.merge_file(None, b, q, threads=14); M.letter_partners = LP; return r
for common, rare in (('kp', 'kv'), ('kv', 'kp')):
    rk = random.Random(1).sample(sorted(F[rare]), NRARE); S = {common: list(F[common]), rare: rk}; org = {n: o for o, k in S.items() for n in k}; print(f'\n== common {common} {len(S[common])} reads, rare {rare} {NRARE} reads', flush=True)
    write('mix.bam', S.items()); write('rare.bam', [(rare, rk)]); A = {'fast': {n: F[o][n][0] for n, o in org.items()}}
    for c in (0, .8, .7, .6): print(c, merge('mix.bam', 'm.fa', c), flush=True); A[f'cut {c}'] = fa('m.fa')
    print('rare alone', merge('rare.bam', 'm.fa', .7), flush=True); alone = fa('m.fa'); A['hac'] = {n: H[o][n] for n, o in org.items() if n in H[o]}
    for o in (common, rare):
        X = dict(A); 
        if o == rare: X['alone 0.7'] = alone
        x = {t: {n: s for n, s in v.items() if org.get(n) == o} for t, v in X.items()}; own = {t: paf(v, REF[o]) for t, v in x.items()}; other = {t: paf(v, REF[rare if o == common else common]) for t, v in x.items()}
        k = [n for n in own['fast'] if all(n in own[t] for t in own)]; a = {t: np.array([own[t][n][0] / own[t][n][1] for n in k]) for t in own}
        print(f'-- {o} ({"common" if o == common else "RARE"}), {len(k)} reads placed in every arm')
        for t in own: print(f'   {t:<10} {100*sum(own[t][n][0] for n in k)/sum(own[t][n][1] for n in k):.2f}% | median read {100*np.median(a[t]):.2f} | worse than fast by >0.5: {100*np.mean(a[t]-a["fast"] < -.005):.2f}% | closer to the other species: {sum(n in other[t] and other[t][n][0] > own[t][n][0] for n in k)}', flush=True)
