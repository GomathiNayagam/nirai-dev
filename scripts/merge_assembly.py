"""Assembly of the same triaged KPC2 reads: fast, fast+merge, hac, hac+merge. Flye, same settings per arm; compared with the true genome (reference.fna).
Then racon (1 round, ORIGINAL fast reads) on the fast and fast+merge assemblies."""
import os, re, subprocess, numpy as np
os.makedirs('asm', exist_ok=True); T = 14
REF = os.path.expanduser('~/rawsamble_work/kpc2_truth/KPC2__202310/reference.fna')
S = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True)
clen = sum(int(l.split()[1]) for l in open(REF + '.fai'))
def score(lab, fa, secs):
    L = []
    for l in open(fa):
        if l[0] == '>': L.append(0)
        else: L[-1] += len(l.strip())
    L.sort(reverse=True); tot = sum(L); n50 = next(x for x, c in zip(L, np.cumsum(L)) if c >= tot / 2)
    iv = {}; m = mm = ie = ib = hp = 0; blocks = 0
    for l in S(f'minimap2 -cx asm20 --cs --secondary=no -t 8 {REF} {fa}').stdout.splitlines():
        c = l.split('\t')
        if int(c[11]) < 20 or int(c[10]) < 1000: continue
        blocks += 1; iv.setdefault(c[5], []).append((int(c[7]), int(c[8]))); cs = next(x[5:] for x in c if x.startswith('cs:Z:'))
        for op, v in re.findall(r'([:*+-])([0-9a-z]+)', cs):
            if op == ':': m += int(v)
            elif op == '*': mm += 1
            else:
                if len(v) <= 50: ie += 1; ib += len(v)
    cov = 0
    for v in iv.values():
        e = -1
        for x, y in sorted(v): cov += max(0, y - max(x, e)); e = max(e, y)
    al = m + mm; err = mm + ib
    print(f'{lab:<34} contigs {len(L):3d} total {tot/1e6:5.2f} Mb N50 {n50/1e6:5.2f} Mb blocks {blocks:3d} | covered {100*cov/clen:6.2f}% | per 100 kb: wrong letters {1e5*mm/al:7.1f}, indels {1e5*ie/al:7.1f} | QV {-10*np.log10(max(err,1)/(al+ib)):5.1f} | {secs:5.0f} s', flush=True)
import time
print(f'reference {clen/1e6:.2f} Mb', flush=True)
for mode in ('nano-raw', 'nano-hq'):
    for t, f in (('fast', 'fast.fastq'), ('fast_merge', 'fast_merge.fa'), ('hac', 'hac.fastq'), ('hac_merge', 'hac_merge.fa')):
        od = f'asm/{t}_{mode}'; t0 = time.time()
        S(f'flye --{mode} {f} --genome-size 5.7m --threads {T} --out-dir {od} > {od}.log 2>&1'); fa = od + '/assembly.fasta'
        if not os.path.exists(fa): print(f'{t} {mode}: Flye FAILED, see {od}.log', flush=True); continue
        score(f'{t} {mode}', fa, time.time() - t0)
        if t.startswith('fast'):
            t0 = time.time(); r = S(f'minimap2 -x map-ont -t {T} {fa} fast.fastq > {od}.paf && racon -t {T} fast.fastq {od}.paf {fa} > {od}_racon.fa')
            if r.returncode: print('racon failed', r.stderr[-300:], flush=True)
            else: score(f'  + racon with original fast', od + '_racon.fa', time.time() - t0)
print('ASMEND', flush=True)
