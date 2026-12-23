"""Recompute S. aureus reference coverage for every read set saved by mockmix_saur.py (mockmix/cov_TAG_ARM/reads.fastq): minimap2 map-ont to the Flye reference, primary alignments with mapq>=10, depth by difference array.
(The first version used samtools depth -a, which the old conda samtools lacks.)  usage: mockmix_cov.py -> results/nirai_mockmix_saur_coverage.txt"""
import os, re, glob, subprocess, numpy as np
MD = os.path.expanduser('~/rawsamble_work/mockmix/'); REF = MD + 'saur_asm/assembly.fasta'; OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_mockmix_saur_coverage.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
cl = {}; name = None
for l in open(REF):
    if l[0] == '>': name = l[1:].split()[0]; cl[name] = 0
    else: cl[name] += len(l.strip())
G = sum(cl.values())
def cov(fq):
    d = {c: np.zeros(n + 1, np.int32) for c, n in cl.items()}; p = subprocess.Popen(['minimap2', '-x', 'map-ont', '-t', '8', '--secondary=no', REF, fq], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True); seen = set()
    for l in p.stdout:
        f = l.split('\t'); q = f[0]
        if int(f[11]) < 10 or q in seen or (int(f[3]) - int(f[2])) < 0.5 * int(f[1]): continue
        seen.add(q); d[f[5]][int(f[7])] += 1; d[f[5]][int(f[8])] -= 1
    p.wait(); x = np.concatenate([np.cumsum(v)[:-1] for v in d.values()]); return len(seen), x.mean(), [100 * (x >= t).mean() for t in (1, 3, 5, 10)]
P(f'\n=== S. aureus reference {G/1e6:.2f} Mb ({len(cl)} contigs); depth by difference array, mapq>=10, one primary alignment per read covering >=50% of the read ===')
for dd in sorted(glob.glob(MD + 'cov_*/'), key=lambda s: (re.search(r'cov_(r\d+)', s).group(1), 'all' not in s, s)):
    tag = os.path.basename(dd.rstrip('/'))[4:]; n, m, c = cov(dd + 'reads.fastq'); P(f'{tag:<16} SA reads mapped {n:6d}  mean depth {m:5.1f}x  covered >=1x {c[0]:5.1f}%  >=3x {c[1]:5.1f}%  >=5x {c[2]:5.1f}%  >=10x {c[3]:5.1f}%')
P('MOCKCOV_DONE')
