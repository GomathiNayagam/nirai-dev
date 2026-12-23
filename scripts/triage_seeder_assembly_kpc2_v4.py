"""Assembly check for the v4 triage selections on pooled KPC2 (D=5; read sets written by triage_seeder_kpc2_payoff_v4.py to kpc2_pool/ds/seeder_v4_<tag>/reads.fastq).
Flye --nano-hq, genome size 5.4m, identical settings per arm; contigs aligned to the reference (minimap2 -x asm5): contigs, N50, total length, reference covered (%), identity (matches / alignment length, primary alignments >= 20 bases).
Arms: all reads, old rule (0.85), score>=0.5, adaptive, and first-come and random with the same bases as the score>=0.5 arm.  usage: triage_seeder_assembly_kpc2_v4.py -> results/nirai_triage_seeder_assembly_kpc2_v4.txt"""
import os, subprocess, numpy as np
R0 = os.path.expanduser('~/rawsamble_work/'); PD = R0 + 'kpc2_pool/ds/'; REF = R0 + 'kpc2_truth/KPC2__202310/reference.fna'; A = R0 + 'kpc2_pool/asm_v4/'; os.makedirs(A, exist_ok=True)
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_triage_seeder_assembly_kpc2_v4.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
arms = [('all reads', R0 + 'kpc2_pool/pooled.fastq', 'all'), ('v4 old rule 0.85, D=5', PD + 'seeder_v4_a0D5/reads.fastq', 'a0D5'), ('v4 score>=0.5, D=5', PD + 'seeder_v4_a1D5/reads.fastq', 'a1D5'),
        ('  first-come, same bases', PD + 'seeder_v4_a1D5_fc/reads.fastq', 'a1D5_fc'), ('  random, same bases', PD + 'seeder_v4_a1D5_r0/reads.fastq', 'a1D5_r0'), ('v4 adaptive fan-out, D=5', PD + 'seeder_v4_a3D5/reads.fastq', 'a3D5')]
clen = sum(int(l.split()[1]) for l in open(REF + '.fai')); P(f'\n=== KPC2 assembly check (v4 zero-shot), Flye nano-hq, reference {clen/1e6:.2f} Mb ===')
for lab, fq, tag in arms:
    if not os.path.exists(fq): P(f'{lab}: missing {fq}'); continue
    od = A + tag; mb = sum(len(l) for i, l in enumerate(open(fq)) if i % 4 == 1) / 1e6
    if not os.path.exists(od + '/assembly.fasta'): subprocess.run(f'flye --nano-hq {fq} --genome-size 5.4m --threads 14 --out-dir {od} > {A}{tag}.log 2>&1', shell=True)
    if not os.path.exists(od + '/assembly.fasta'): P(f'{lab}: Flye failed (see {A}{tag}.log)'); continue
    L = []
    for l in open(od + '/assembly.fasta'):
        if l.startswith('>'): L.append(0)
        else: L[-1] += len(l.strip())
    L = sorted(L, reverse=True); tot = sum(L); n50 = next(x for x, c in zip(L, np.cumsum(L)) if c >= tot / 2)
    paf = subprocess.run(f'minimap2 -x asm5 -t 8 {REF} {od}/assembly.fasta', shell=True, capture_output=True, text=True).stdout.splitlines(); iv = {}; m = b = 0
    for l in paf:
        c = l.split('\t')
        if int(c[11]) < 20: continue
        iv.setdefault(c[5], []).append((int(c[7]), int(c[8]))); m += int(c[9]); b += int(c[10])
    cov = 0
    for ch, v in iv.items():
        v.sort(); s, e = v[0]
        for x, y in v[1:]:
            if x > e: cov += e - s; s, e = x, y
            else: e = max(e, y)
        cov += e - s
    P(f'{lab:<34}{mb:6.1f} Mb reads | contigs {len(L):3d}  total {tot/1e6:5.2f} Mb  N50 {n50/1e6:5.2f} Mb | reference covered {100*cov/clen:5.1f}%  identity {100*m/max(1,b):6.3f}%')
P('ASSEMBLY_DONE')
