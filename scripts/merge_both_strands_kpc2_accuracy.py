import os, subprocess, numpy as np
W = os.path.expanduser('~/rawsamble_work/'); REF = W + 'kpc2_truth/KPC2__202310/reference.fna'
def acc(f):
    A = {}
    for l in subprocess.run(f'minimap2 -cx map-ont --secondary=no -t 10 {REF} {f}', shell=True, capture_output=True, text=True).stdout.splitlines():
        c = l.split('\t')
        if int(c[11]) >= 20 and c[0] not in A and int(c[3]) - int(c[2]) >= .8 * int(c[1]): A[c[0]] = (int(c[9]), int(c[10]))
    return A
part = lambda f: {l[1:].split()[0]: float(l.split('partners=')[1]) for l in open(f) if l[0] == '>'}
D = W + 'mergevar10/'; F = {'fast': D + 'fast_D10.fastq', 'Nirai merge now (same strand, seeder)': D + 'fast_merge8_D10.fa', 'same strand, 8 (letters)': 'm_same8.fa', 'both strands, 8 (letters)': 'm_both8.fa', 'FINAL fast + merge, both strands': 'm_final_fast.fa', 'hac + merge, same strand (old)': D + 'hac_merge8_D10.fa', 'FINAL hac + merge, both strands': 'm_final_hac.fa', 'hac': D + 'hac_D10.fastq'}
A = {k: acc(v) for k, v in F.items()}; com = set.intersection(*map(set, A.values())); p = part('m_both8.fa'); hi = {n for n in com if p[n] >= 6}
i = lambda k, s: 100 * sum(A[k][n][0] for n in s) / sum(A[k][n][1] for n in s); print(f'{len(com)} same reads; {len(hi)} of them with 6+ partners voting')
for k in F: print(f'{k:<40} {i(k, com):6.2f}% | reads with 6+ partners {i(k, hi):6.2f}% | median read {100*np.median([A[k][n][0]/A[k][n][1] for n in com]):.2f}%')
