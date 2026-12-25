"""Per-read accuracy on KPC2 D=10 kept reads: sup vs hac + both-strand merge (nirai 0.7.0). Same reads in every arm, truth = the isolate's genome (scoring only)."""
import os, re, subprocess, numpy as np
REF = os.path.expanduser('~/rawsamble_work/kpc2_truth/KPC2__202310/reference.fna'); M = '../mergevar10/'
F = {'fast': M + 'fast_D10.fastq', 'fast + merge': '../errcheck/m_rel8.fa', 'hac (used so far)': M + 'hac_D10.fastq', 'hac (public)': 'phac_D10.fastq', 'sup (public)': 'sup_D10.fastq', 'hac (used so far) + merge': '../errcheck/m_final_hac.fa', 'hac (public) + merge': 'phac_m.fa', 'sup (public) + merge': 'sup_m.fa'}
def acc(f):
    A = {}
    for l in subprocess.run(f'minimap2 -cx map-ont --cs --secondary=no -t 10 {REF} {f}', shell=True, capture_output=True, text=True).stdout.splitlines():
        c = l.split('\t')
        if int(c[11]) < 20 or c[0] in A or int(c[3]) - int(c[2]) < .8 * int(c[1]): continue
        x = [int(c[9]), int(c[10]), 0, 0, 0]
        for op, v in re.findall(r'([*+-])([a-z]+)', next(z for z in c if z.startswith('cs:Z:'))[5:]): x['*+-'.index(op) + 2] += 1 if op == '*' else len(v)
        A[c[0]] = x
    return A
A = {k: acc(f) for k, f in F.items()}; com = sorted(set.intersection(*map(set, A.values()))); part = {l[1:].split()[0]: float(l.split('partners=')[1]) for l in open(F['hac (used so far) + merge']) if l[0] == '>'}; P = np.array([part[n] for n in com]); print(len(com), 'same reads')
X = {k: np.array([A[k][n] for n in com], float) for k in F}
for k, x in X.items():
    a = x[:, 0] / x[:, 1]; g = lambda s: 100 * x[s, 0].sum() / x[s, 1].sum(); e = 1000 / x[:, 1].sum()
    print(f'{k:<27} {g(P > -1):.2f}% | median read {100*np.median(a):.2f} | no error at all {100*np.mean(a == 1):.1f}% of reads, >=99.9%: {100*np.mean(a >= .999):.1f}% | per 1,000 letters: wrong {x[:,2].sum()*e:.2f} extra {x[:,3].sum()*e:.2f} missing {x[:,4].sum()*e:.2f} | by partners 0 / <3 / 3-6 / 6+: ' + ' / '.join(f'{g(s):.2f}' for s in (P == 0, (P > 0) & (P < 3), (P >= 3) & (P < 6), P >= 6)), flush=True)
P_ = [(P == 0).sum(), ((P > 0) & (P < 3)).sum(), ((P >= 3) & (P < 6)).sum(), (P >= 6).sum()]; print('reads per partner group', P_)
b = lambda p, q: np.mean((X[p][:, 0] / X[p][:, 1]) > (X[q][:, 0] / X[q][:, 1])); print('read by read, hac + merge better than sup:', f"{100*b('hac (used so far) + merge', 'sup (public)'):.1f}%", 'worse:', f"{100*b('sup (public)', 'hac (used so far) + merge'):.1f}%")
