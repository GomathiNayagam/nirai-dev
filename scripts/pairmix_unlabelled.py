"""Realistic downstream test for a close-pair mix: NO species labels. Take the reads an arm keeps (triage / first-come / all), map them to BOTH reference genomes (one combined index), give each read to the genome of its best alignment, call variants on the reads given to the pathogen, and compare with the labelled result (pathogen-labelled kept reads only).
Also reports how many kept dominant reads were wrongly given to the pathogen and how many kept pathogen reads were lost or misgiven.
usage: pairmix_unlabelled.py TAG PATHREF DOMREF TRUTHDIR OUTNAME [D ...]  (TAG = cache tag in strepmix/, e.g. kleb_r6 or r6)"""
import sys, os, pickle, subprocess, numpy as np
TAG, PREF, DREF, TRUTH, OUTN = sys.argv[1:6]; DS = [int(x) for x in sys.argv[6:]] or [5, 10]
os.environ['VAR_TRUTH'] = TRUTH; CH = 2000
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)).rsplit('/scripts', 1)[0])
import var_eval_lib as V
from nirai.triage import triage
MD = os.path.expanduser('~/rawsamble_work/strepmix/')
M = pickle.load(open(MD + f'mix_{TAG}.pkl', 'rb')); names, org, fq = M['names'], M['org'], M['fq']; N = len(names)
Dc = pickle.load(open(MD + f'pairs_{TAG}.pkl', 'rb')); F = np.array(Dc['PAIRS']); siglen = Dc['siglen']
qlen = {n: len(fq[n].split('\n')[1]) for n in names}; real = np.array([qlen[n] for n in names]); isR = np.array([org[n] == 'R' for n in names])
def contigs(p): return {l[1:].split()[0] for l in open(p) if l.startswith('>')}
PC = contigs(PREF); DC = contigs(DREF)
comb = MD + f'comb_{TAG}.fa'
with open(comb, 'w') as o: o.write(open(PREF).read()); o.write(open(DREF).read())
sc = F[:, 3] >= 1.0
def recs_from(mask):
    out = {r: [] for r in names}
    for k in np.flatnonzero(mask):
        i, j, n, S, lo, hi, n85 = F[k]; i, j = int(i), int(j); f = qlen[names[i]] / siglen[i]; out[names[i]].append((names[j], int(max(0, lo - CH // 2) * f), int(min(siglen[i], hi + CH // 2) * f)))
    return out
RECS = recs_from(sc)
out = open(os.path.expanduser('~/thusumbu_repo/results/' + OUTN), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()
def assign(sel, tag):
    fa = MD + f'unl_{TAG}_{tag}.fastq'
    with open(fa, 'w') as o: o.writelines(fq[names[i]] for i in sel)
    paf = subprocess.run(['minimap2', '-x', 'map-ont', '-t', '4', '--secondary=no', comb, fa], capture_output=True, text=True).stdout
    best = {}
    for l in paf.splitlines():
        f = l.split('\t')
        if int(f[11]) < 5: continue
        if f[0] not in best or int(f[9]) > best[f[0]][0]: best[f[0]] = (int(f[9]), f[5])
    return {q: ('P' if t in PC else 'D') for q, (m, t) in best.items()}
def score(reads, tag):
    d = MD + f'unlvar_{TAG}_{tag}'; os.makedirs(d, exist_ok=True); fa = d + '/reads.fastq'
    with open(fa, 'w') as o: o.writelines(fq[n] for n in reads)
    r = V.score(fa, d, threads=4); return r
def run(label, sel, tag):
    asg = assign(sel, tag); sel = np.asarray(sel)
    lab = [names[i] for i in sel if isR[i]]; unl = [n for n, s in asg.items() if s == 'P']
    kr = sum(1 for i in sel if isR[i]); kd = len(sel) - kr
    wrong = sum(1 for n in unl if org[n] == 'D'); got = sum(1 for n in unl if org[n] == 'R'); lost = kr - got
    a = score(lab, tag + '_lab'); b = score(unl, tag + '_unl')
    P(f"{label:<28} kept pathogen reads {kr}, dominant reads {kd} | given to pathogen: {len(unl)} ({got} true pathogen, {wrong} wrong dominant reads = {100*wrong/max(1,len(unl)):.1f}%); pathogen reads lost {lost} ({100*lost/max(1,kr):.1f}%) | labelled: depth {a['mean_depth']}x SNP F1 {a['SNP']['F1']:.2f} indel F1 {a['indel']['F1']:.2f} | UNLABELLED: depth {b['mean_depth']}x SNP F1 {b['SNP']['F1']:.2f} indel F1 {b['indel']['F1']:.2f}")
P(f'\n=== unlabelled downstream test {TAG}: reads mapped to both genomes, each read given to its best hit; variants called on the pathogen share ===')
run('ALL reads', np.arange(N), 'all')
for Dd in DS:
    ch = triage(names, qlen, RECS, Dd, length_correct=False); sel = np.flatnonzero(ch); b = real[sel].sum()
    run(f'triage D={Dd}', sel, f'tri{Dd}')
    fc = np.arange(N)[: int(np.searchsorted(np.cumsum(real), b)) + 1]
    run(f'first-come, same bases (D={Dd})', fc, f'fc{Dd}')
P('UNLABELLED_DONE ' + TAG)
