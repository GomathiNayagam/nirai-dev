"""Assembly of hac reads, KPC2 pooled stream: all reads vs triage (shipped 0.6.1 seeder, D=5 and D=3) vs random (3 draws) and first-come with the same bases. Flye --meta --nano-hq, same settings per arm."""
import os, sys, re, time, pickle, subprocess, numpy as np
sys.path.insert(0, os.path.expanduser('~/nirai')); from nirai.triage import StreamTriage
R = os.path.expanduser('~/rawsamble_work/'); PD = R + 'kpc2_pool/'; REF = R + 'kpc2_truth/KPC2__202310/reference.fna'
P = lambda *a: print(*a, flush=True); S = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True)
X = pickle.load(open(R + 'idxbench/idx_release.pkl', 'rb')); names = X['names']; NS = pickle.load(open(PD + 'moves/emb_run_once_31422.pkl', 'rb'))[1]
import nirai.seeder as SD
def triage(D):
    st = StreamTriage(D); ch = []; q = QL
    for b in range(0, len(names), 100):
        nm = names[b:b+100]; ch += [c for _, c in st.push(nm, q, {n: X['recs'][n] for n in nm})]
    return np.array(ch)
class Fk:
    def __init__(s, n): s.n = n
    def __len__(s): return s.n
sd = SD.Seeder(threads=2); sd._embed = lambda f: (np.zeros((0, 64), np.float32), np.zeros(0, np.int64)); QL = {}
for b in range(0, len(names), 100): sd.add_reads(names[b:b+100], [Fk(NS[n]) for n in names[b:b+100]])
QL = sd.qlen; c5 = triage(5); P('D=5 replay same decision as the shipped run:', f'{100*(c5 == X["ch"]).mean():.2f}%'); c3 = triage(3)
fq = {}
with open(PD + 'pooled.fastq') as f:
    while True:
        r = [f.readline() for _ in range(4)]
        if not r[0]: break
        fq[r[0][1:].split()[0]] = ''.join(r)
have = np.array([n in fq for n in names]); L = np.array([len(fq[n].split('\n')[1]) if n in fq else 0 for n in names]); al = np.flatnonzero(have)
RL = [l.split() for l in open(REF + '.fai')]; clen = sum(int(l[1]) for l in RL)
def go(lab, sel):
    d = R + 'triasm/meta_' + lab.replace(' ', '_'); fqf = d + '.fastq'; t0 = time.time()
    with open(fqf, 'w') as o: o.writelines(fq[names[i]] for i in sel)
    r = S(f'/usr/bin/time -v flye --meta --nano-hq {fqf} --genome-size 5.7m --threads 14 --out-dir {d} > {d}.log 2>&1'); fa = d + '/assembly.fasta'; os.remove(fqf); secs = time.time() - t0
    if not os.path.exists(fa): return P(f'{lab}: Flye FAILED')
    inf = [l.split('\t') for l in open(d + '/assembly_info.txt') if l[0] != '#']; circ = [int(l[1]) for l in inf if l[3] == 'Y']
    closed = [any(abs(c - int(l[1])) < .01 * int(l[1]) for c in circ) for l in RL]; m = mm = ie = ib = 0; iv = {}; used = set()
    for l in S(f'minimap2 -cx asm20 --cs --secondary=no -t 8 {REF} {fa}').stdout.splitlines():
        c = l.split('\t')
        if int(c[11]) < 20 or int(c[10]) < 1000: continue
        used.add(c[0]); iv.setdefault(c[5], []).append((int(c[7]), int(c[8])))
        for op, v in re.findall(r'([:*+-])([0-9a-z]+)', next(x[5:] for x in c if x.startswith('cs:Z:'))):
            if op == ':': m += int(v)
            elif op == '*': mm += 1
            elif len(v) <= 50: ie += 1; ib += len(v)
    cov = 0
    for v in iv.values():
        e = -1
        for x, y in sorted(v): cov += max(0, y - max(x, e)); e = max(e, y)
    mx = re.search(r'Maximum resident.*: (\d+)', open(d + '.log').read())
    P(f'{lab:<14} {L[sel].sum()/1e6:6.1f} Mb reads | chromosome closed {"yes" if closed[0] else "NO "} plasmids closed {sum(closed[1:])}/3 longest {max(int(l[1]) for l in inf)/1e6:.2f} Mb | contigs {len(inf):3d}, matching genome {len(used):3d} | covered {100*cov/clen:6.2f}% | errors: letters {mm:5d} indels {ie:5d} = {1e5*(mm+ie)/(m+mm):6.2f} per 100 kb | {secs:4.0f} s, {int(mx[1])/1e6 if mx else 0:.1f} GB')
s = np.flatnonzero(have & c5); go('all', al); go('triage D5', s); base = L[s].sum()
for k in range(3): rng = np.random.default_rng(1 + k); o = rng.permutation(al); go(f'random{k+1} D5', np.sort(o[:np.searchsorted(np.cumsum(L[o]), base) + 1]))
s = np.flatnonzero(have & c3); go('triage D3', s); base = L[s].sum()
for k in range(3): rng = np.random.default_rng(1 + k); o = rng.permutation(al); go(f'random{k+1} D3', np.sort(o[:np.searchsorted(np.cumsum(L[o]), base) + 1]))
for t in ('all','triage_D5','random1_D5','random2_D5','random3_D5','triage_D3','random1_D3','random2_D3','random3_D3'):
    d = R + 'triasm/meta_' + t; al_ = {}
    for l in S(f'minimap2 -cx asm20 --secondary=no -t 8 {REF} {d}/assembly.fasta').stdout.splitlines():
        c = l.split('\t'); al_[c[0]] = al_.get(c[0], 0) + int(c[3]) - int(c[2])
    ex = [int(l.split('\t')[1]) for l in open(d + '/assembly_info.txt') if l[0] != '#' and al_.get(l.split('\t')[0], 0) < .5 * int(l.split('\t')[1])]
    P(f'META {t:<12} foreign contigs {len(ex):3d}, {sum(ex)/1e6:.2f} Mb, longest {max(ex, default=0)/1e3:.0f} kb')
P('METAEND')
