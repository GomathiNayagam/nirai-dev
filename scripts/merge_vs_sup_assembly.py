import os, sys, re, subprocess, pickle, collections, time, numpy as np
R = os.path.expanduser('~/rawsamble_work/'); S = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True); T = 14; REF = R + 'kpc2_truth/KPC2__202310/reference.fna'; clen = sum(int(l.split()[1]) for l in open(REF + '.fai')); os.makedirs('asm', exist_ok=True)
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
import shutil; os.makedirs('genes', exist_ok=True); [shutil.copy(R + 'genes/' + f, 'genes/' + f) for f in ('truth.fa', 'truth.amr.tsv')]
arms = [('hac', R + 'mergevar10/hac_D10.fastq'), ('hac_merge', R + 'errcheck/m_final_hac.fa'), ('sup', 'sup_D10.fastq'), ('sup_merge', 'sup_m.fa'), ('phac', 'phac_D10.fastq'), ('phac_merge', 'phac_m.fa')]; done = ['truth']
for t, f in arms:
    od = 'asm/' + t; t0 = time.time(); S(f'flye --nano-hq {f} --genome-size 5.7m --threads {T} --out-dir {od} > {od}.log 2>&1'); fa = od + '/assembly.fasta'
    if not os.path.exists(fa): print(t, 'Flye FAILED', flush=True); continue
    score(t, fa, time.time() - t0); shutil.copy(fa, f'genes/{t}.fa'); done.append(t)
    if t.startswith('fast'):
        t0 = time.time(); q = 'fast_' + t.split('_')[-1] + '.fastq'; r = S(f'minimap2 -x map-ont -t {T} {fa} {q} > {od}.paf && racon -t {T} {q} {od}.paf {fa} > genes/{t}_polished.fa')
        if r.returncode: print('racon failed', r.stderr[-300:], flush=True)
        else: score('  + polished (original fast)', f'genes/{t}_polished.fa', time.time() - t0); done.append(t + '_polished')
print('ASMDONE', flush=True); B = os.path.expanduser('~/miniconda3/envs/amrfinder/'); os.chdir('genes'); rows = {}
for t in done:
    for _ in range(4):      # blastn sometimes crashes at random: try again
        if t == 'truth' or os.path.exists(t + '.amr.tsv'): break
        S(f'PATH={B}bin:$PATH amrfinder -d {B}share/amrfinderplus/data/latest -n {t}.fa -O Klebsiella_pneumoniae --plus --threads 8 -o {t}.amr.tsv > {t}.amr.log 2>&1')
    rows[t] = [l.rstrip('\n').split('\t') for l in open(t + '.amr.tsv')][1:]
tr = collections.Counter(r[5] for r in rows['truth'] if r[8] == 'AMR' and r[9] != 'POINT'); tn = sum(tr.values()); pt = {r[5] for r in rows['truth'] if r[9] == 'POINT'}
print(f'AMR genes in the truth {tn}: {dict(tr)}; mutations {pt}', flush=True); fam = lambda s: re.sub(r'(-\d+|\d+)$', '', s)
for t in done:
    g = [r for r in rows[t] if r[8] == 'AMR' and r[9] != 'POINT']; ok = {'ALLELEX', 'EXACTX', 'BLASTX', 'ALLELEP', 'EXACTP', 'BLASTP'}; W = collections.Counter(); H = collections.Counter()
    for r in g: (W if r[12] in ok else H)[fam(r[5])] += 1
    want = collections.Counter(); [want.update({fam(k): v}) for k, v in tr.items()]; w = sum(min(W[k], v) for k, v in want.items()); h = sum(min(W[k] + H[k], v) for k, v in want.items()) - w
    print(f'{t:<26} whole {w} broken {h} missing {tn-w-h} | mutations {len({r[5] for r in rows[t] if r[9]=="POINT"} & pt)} of {len(pt)} | not whole: {[k for k, v in want.items() if W[k] < v]}', flush=True)
print('AMRDONE', flush=True); s = open(os.path.expanduser('~/thusumbu_repo/scripts/merge_genes_amr.py')).read(); s = re.sub(r"for t in \('truth'.*?\):", f'for t in {tuple(done)!r}:', s, count=1).replace('taskset -c 24-27 ', ''); open('genes.py', 'w').write(s); print(S('python3 genes.py').stdout, flush=True)
