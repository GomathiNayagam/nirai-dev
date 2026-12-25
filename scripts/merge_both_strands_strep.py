"""Release `nirai merge` --strands same vs both on the 10,000-read strep mix (8,428 S. dysgalactiae + 1,572 S. pyogenes, ~90% identical), triage-kept reads only. An organism pair not used to choose anything."""
import os, sys, pickle, subprocess, pysam, numpy as np
R = os.path.expanduser('~/rawsamble_work/'); E = R + 'stackmerge/e2e/'; sys.path.insert(0, os.path.expanduser('~/nirai')); from nirai.merge import write_overlaps
ids, ch, dec, ns = pickle.load(open(E + 'chains.pkl', 'rb')); dys = {l.strip() for l in open(R + 'varied/MMC234_DYSG/ids.txt')}; org = {n: 'dys' if n in dys else 'pyo' for n in ids}; REF = {'dys': R + 'strepmix/CP149485.fa', 'pyo': R + 'strepmix/CP149486.fa'}
write_overlaps('strep.tsv', ids, ns, ch); fast = {}
with pysam.AlignmentFile(E + 'fast.bam', check_sq=False) as f, pysam.AlignmentFile('strep.bam', 'wb', template=f) as o:
    for r in f:
        if r.query_sequence and r.query_name in org and dec[r.query_name] and not r.has_tag('pi') and r.query_name not in fast: fast[r.query_name] = r.query_sequence; o.write(r)
def fa(f): L = open(f).read().split('\n'); return {L[i][1:].split()[0]: L[i+1] for i in range(0, len(L) - 1, 2)}
def paf(S, ref):
    open('q.fa', 'w').write(''.join(f'>{n}\n{s}\n' for n, s in S.items() if s)); m = {}
    for l in subprocess.run(['minimap2', '-c', '-x', 'map-ont', '-t', '8', '--secondary=no', ref, 'q.fa'], capture_output=True, text=True).stdout.splitlines():
        c = l.split('\t')
        if c[0] not in m: m[c[0]] = (int(c[9]), int(c[10]))
    return m
A = {'fast': fast}
for t, x in (('same', '--strands same'), ('both', ''), ('both16', '--max-partners 16'), ('both live', '--earlier-only')):
    q = 'strep_' + t.replace(' ', '_') + '.fa'; r = subprocess.run(f'/usr/bin/time -f "%e s, %M KB" python3 -m nirai.cli merge --calls strep.bam --overlaps strep.tsv -o {q} --threads 4 {x}', shell=True, capture_output=True, text=True, env={**os.environ, 'PYTHONPATH': os.path.expanduser('~/nirai')}); print(t, r.stdout.strip(), r.stderr.strip()[-200:], flush=True); A[t] = fa(q)
L = open(R + 'strepmix/bench/sv_hac_SET300.fq').read().split('\n'); A['hac'] = {L[i].split()[0][1:]: L[i+1] for i in range(0, len(L) - 3, 4) if L[i].split()[0][1:] in fast}
own = {t: {o: paf({n: s for n, s in S.items() if org.get(n) == o}, REF[o]) for o in REF} for t, S in A.items()}; oth = {t: {o: paf({n: s for n, s in S.items() if org.get(n) == o}, REF['pyo' if o == 'dys' else 'dys']) for o in REF} for t, S in A.items()}
pid = lambda t, o, k: 100 * sum(own[t][o][n][0] for n in k) / max(1, sum(own[t][o][n][1] for n in k)); arms = [t for t in A if t != 'hac']
for o in REF:
    k = [n for n in own['fast'][o] if all(n in own[t][o] for t in arms)]; k3 = [n for n in k if n in own['hac'][o]]
    print(f'{o}: {len(k)} reads: ' + ', '.join(f'{t} {pid(t, o, k):.2f}' for t in arms) + f' | {len(k3)} reads with hac calls: ' + ', '.join(f'{t} {pid(t, o, k3):.2f}' for t in A))
    for t in arms[1:]: d = np.array([own[t][o][n][0] / own[t][o][n][1] - own['fast'][o][n][0] / own['fast'][o][n][1] for n in k]); print(f'   {t}: reads worse than fast by >0.5 points {100*np.mean(d < -.005):.2f}%, worst {100*d.min():.1f}; match the other species better {sum(n in oth[t][o] and oth[t][o][n][0] > own[t][o][n][0] for n in k)} (fast {sum(n in oth["fast"][o] and oth["fast"][o][n][0] > own["fast"][o][n][0] for n in k)})')
