import os, sys, pickle, subprocess, collections, numpy as np
R = os.path.expanduser('~/rawsamble_work/'); B = R + 'strepmix/bench/'; ids, ch, dec, ns = pickle.load(open('chains.pkl', 'rb')); dys = set(l.strip() for l in open(R + 'varied/MMC234_DYSG/ids.txt')); org = {n: 'dys' if n in dys else 'pyo' for n in ids}
REF = {'dys': R + 'strepmix/CP149485.fa', 'pyo': R + 'strepmix/CP149486.fa'}
def fa(f):
    d = {}
    for l in open(f):
        if l[0] == '>': k = l[1:].split()[0]
        else: d[k] = l.strip()
    return d
def fq(f):
    L = open(f).read().split('\n'); return {L[i].split()[0][1:]: L[i + 1] for i in range(0, len(L) - 3, 4)}
def paf(S, ref):
    open('q.fa', 'w').write(''.join(f'>{n}\n{s}\n' for n, s in S.items() if s)); m = {}
    for l in subprocess.run(['minimap2', '-c', '-x', 'map-ont', '-t', '8', '--secondary=no', ref, 'q.fa'], capture_output=True, text=True).stdout.splitlines():
        c = l.split('\t')
        if c[0] not in m: m[c[0]] = (int(c[9]), int(c[10]), int(c[3]) - int(c[2]))
    return m
fast = {}; import pysam
for r in pysam.AlignmentFile('fast.bam', check_sq=False):
    if r.query_sequence and r.query_name in org: fast[r.query_name] = r.query_sequence
A = {'fast': fast}
for t in ('m3_kept_causal', 'm8_kept_causal', 'm8_all_causal', 'm8_kept_both'): A[t] = fa(t + '.fa')
M = {t: {o: paf({n: s for n, s in S.items() if org[n] == o}, REF[o]) for o in REF} for t, S in A.items()}; hac = fq(B + 'sv_hac_SET300.fq'); H = {o: paf({n: s for n, s in hac.items() if org.get(n) == o}, REF[o]) for o in REF}
pid = lambda m, k: 100 * sum(m[n][0] for n in k) / max(1, sum(m[n][1] for n in k))
print('300-read set, same reads in every row (our own hac calls):'); k = {o: [n for n in H[o] if all(n in M[t][o] for t in A)] for o in REF}
for t in A: print(f'  {t:<16}' + '  '.join(f'{o} {pid(M[t][o], k[o]):.2f}% (n={len(k[o])})' for o in REF) + f'  all {100*sum(M[t][o][n][0] for o in REF for n in k[o])/sum(M[t][o][n][1] for o in REF for n in k[o]):.2f}%')
print(f'  hac             ' + '  '.join(f'{o} {pid(H[o], k[o]):.2f}%' for o in REF) + f'  all {100*sum(H[o][n][0] for o in REF for n in k[o])/sum(H[o][n][1] for o in REF for n in k[o]):.2f}%')
print('all 10,000 reads, common to all arms:')
for t in A:
    cov = pickle.load(open(t + '.cov.pkl', 'rb')) if t != 'fast' else None; s = f'  {t:<16}'
    for o in REF: q = [n for n in M['fast'][o] if all(n in M[x][o] for x in A)]; s += f'{o} {pid(M[t][o], q):.2f}% (n={len(q)})  '
    if cov:
        for lo, hi in ((0, .5), (.5, 1.5), (1.5, 3), (3, 99)):
            q = [(o, n) for o in REF for n in M[t][o] if n in M['fast'][o] and lo <= cov.get(n, 0) < hi]; f = lambda T: 100 * sum(M[T][o][n][0] for o, n in q) / max(1, sum(M[T][o][n][1] for o, n in q)); s += f'| {lo}-{hi} partners: {len(q)} reads {f("fast"):.1f}->{f(t):.1f} '
    print(s)
print('species mixing (partners = all pairs triage uses, S >= 1.0, earlier kept reads):')
for o in REF:
    tot = cr = 0; X = []; Y = []
    for n in ids:
        if org[n] != o: continue
        p = [org[x[0]] for x in ch[n] if x[1] >= 1.0 and dec[x[0]]]; tot += len(p); c = sum(q != o for q in p); cr += c
        if p and n in M['fast'][o] and n in M['m8_kept_causal'][o]: (X if c else Y).append(n)
    print(f'  {o}: {tot} partners, {100*cr/max(tot,1):.1f}% from the other species; reads with >=1 wrong-species partner {len(X)}: {pid(M["fast"][o], X):.2f} -> {pid(M["m8_kept_causal"][o], X):.2f}%; reads with only right partners {len(Y)}: {pid(M["fast"][o], Y):.2f} -> {pid(M["m8_kept_causal"][o], Y):.2f}%')
    d = [M['m8_kept_causal'][o][n][0] / M['m8_kept_causal'][o][n][1] - M['fast'][o][n][0] / M['fast'][o][n][1] for n in X]; print(f'     of the reads with a wrong-species partner, {100*np.mean(np.array(d) < -0.005) if d else 0:.1f}% got worse by more than 0.5 points; worst {100*min(d) if d else 0:.1f}')
oth = {'dys': 'pyo', 'pyo': 'dys'}
for t in ('fast', 'm8_kept_causal'):
    for o in REF: w = paf({n: s for n, s in A[t].items() if org[n] == o}, REF[oth[o]]); q = [n for n in M[t][o] if n in w and w[n][0] > M[t][o][n][0]]; print(f'  {t}: {o} reads that match the OTHER species better: {len(q)} of {len(M[t][o])}')
