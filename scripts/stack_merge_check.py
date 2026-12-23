import merge, os, pickle, re, subprocess, collections, numpy as np
K = os.path.expanduser('~/rawsamble_work/kpc2_pool/'); TG = merge.TG; ids = [n for n, _, _ in TG]; B, PR = pickle.load(open('dorado_prof.pkl', 'rb')); H = {}
with open(K + 'pooled.fastq') as f:
    while True:
        r = [f.readline() for _ in range(4)]
        if not r[0]: break
        k = r[0][1:].split()[0]
        if k in ids: H[k] = r[1].strip()
def hac_prof(s): return None
S = {'fast': {n: ''.join('ACGT'[k] for k in q.argmax(1)) for n, (p, q) in zip(ids, B)}, 'hac': H}
for mc in (3, 8): S[f'fast+merge{mc}'] = {n: merge.merge(p, q, pt, mc)[0] for n, (p, q), pt in zip(ids, B, PR)}
sh = {}; u = []
for n, (p, q), pt in zip(ids, B, PR): sh[n], k = merge.merge(p, q, [(*x[:5], x[5] + 40000 if x[5] + 40000 < x[0][-1] - 20000 else x[5] - 40000) for x in pt if len(x[0])], 3); u.append(k)
S['control: partners shifted 40k samples'] = sh; print('control partners used', round(np.mean(u), 3)); S['Stack'] = {l.split()[0][1:]: s.strip() for l, s in zip(*[iter(open('m_stack.fa'))] * 2)}
print(f"{'':<40} reads  identity  per 100 bases: sub  ins  del | homopolymer>=4 correct")
for t, c in S.items():
    f = 'c.fa'; open(f, 'w').write(''.join(f'>{n}\n{s}\n' for n, s in c.items())); seen = set(); e = collections.Counter(); med = []
    for l in subprocess.run(['minimap2', '-c', '--cs=long', '-x', 'map-ont', '--secondary=no', merge.REF, f], capture_output=True, text=True).stdout.splitlines():
        F = l.split('\t')
        if F[0] in seen: continue
        seen.add(F[0]); cs = l.split('cs:Z:')[1].split('\t')[0]; med.append(int(F[9]) / int(F[10])); ref = []; ok = []
        for op, s in re.findall(r'([=*+\-])([a-zA-Z]+)', cs):
            if op == '=': ref += s.upper(); ok += [1] * len(s); e['m'] += len(s)
            elif op == '*': ref.append(s[0].upper()); ok.append(0); e['s'] += 1
            elif op == '+':
                e['i'] += len(s)
                if ok: ok[-1] = 0
            else: ref += s.upper(); ok += [0] * len(s); e['d'] += len(s)
        r = ''.join(ref)
        for m in re.finditer(r'A{4,}|C{4,}|G{4,}|T{4,}', r): e['hn'] += 1; e['hk'] += all(ok[max(0, m.start() - 1):m.end()])
    T = e['m'] + e['s'] + e['i'] + e['d']; print(f"{t:<40} {len(seen):>4}  {100*e['m']/T:6.2f}% (median {100*np.median(med):.1f})  {100*e['s']/T:5.2f} {100*e['i']/T:5.2f} {100*e['d']/T:5.2f} | {100*e['hk']/max(1,e['hn']):.1f}% of {e['hn']}")
