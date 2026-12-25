"""Real (no reference) both-strand merge: partners found by minimap2 all-vs-all of the fast letters (both strands), release merge_call, letter index as position; opposite-strand partners are reverse-complemented first."""
import os, sys, subprocess, collections, time, numpy as np, pickle
sys.path.insert(0, os.path.expanduser('~/nirai')); from nirai.merge import merge_call, _load, _CODE; from concurrent.futures import ThreadPoolExecutor
W = os.path.expanduser('~/rawsamble_work/'); fq = W + 'mergevar10/fast_D10.fastq'; T = 12; t = time.time(); L = open(fq).read().split('\n'); C = {}
for i in range(0, len(L) - 3, 4): s = _CODE[np.frombuffer(L[i+1].encode(), np.uint8)]; C[L[i][1:].split()[0]] = (np.arange(len(s), dtype=np.int32), s, np.frombuffer(L[i+3].encode(), np.uint8) - 33)
if not os.path.exists('ava.paf'): subprocess.run(f'minimap2 -x ava-ont -t {T} {fq} {fq} > ava.paf 2> ava.err', shell=True)
print(f'{len(C)} reads, letters overlap search {time.time()-t:.0f} s', flush=True); P = {'+': collections.defaultdict(list), '-': collections.defaultdict(list)}
rc = lambda c: (c[0], (3 - c[1][::-1]).astype(np.uint8), c[2][::-1].copy())
for l in open('ava.paf'):
    c = l.split('\t'); q, ql, a, e, s, r, rl, u, v, m = c[0], *map(int, c[1:4]), c[4], c[5], *map(int, c[6:10])
    if q == r or e - a < 500: continue
    if s == '-': ur, vr = rl - v, rl - u; aq, eq = ql - e, ql - a
    else: ur, vr = u, v; aq, eq = a, e
    k = (vr - ur) / (e - a); P[s][q].append((m, r, a, e, k, ur - k * a)); k = (eq - aq) / (v - u); P[s][r].append((m, q, u, v, k, aq - k * u))
print('mean partners per read: same strand %.1f, opposite %.1f' % tuple(np.mean([len(P[s][n]) for n in C]) for s in '+-'), flush=True); _load()
def top(lst, n):
    b = {}
    for x in sorted(lst, reverse=True): b.setdefault(x[1], x)
    return list(b.values())[:n]
def one(n, mode, mp):
    S, O = P['+'][n], P['-'][n]; pt = []
    if mode != 'opposite': pt.append([(C[x[1]], *x[2:]) for x in top(S, 24)])
    if mode != 'same': pt.append([(rc(C[x[1]]), *x[2:]) for x in top(O, 24)])
    z = [y for i in range(24) for g in pt for y in g[i:i+1]]       # alternate strands, best first
    return (n, *merge_call(C[n], z, mp))
for mode, mp in (('same', 8), ('both', 8), ('both', 16)):
    t = time.time(); f = f'm_{mode}{mp}.fa'
    with open(f, 'w') as o, ThreadPoolExecutor(T) as ex:
        u = []
        for n, s, k in ex.map(lambda n: one(n, mode, mp), C, chunksize=20): o.write(f'>{n} partners={k:.2f}\n{s}\n'); u.append(k)
    print(f'{mode} strand(s), up to {mp}: {np.mean(np.array(u)>0)*100:.0f}% of reads had a partner, mean {np.mean(u):.2f}; {time.time()-t:.0f} s', flush=True)
