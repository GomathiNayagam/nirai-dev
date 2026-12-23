"""usage: mrg.py MAXPART kept|all causal|both -> merged fasta. Calls kept compactly: base+quality 2 bytes, position int32."""
import os, sys, time, pickle, resource, collections, numpy as np
sys.path.insert(0, os.path.expanduser('~/rawsamble_work/stackmerge')); import cmerge, pysam
from concurrent.futures import ThreadPoolExecutor
mc, pool, direc = int(sys.argv[1]), sys.argv[2], sys.argv[3]; t0 = time.time(); ids, ch, dec, ns = pickle.load(open('chains.pkl', 'rb')); C = {}; LUT = np.full(256, 0, np.uint8); LUT[[65, 67, 71, 84]] = range(4)
for r in pysam.AlignmentFile('fast.bam', check_sq=False):
    if r.query_sequence is None or r.has_tag('pi') or r.query_name not in ns: continue
    mv = np.asarray(r.get_tag('mv')); C[r.query_name] = ((r.get_tag('ts') + (np.flatnonzero(mv[1:]) + .5) * mv[0]).astype(np.int32), LUT[np.frombuffer(r.query_sequence.encode(), np.uint8)], np.array(r.query_qualities, np.uint8))
tload = time.time() - t0; QP = np.clip(1 - 10 ** (-np.arange(256) / 10.), .3, .999).astype(np.float32)
def exp(n):
    p, b, q = C[n]; q = QP[q]; P = np.repeat(((1 - q) / 3)[:, None], 4, 1); P[np.arange(len(b)), b] = q; return p.astype(np.float64), P.astype(np.float32)
t1 = time.time(); PT = collections.defaultdict(list)
for n, l in ch.items():
    for t, sc, lo, hi, sl, ic in l:
        if sc < 1.0: continue
        PT[n].append((sc, t, lo, hi, sl, ic))
        if direc == 'both' and sl != 0: PT[t].append((sc, n, sl * lo + ic, sl * hi + ic, 1 / sl, -ic / sl))
def one(n):
    P = [(*exp(t), *x) for sc, t, *x in sorted(PT[n], reverse=True)[:24] if t in C and (pool == 'all' or dec[t])]; s, u = cmerge.merge(*exp(n), P, mc) if len(C[n][0]) else ('', 0.); return n, s, u, len(P)
todo = [n for n in ids if n in C]
with ThreadPoolExecutor(4) as ex: R = list(ex.map(one, todo, chunksize=20))
tm = time.time() - t1; nb = sum(len(v[0]) for v in C.values())
with open(f'm{mc}_{pool}_{direc}.fa', 'w') as o:
    for n, s, u, k in R: o.write(f'>{n}\n{s}\n')
pickle.dump({n: u for n, s, u, k in R}, open(f'm{mc}_{pool}_{direc}.cov.pkl', 'wb')); print(f'MERGE max {mc}, {pool} partners, {direc}: reading calls {tload:.1f} s, merging {tm:.1f} s, {len(R)} reads {nb/1e6:.1f} Mb, mean partners per base {np.average([u for _,_,u,_ in R], weights=[max(1,len(s)) for _,s,_,_ in R]):.2f}, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f} GB', flush=True)
