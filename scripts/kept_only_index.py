"""Closed loop test: index every read (all) vs only reads triage keeps (kept; the decision after each block's search sets what joins the bank, as in the release --index-chosen-only). KPC2 31,422 reads, cached v4 run-once vectors, blocks of 100, release index. usage: run.py all|kept D"""
import os, sys, time, pickle, resource, numpy as np
R = os.path.expanduser('~/rawsamble_work/'); sys.path.insert(0, R + 'pylibs'); sys.path.insert(0, os.path.expanduser('~/nirai')); import faiss, nirai.seeder as SD
from nirai.triage import read_paf, StreamTriage
mode, D = sys.argv[1], int(sys.argv[2]); faiss.omp_set_num_threads(12); PD = R + 'kpc2_pool/'; names, _, _ = read_paf(PD + 'online.paf'); EM, NS = pickle.load(open(PD + 'moves/emb_run_once_31422.pkl', 'rb'))
class Prox:
    ts = ta = 0.
    def __init__(s, h): s.h = h
    def search(s, x, k): t = time.time(); r = s.h.search(x, k); s.ts += time.time() - t; return r
    def add(s, x): t = time.time(); s.h.add(x); s.ta += time.time() - t
class Fk:
    def __init__(s, n, e): s.n = n; s.e = e
    def __len__(s): return s.n
sd = SD.Seeder(threads=4); px = sd._faiss = Prox(sd._faiss); sd._embed = lambda f: f.e; st = StreamTriage(D); ch = []; recs = {}; prog = []; t0 = time.time()
for b in range(0, len(names), 100):
    nm = names[b:b+100]; box = []
    def decide(r): box.extend(c for _, c in st.push(nm, sd.qlen, r)); return list(box)
    r = sd.add_reads(nm, [Fk(NS[n], (EM[n].astype(np.float32), np.arange(len(EM[n]), dtype=np.int64) * 480 + 1000)) for n in nm], index=decide if mode == 'kept' else None)
    if mode != 'kept': decide(r)
    recs.update(r); ch += box; prog.append(px.ts + px.ta)
ch = np.array(ch); N = len(names); W = np.array([NS[n] for n in names]); T = {}
for l in open(PD + 'truth_bc.paf'):
    c = l.split('\t')
    if c[5] == 'chromosome' and c[0] not in T: T[c[0]] = (c[4], int(c[7]), int(c[8]))
ix = {n: i for i, n in enumerate(names)}; s = np.array([T[n][0] if n in T else '*' for n in names]); a = np.array([T[n][1] if n in T else -1 for n in names]); e = np.array([T[n][2] if n in T else -1 for n in names]); m = a >= 0; hit = tot = rep = ok = 0
for i in np.flatnonzero(m):
    B = i // 100 * 100; ov = np.minimum(e[:B], e[i]) - np.maximum(a[:B], a[i]); tr = set(np.flatnonzero(ch[:B] & m[:B] & (s[:B] == s[i]) & (ov >= 500))); g = {ix[x[0]] for x in recs[names[i]]}; g = {j for j in g if ch[j] and m[j]}
    hit += len(g & tr); tot += len(tr); rep += len(g); ok += sum(1 for j in g if s[j] == s[i] and min(e[i], e[j]) > max(a[i], a[j]))
pickle.dump(dict(names=names, ch=ch, recs=recs), open(f'idx_{mode}{D}.pkl', 'wb'))
print(f'{mode} D={D}: index {(px.ts+px.ta)/N*1e3:.1f} ms/read (last 1000 reads {(prog[-1]-prog[-11])/1000*1e3:.1f}), stored windows {sd.n/1e6:.2f} M, peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.1f} GB; kept {100*ch.mean():.1f}% of reads, {100*W[ch].sum()/W.sum():.1f}% of samples; true overlaps with earlier KEPT reads found {100*hit/tot:.1f}% (precision {100*ok/max(rep,1):.1f}%); loop {time.time()-t0:.0f} s', flush=True)
