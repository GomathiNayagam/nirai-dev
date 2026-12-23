"""Index-setting test on the pooled KPC2 stream (cached run-once embeddings, arrival order, blocks of 100, every read indexed, D=5, tau 0.25). usage: run_idx.py TAG STORAGE(flat|sq8) efC efS [N]"""
import os, sys, time, pickle, resource, numpy as np
sys.path.insert(0, os.path.expanduser('~/rawsamble_work/pylibs')); sys.path.insert(0, os.path.expanduser('~/nirai'))
import faiss, nirai.seeder as SD
from nirai.triage import read_paf, StreamTriage
faiss.omp_set_num_threads(12); PD = os.path.expanduser('~/rawsamble_work/kpc2_pool/'); W = os.path.dirname(os.path.abspath(__file__)) + '/'
tag, sto, efc, efs = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); names, _, _ = read_paf(PD + 'online.paf')
if len(sys.argv) > 5: names = names[:int(sys.argv[5])]
EM, NS = pickle.load(open(PD + 'moves/emb_run_once_31422.pkl', 'rb'))
if sto == "release": h = SD.Seeder()._faiss
elif sto == "flat": h = faiss.IndexHNSWFlat(64, 16, faiss.METRIC_INNER_PRODUCT)
else:
    h = faiss.IndexHNSWSQ(64, faiss.ScalarQuantizer.QT_8bit, 16, faiss.METRIC_INNER_PRODUCT)
    h.train(np.concatenate([EM[n] for n in names[:400] if len(EM[n])]).astype(np.float32))
print(type(h).__name__, h.hnsw.efConstruction, h.hnsw.efSearch, flush=True)
class Prox:
    ts = ta = 0.
    def search(s, x, k): t = time.time(); r = h.search(x, k); s.ts += time.time() - t; return r
    def add(s, x): t = time.time(); h.add(x); s.ta += time.time() - t
class Fk:
    def __init__(s, n, e): s.n = n; s.e = e
    def __len__(s): return s.n
sd = SD.Seeder(threads=4); px = sd._faiss = Prox(); sd._embed = lambda f: f.e; st = StreamTriage(5); ch = []; recs = {}; t0 = time.time(); prog = []
for b in range(0, len(names), 100):
    nm = names[b:b + 100]; r = sd.add_reads(nm, [Fk(NS[n], (EM[n].astype(np.float32), np.arange(len(EM[n]), dtype=np.int64) * 480 + 1000)) for n in nm])
    recs.update(r); ch += [c for _, c in st.push(nm, sd.qlen, r)]; prog.append((px.ts, px.ta))
N = len(names); kept = sum(NS[n] for n, c in zip(names, ch) if c) / sum(NS[n] for n in names); k = min(10, len(prog) - 1); last = [(a - b) / (k * 100) * 1e3 for a, b in zip(prog[-1], prog[-1 - k])]
pickle.dump(dict(names=names, ch=np.array(ch), recs=recs), open(W + f'idx_{tag}.pkl', 'wb'))
print(f'{tag:<12} search {px.ts/N*1e3:.1f} + add {px.ta/N*1e3:.1f} = {(px.ts+px.ta)/N*1e3:.1f} ms/read (last 1000 reads {sum(last):.1f}); loop {time.time()-t0:.0f} s; reads chosen {100*np.mean(ch):.1f}%, samples kept {100*kept:.1f}%; peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.1f} GB; chunks {h.ntotal}', flush=True)
