"""Is one faiss search per 400-read block identical to one search per read? Runs the release Seeder on the first N melb2 reads; at every block, compares neighbour indices and similarities of the block search with per-read searches on the same bank. Prints counts of differing indices and the largest similarity difference."""
import os, sys, numpy as np, pod5, torch
sys.path.insert(0, os.path.expanduser('~/nirai')); sys.path.append(os.path.expanduser('~/rawsamble_work/pylibs')); from nirai.seeder import Seeder
N = int(sys.argv[1]) if len(sys.argv) > 1 else 4000; torch.set_num_threads(4)
s = Seeder(run_once=False, threads=4); orig = s._search; st = dict(q=0, idx_diff=0, rows_diff=0, maxd=0.0, calls=0)
def chk(E):
    D, I = orig(E); off = np.r_[0, np.cumsum(lens)]; st['calls'] += 1
    for k in range(len(lens)):
        if lens[k] == 0: continue
        d, i = orig(np.ascontiguousarray(E[off[k]:off[k + 1]])); db, ib = D[off[k]:off[k + 1]], I[off[k]:off[k + 1]]
        st['q'] += len(d); st['rows_diff'] += int((i != ib).any(1).sum()); st['idx_diff'] += int((i != ib).sum()); st['maxd'] = max(st['maxd'], float(np.abs(d - db).max()))
    return D, I
s._search = chk; embed = s._embed; lens = []
def emb(sig): r = embed(sig); lens.append(len(r[0])); return r
s._embed = emb
names, sigs = [], []; done = 0
with pod5.Reader(os.path.expanduser('~/rawsamble_work/melb2/fc50k/stream/sorted.pod5')) as rd:
    for rec in rd.reads():
        names.append(str(rec.read_id)); sigs.append(rec.signal.astype(np.float32))
        if len(sigs) == 400:
            lens.clear(); s.cur = None; s.add_reads(names, sigs); done += 400; names, sigs = [], []
        if done >= N: break
print(st, 'BATCH_EQ_DONE')
