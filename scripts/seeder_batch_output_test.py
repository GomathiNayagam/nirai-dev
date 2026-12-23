"""End-to-end: reported overlaps with one search per block vs one search per read (old behaviour), first N melb2 reads, same encoder. Prints number of reads/overlaps that differ."""
import os, sys, numpy as np, pod5, torch
sys.path.insert(0, os.path.expanduser('~/nirai')); sys.path.append(os.path.expanduser('~/rawsamble_work/pylibs')); from nirai.seeder import Seeder
N = int(sys.argv[1]) if len(sys.argv) > 1 else 8000; torch.set_num_threads(4)
def run(per_read):
    s = Seeder(run_once=False, threads=4); lens = []; orig_e = s._embed; orig_s = s._search
    def emb(sig): r = orig_e(sig); lens.append(len(r[0])); return r
    def srch(E):
        if not per_read: return orig_s(E)
        off = np.r_[0, np.cumsum(lens)]; parts = [orig_s(np.ascontiguousarray(E[off[k]:off[k + 1]])) for k in range(len(lens)) if lens[k]]
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    s._embed = emb; s._search = srch; out = {}; names, sigs = [], []; done = 0
    with pod5.Reader(os.path.expanduser('~/rawsamble_work/melb2/fc50k/stream/sorted.pod5')) as rd:
        for rec in rd.reads():
            names.append(str(rec.read_id)); sigs.append(rec.signal.astype(np.float32))
            if len(sigs) == 400: lens.clear(); out.update(s.add_reads(names, sigs)); done += 400; names, sigs = [], []
            if done >= N: break
    return out
a = run(True); b = run(False)
nd = sum(1 for k in a if sorted(a[k]) != sorted(b[k])); tot = sum(len(v) for v in a.values())
print(f'reads {len(a)} overlaps(old) {tot} overlaps(new) {sum(len(v) for v in b.values())} reads with different overlap list {nd}', 'BATCH_OUT_DONE')
