import os, sys, time, pickle, resource, pod5, torch
R = os.path.expanduser('~/rawsamble_work/'); sys.path.insert(0, R + 'pylibs'); sys.path.insert(0, os.path.expanduser('~/nirai'))
import faiss; torch.set_num_threads(4); faiss.omp_set_num_threads(4)
from nirai.seeder import Seeder, recs_from_chains
from nirai.triage import StreamTriage
t0 = time.time(); ids = [l.strip() for l in open(R + 'strepmix/bench/all.pod5.ids')]; sd = Seeder(threads=4); ch = {}; st = StreamTriage(5); dec = {}; tl = 0
with pod5.Reader(R + 'strepmix/bench/all.pod5') as rd:
    for k in range(0, len(ids), 100):
        t = time.time(); nm = ids[k:k + 100]; S = {str(r.read_id): r.signal for r in rd.reads(selection=nm)}; tl += time.time() - t; c = sd.add_reads_chains(nm, [S[n] for n in nm]); ch.update(c); dec.update(st.push(nm, sd.qlen, recs_from_chains(c, sd.nsamples)))
print(f'SEEDER {time.time()-t0:.1f} s (of which reading signal {tl:.1f}), peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f} GB, reads kept {sum(dec.values())}/{len(ids)}')
pickle.dump((ids, ch, dec, sd.nsamples), open('chains.pkl', 'wb'))
