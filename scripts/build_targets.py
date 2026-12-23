"""No-training test: does the CURRENT Stack model gain from more than 3 partners? KPC2 pooled stream (44x), seeder bank = first NBANK reads, targets = reads from the next 100 with >= 6 partners (S >= 1.0), 40-110k samples.
Configs: (max_partners, max_align): (3,3) shipped default; (3,8) align 8, use the 3 lowest-cost; (5,5); (8,8). Identity of the aligned part vs reference (minimap2). The model was trained with at most 3 partners per window, so 5/8 is an extrapolation."""
import os, sys, time, subprocess, numpy as np, torch, pod5
import nirai.stack as ST
from nirai.seeder import Seeder, partners_from_chains
torch.set_num_threads(4); K = os.path.expanduser('~/rawsamble_work/kpc2_pool/'); REF = os.path.expanduser('~/rawsamble_work/kpc2_truth/KPC2__202310/reference.fna'); NB = 6000; W = os.path.expanduser('~/rawsamble_work/livetest/')
rows = [l.split('\t') for l in open(K + 'order.tsv')][1:]; rows.sort(key=lambda r: int(r[1])); ids = [r[0] for r in rows[:NB + 500]]; sig = {}
with pod5.Reader(K + 'pooled.pod5') as rd:
    for r in rd.reads(selection=ids): sig[str(r.read_id)] = r.signal
sd = Seeder(threads=4); chains = {}
for k in range(0, NB, 100):
    nm = ids[k:k + 100]; chains.update(sd.add_reads_chains(nm, [sig[n] for n in nm]))
cn = ids[NB:NB + 500]; ch2 = {}
for k in range(0, 500, 100):
    nm = cn[k:k + 100]; ch2.update(sd.add_reads_chains(nm, [sig[n] for n in nm]))
chains.update(ch2); print('bank done', flush=True)
T = []
for n in cn:
    if 40000 <= len(sig[n]) <= 110000:
        P_ = partners_from_chains(chains, n, 1.0)
        if len(P_) >= 5: T.append((n, [(sig[p], lo, hi, sl, ic) for p, sc, lo, hi, sl, ic in P_ if p in sig]))
T = T[:40]; print('targets', len(T), 'median partners', np.median([len(t[1]) for t in T]), flush=True)
import pickle; pickle.dump([(n, sig[n], pt) for n, pt in T], open(W + 'targets40.pkl', 'wb')); print('cached targets', flush=True)
