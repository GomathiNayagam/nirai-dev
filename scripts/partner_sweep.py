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
caller = ST.StackCaller(threads=4); caller.call_read(sig[cn[0]][:20000], []); res = {}
for name, mp, ma in (('3 partners (default)', 3, 3), ('3 lowest-cost of 8 aligned', 3, 8), ('5 partners', 5, 5), ('8 partners', 8, 8), ('no partners', 3, 0)):
    t0 = time.time(); fa = open(W + 'ps_tmp.fa', 'w')
    for n, pt in T: fa.write(f'>{n}\n{caller.call_read(sig[n], pt if ma else [], max_partners=mp, max_align=max(ma, 1))[0]}\n')
    fa.close(); el = time.time() - t0; tot = sum(len(sig[n]) for n, _ in T)
    out = subprocess.run(['minimap2', '-c', '-x', 'map-ont', '--secondary=no', REF, W + 'ps_tmp.fa'], capture_output=True, text=True).stdout.split('\n'); m = {}
    for l in out:
        c = l.split('\t')
        if len(c) > 11 and c[0] not in m: m[c[0]] = (int(c[9]), int(c[10]))
    ident = 100 * sum(a for a, b in m.values()) / sum(b for a, b in m.values()); per = np.mean([100 * a / b for a, b in m.values()])
    print(f'{name}: pooled identity {ident:.2f}%, per-read mean {per:.2f}%, mapped {len(m)}/{len(T)}, {el:.0f} s ({tot/1e6/el:.3f} M samples/s)', flush=True)
print('PSDONE')
