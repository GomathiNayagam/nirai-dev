"""Where does the release Seeder spend its time? Splits wall time into: encoder, exact search, index add, pair scoring (chain), and the rest (vote building in Python). Also counts queries, candidate pairs and pair_score calls, to explain why run-once's non-encoder part is slower.
usage: seeder_profile.py MODE [N]   MODE = windows | once; same reads and settings as seeder_timing_runonce.py (first N melb2 reads, 4 cores)."""
import os, sys, time, resource, numpy as np, pod5, torch
sys.path.insert(0, os.path.expanduser('~/nirai')); sys.path.append(os.path.expanduser('~/rawsamble_work/pylibs'))
import nirai.seeder as S
MODE = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 20000; torch.set_num_threads(4)
T = dict(enc=0.0, search=0.0, add=0.0, score=0.0); C = dict(queries=0, windows=0, score_calls=0, pairs_kept=0)
class W:
    def __init__(s, idx): s.i = idx
    def search(s, E, k): t = time.time(); r = s.i.search(E, k); T['search'] += time.time() - t; C['queries'] += len(E); return r
    def add(s, E): t = time.time(); s.i.add(E); T['add'] += time.time() - t
_ps = S.pair_score
def ps(*a, **k):
    t = time.time(); r = _ps(*a, **k); T['score'] += time.time() - t; C['score_calls'] += 1; C['pairs_kept'] += r is not None; return r
S.pair_score = ps
sd = S.Seeder(run_once=(MODE == 'once'), threads=4)
if sd._faiss is None: raise SystemExit('faiss missing')
sd._faiss = W(sd._faiss); orig = sd._embed
def timed(sig): t = time.time(); r = orig(sig); T['enc'] += time.time() - t; C['windows'] += len(r[1]); return r
sd._embed = timed
names, sigs = [], []; done = 0; t0 = time.time(); nb = 0; nrep = 0
with pod5.Reader(os.path.expanduser('~/rawsamble_work/melb2/fc50k/stream/sorted.pod5')) as rd:
    for rec in rd.reads():
        names.append(str(rec.read_id)); sigs.append(rec.signal.astype(np.float32)); nb += len(rec.signal) / 12.5
        if len(sigs) == 400:
            r = sd.add_reads(names, sigs); nrep += sum(len(v) for v in r.values()); done += len(sigs); names, sigs = [], []
        if done + len(sigs) >= N: break
if sigs: r = sd.add_reads(names, sigs); nrep += sum(len(v) for v in r.values()); done += len(sigs)
tot = time.time() - t0; rest = tot - sum(T.values())
print(f'MODE {MODE}: {done} reads, {nb/1e6:.1f} Mb, total {tot:.0f} s | ' + ' | '.join(f'{k} {v:.0f} s ({100*v/tot:.0f}%)' for k, v in T.items()) + f' | python vote building and other {rest:.0f} s ({100*rest/tot:.0f}%)')
print(f'counts: windows {C["windows"]}, search queries {C["queries"]}, pair_score calls {C["score_calls"]}, pairs kept {C["pairs_kept"]}, reported overlaps {nrep}, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.1f} GB')
print('PROFILE_DONE', MODE)
