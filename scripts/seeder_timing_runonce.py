"""End-to-end time of the release-repo Seeder (exact search, v4, S>=1.0) with and without run_once, on the first N melb2 reads in arrival order. Meant for 4 pinned cores and an 8 GB cap on an idle machine.
usage: seeder_timing_runonce.py MODE [N]   MODE = windows | once. Prints: total wall time, time inside the encoder, rest (search, voting, chain), peak memory, throughput in kb/s of signal-equivalent bases (samples/12.5), time at bank milestones.
Compare with Dorado fast on the same 20,000 reads (results/nirai_seeder_vs_dorado_melb2.txt: 1,071 s, 24.1 Mb)."""
import os, sys, time, resource, numpy as np, pod5, torch
sys.path.insert(0, os.path.expanduser('~/nirai')); sys.path.append(os.path.expanduser('~/rawsamble_work/pylibs')); from nirai.seeder import Seeder
RAPL = '/sys/class/powercap/intel-rapl:0/'; MAXE = int(open(RAPL + 'max_energy_range_uj').read()); IDLE_W = float(os.environ.get('IDLE_W', 0))
def energy(): return int(open(RAPL + 'energy_uj').read())
MODE = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 20000; torch.set_num_threads(4)
EF = int(os.environ.get('HNSW_EF', 0)) or None; s = Seeder(run_once=(MODE == 'once'), threads=4, hnsw_ef=EF); enc = [0.0]; orig = s._embed
def timed(sig): t = time.time(); r = orig(sig); enc[0] += time.time() - t; return r
s._embed = timed
names, sigs = [], []; nb = 0; e0 = energy(); t0 = time.time(); done = 0; mile = {}
with pod5.Reader(os.environ.get('POD5', os.path.expanduser('~/rawsamble_work/melb2/fc50k/stream/sorted.pod5'))) as rd:
    for rec in rd.reads():
        names.append(str(rec.read_id)); sigs.append(rec.signal.astype(np.float32)); nb += len(rec.signal) / 12.5
        if len(sigs) == 400:
            s.add_reads(names, sigs); done += len(sigs); names, sigs = [], []
            if done % 4000 == 0: mile[done] = time.time() - t0
        if done + len(sigs) >= N: break
if sigs: s.add_reads(names, sigs); done += len(sigs)
T = time.time() - t0; E = ((energy() - e0) % MAXE) / 1e6; print(f'package energy {E/1e3:.1f} kJ total, {max(E - IDLE_W * T, 0)/1e3:.1f} kJ above idle ({IDLE_W:.1f} W idle assumed), mean power {E/T:.1f} W (RAPL package counter: whole CPU, not only the 4 pinned cores)')
T = T; print(f'HNSW efSearch {EF}' if EF else 'exact search'); print(f'MODE {MODE}: {done} reads, {nb/1e6:.1f} Mb | total {T:.0f} s | encoder {enc[0]:.0f} s ({100*enc[0]/T:.0f}%) | rest {T-enc[0]:.0f} s | peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.1f} GB | {nb/1e3/T:.1f} kb/s')
print('cumulative seconds at reads:', ' '.join(f'{k}:{v:.0f}' for k, v in mile.items())); print('TIMING_DONE', MODE)
