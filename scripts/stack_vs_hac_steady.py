"""Same-setup timing: Nirai Stack vs Dorado fast vs Dorado hac on the SAME 80 KEPT and 80 SKIPPED strep reads (bench/KEPT.pod5, SKIPPED.pod5), 4 cores (taskset), CPU only, startup of each Dorado model subtracted
(1-read run of the same model). Stack partners come from the cached overlap pass (bench/chains_strep10k.pkl), so its time excludes the partner search (triage already paid it). RAPL package energy.
Run with: taskset -c 0-3 python3 stack_vs_hac.py"""
import os, sys, time, pickle, subprocess, re, numpy as np, torch, pod5
sys.path.insert(0, os.path.expanduser('~/rawsamble_work/pylibs')); sys.path.insert(0, os.path.expanduser('~/nirai'))
from nirai.stack import StackCaller
torch.set_num_threads(4)
R0 = os.path.expanduser('~/rawsamble_work/'); WD = R0 + 'strepmix/bench/'; DORADO = R0 + 'dorado_dl/bin/bin/dorado'; MODELS = {'fast': R0 + 'dorado_dl/models/dna_r10.4.1_e8.2_400bps_fast@v5.2.0', 'hac': R0 + 'dorado_dl/models/dna_r10.4.1_e8.2_400bps_hac@v6.0.0'}
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_stack_vs_hac_steady.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
RAPL = '/sys/class/powercap/intel-rapl:0/'; MAXE = int(open(RAPL + 'max_energy_range_uj').read()); energy = lambda: int(open(RAPL + 'energy_uj').read()); RES = {}
class Stage:
    def __init__(s, name): s.name = name
    def __enter__(s): s.t = time.time(); s.c = os.times(); s.e = energy(); return s
    def __exit__(s, *a):
        t = time.time() - s.t; c = os.times(); cpu = (c.user + c.system + c.children_user + c.children_system) - (s.c.user + s.c.system + s.c.children_user + s.c.children_system)
        RES[s.name] = dict(wall=t, cpu=cpu, energy=(energy() - s.e) % MAXE / 1e6); P(f'  [{s.name}] wall {t:.1f} s, cpu {cpu:.0f} core-s, package energy {RES[s.name]["energy"]:.0f} J')
C = pickle.load(open(WD + 'chains_strep10k.pkl', 'rb')); ch = C['ch']; rev = {}
NSET = int(os.environ.get('NSET', 300)); allr = {}
with pod5.Reader(WD + 'all.pod5') as rd0:
    for rec in rd0.reads(): allr[str(rec.read_id)] = len(rec.signal)
cand = [n for n in C['names'] if n in allr and 40000 <= allr[n] <= 190000 and ch.get(n)]; rg = np.random.default_rng(11); pick = [cand[i] for i in rg.permutation(len(cand))[:NSET]]
ids = {'SET%d' % NSET: pick}
open(WD + 'SET.pod5.ids', 'w').write('\n'.join(pick) + '\n'); subprocess.run(['pod5', 'filter', WD + 'all.pod5', '--ids', WD + 'SET.pod5.ids', '--output', WD + 'SET%d.pod5' % NSET, '--force-overwrite'], capture_output=True)
for q, lst in ch.items():
    for (t_, S_, lo, hi, sl, ic) in lst:
        if S_ >= 1.0 and sl: rev.setdefault(t_, []).append((q, S_, sl * lo + ic, sl * hi + ic, 1 / sl, -ic / sl))
need = set()
for k in ids:
    for n in ids[k]:
        need.add(n); need |= {p[0] for p in ch[n] if p[1] >= 1.0} | {p[0] for p in rev.get(n, [])}
raw = {}
with pod5.Reader(WD + 'all.pod5') as rd:
    have = [i for i in map(str, rd.read_ids) if i in need]
    for rec in rd.reads(selection=have): raw[str(rec.read_id)] = rec.signal.astype(np.float32)
P(f'\n=== Stack vs Dorado fast vs Dorado hac, same reads, 4 cores, {time.strftime("%F %T")} ===')
caller = StackCaller(threads=4); caller.call_read(next(iter(raw.values()))[:8000], [])
samples = {}; mp = {}
for k in ids:
    bb = ids[k]; samples[k] = sum(len(raw[n]) for n in bb)
    pl = {n: sorted([p for p in ch[n] if p[1] >= 1.0] + rev.get(n, []), key=lambda o: -o[1]) for n in bb}
    with Stage(f'Stack {k}'): res = {n: caller.call_read(raw[n], [(raw[p[0]], p[2], p[3], p[4], p[5]) for p in pl[n] if p[0] in raw]) for n in bb}
    mp[k] = np.mean([v[1]['mean_partners'] for v in res.values()]); open(WD + f'stackcalls_{k}.fa', 'w').write(''.join(f'>{n}\n{v[0]}\n' for n, v in res.items()))
    P(f'   {k}: {len(bb)} reads, {samples[k]/1e6:.2f} M samples, partners/window {mp[k]:.2f}')
def dorado(model, pod, tag):
    with Stage(tag):
        r = subprocess.run(['/usr/bin/time', '-f', 'MAXRSS %M', DORADO, 'basecaller', MODELS[model], pod, '--device', 'cpu', '--emit-fastq'], capture_output=True, text=True)
    open(WD + f'sv_{tag.replace(" ", "_")}.fq', 'w').write(r.stdout); P(f'     peak RAM {float(re.search(r"MAXRSS (\d+)", r.stderr).group(1))/1048576:.1f} GB, reads out {r.stdout.count(chr(10))//4}')
for model in ('fast', 'hac'):
    dorado(model, WD + 'one.pod5', f'{model} startup')
    for k in ids: dorado(model, WD + f'{k}.pod5', f'{model} {k}')
P('--- compute only (Dorado startup subtracted), per set')
for k in ids:
    s = samples[k] / 1e6; st = RES[f'Stack {k}']
    for model in ('fast', 'hac'):
        d = {m: RES[f'{model} {k}'][m] - RES[f'{model} startup'][m] for m in ('wall', 'cpu', 'energy')}
        P(f'  {k} ({s:.2f} M samples): Dorado {model}: {d["wall"]:.0f} s, {d["energy"]:.0f} J ({s/max(d["wall"],1e-9):.3f} M samples/s) | Stack {st["wall"]:.0f} s, {st["energy"]:.0f} J ({s/st["wall"]:.3f} M samples/s) -> Stack/Dorado {model}: time {st["wall"]/max(d["wall"],1e-9):.2f}x, energy {st["energy"]/max(d["energy"],1e-9):.2f}x')
P('SVHDONE')
