"""Stack as the basecaller on KEPT vs SKIPPED reads vs Dorado fast (startup subtracted). (derived from nirai_vs_fast_bench.py) Head to head: Dorado fast on every read vs the Nirai chain (gate -> overlap pass + triage -> Dorado fast on kept reads) and Stack on skipped reads.
Time, CPU time, peak RAM and CPU package energy (RAPL) per stage. Run with: taskset -c 0-3 python3 nirai_vs_fast_bench.py  (4 cores; CPU only; strep mix r6, first N reads)."""
import os, sys, time, glob, pickle, subprocess, re, numpy as np, torch, pod5
sys.path.insert(0, os.path.expanduser('~/rawsamble_work/pylibs')); sys.path.insert(0, os.path.expanduser('~/nirai'))
import nirai.seeder as SD, nirai.stack as ST
from nirai.triage import triage
from nirai.gate_cnn import load_cnn_gate
from nirai.gate import CalibratedGate
torch.set_num_threads(4)
N = int(os.environ.get('N', 6000)); D = int(os.environ.get('D', 5)); R0 = os.path.expanduser('~/rawsamble_work/'); MD = R0 + 'strepmix/'; WD = MD + 'bench/'; os.makedirs(WD, exist_ok=True)
DORADO = R0 + 'dorado_dl/bin/bin/dorado'; MODEL = R0 + 'dorado_dl/models/dna_r10.4.1_e8.2_400bps_fast@v5.2.0'
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_stack_on_kept.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
RAPL = '/sys/class/powercap/intel-rapl:0/'; MAXE = int(open(RAPL + 'max_energy_range_uj').read())
def energy(): return int(open(RAPL + 'energy_uj').read())
def hwm(): return int([l for l in open('/proc/self/status') if l.startswith('VmHWM')][0].split()[1]) / 1024   # MB
class Stage:
    def __init__(s, name): s.name = name; s.r = None
    def __enter__(s):
        open('/proc/self/clear_refs', 'w').write('5'); s.t = time.time(); s.c = os.times(); s.e = energy(); return s
    def __exit__(s, *a):
        e = (energy() - s.e) % MAXE / 1e6; t = time.time() - s.t; c = os.times(); cpu = (c.user + c.system + c.children_user + c.children_system) - (s.c.user + s.c.system + s.c.children_user + s.c.children_system)
        s.r = dict(name=s.name, wall=t, cpu=cpu, energy=e, ram=hwm()); IDLE_E = globals().get('IDLE_W', 0) * t
        P(f'  [{s.name}] wall {t:.1f} s, cpu {cpu:.1f} core-s, package energy {e:.0f} J (above idle {e - IDLE_E:.0f} J), peak RAM of this process {s.r["ram"]:.0f} MB')
        RES[s.name] = s.r
RES = {}
# ---- data: first N reads of the strep mix in mix order (S. dysgalactiae abundant + S. pyogenes rare), raw signals
M = pickle.load(open(MD + 'mix_r6.pkl', 'rb')); names = M['names'][:N]; org = M['org']; fq = M['fq']
pods = ((R0 + 'varied/MMC234_DYSG/raw/**/*.pod5', 'D'), (R0 + 'rdh275/raw/**/*.pod5', 'R')); raw = {}; scale = {}
for pat, tg in pods:
    sel = {n for n in names if org[n] == tg}
    for f in sorted(glob.glob(pat, recursive=True)):
        with pod5.Reader(f) as rd:
            have = [i for i in map(str, rd.read_ids) if i in sel]
            for rec in (rd.reads(selection=have) if have else []): raw[str(rec.read_id)] = rec.signal.astype(np.int16); scale[str(rec.read_id)] = float(rec.calibration.scale)
names = [n for n in names if n in raw]; N = len(names); tot_samples = sum(len(raw[n]) for n in names)
P(f'\n=== Nirai vs Dorado fast, strep mix r6 first {N} reads: {tot_samples/1e6:.1f} M samples (~{tot_samples/12.5/1e6:.1f} Mb), 4 cores (taskset), D={D} ===')
def mk_pod5(ids, path):
    if os.path.exists(path): os.remove(path)
    open(path + '.ids', 'w').write('\n'.join(ids) + '\n')
    src = [f for pat, _ in pods for f in sorted(glob.glob(pat, recursive=True))]; subprocess.run(['pod5', 'filter', *src, '--ids', path + '.ids', '--output', path, '--force-overwrite', '--missing-ok'], capture_output=True)
t = time.time(); e = energy(); time.sleep(30); IDLE_W = (energy() - e) % MAXE / 1e6 / (time.time() - t); P(f'idle package power {IDLE_W:.1f} W (30 s)')
def dorado(pod, tag):
    with Stage(f'dorado fast {tag}') as st:
        r = subprocess.run(['/usr/bin/time', '-f', 'MAXRSS %M', DORADO, 'basecaller', MODEL, pod, '--device', 'cpu', '--emit-fastq'], capture_output=True, text=True)
    st.r['ram_dorado'] = float(re.search(r'MAXRSS (\d+)', r.stderr).group(1)) / 1024; RES[f'dorado fast {tag}']['ram'] = st.r['ram_dorado']; open(WD + f'fast_{tag}.fq', 'w').write(r.stdout)
    P(f'     dorado process peak RAM {st.r["ram_dorado"]:.0f} MB, reads out {r.stdout.count(chr(10)) // 4}'); return r.stdout
# ---- A: Dorado fast on everything
# ---- gate
NP = 5000; g = load_cnn_gate(os.path.expanduser('~/nirai/nirai/data/gate_cnn_1.0s.pt'))
with Stage('Nirai gate (all reads)'):
    have = [n for n in names if len(raw[n]) >= NP]; W = np.stack([raw[n][:NP].astype(np.float32) * scale[n] for n in have])
    ref = g.run_reference(W[:500]); sc = g.score(W, ref, 'native'); score = dict(zip(have, sc)); cg = CalibratedGate(keep=0.98, anchor='median', offset_warmup=3000); dec = {}
    for n in names:
        for r, s_, d in cg.push(n, score.get(n, float('nan'))): dec[r] = d
    for r, s_, d in cg.flush(): dec[r] = d
keep = np.array([dec.get(n, 'basecall') != 'skip' for n in names]); P(f'     gate: scored {len(have)} of {N} reads (>= 1 s); skipped {int((~keep).sum())} reads')
# ---- overlap pass (bank + search + chains) and triage
sd = SD.Seeder(threads=4, run_once=True); ch = {}
with Stage('Nirai overlap pass + triage'):
    for b in range(0, N, 400): ch.update(sd.add_reads_chains(names[b:b + 400], [raw[n].astype(np.float32) for n in names[b:b + 400]]))
    recs = {n: [(t_, int(lo / 12.5), int(hi / 12.5)) for (t_, S_, lo, hi, sl, ic) in ch[n] if S_ >= 1.0] for n in names}
    chosen = triage(names, sd.qlen, recs, D=D, length_correct=False, eligible=keep) & keep
kept_ids = [n for n, c in zip(names, chosen) if c]; ks = sum(len(raw[n]) for n in kept_ids)
P(f'     kept {len(kept_ids)} of {N} reads, {100*ks/tot_samples:.1f}% of samples (basecalled); gate removed {100*(1-sum(len(raw[n]) for n, k in zip(names, keep) if k)/tot_samples):.1f}% of samples before triage')
pickle.dump(dict(ch=ch, names=names, chosen=chosen), open(WD + 'chains_strep10k.pkl', 'wb'))
from nirai.stack import StackCaller
rev = {}
for q, lst in ch.items():
    for (t_, S_, lo, hi, sl, ic) in lst:
        if S_ >= 1.0 and sl: rev.setdefault(t_, []).append((q, S_, sl * lo + ic, sl * hi + ic, 1 / sl, -ic / sl))
caller = StackCaller(threads=4); caller.call_read(raw[names[0]][:8000].astype(np.float32), [])
cand = [n for n in names if org[n] == 'D' and 40000 <= len(raw[n]) <= 190000]; kept_set = set(kept_ids)
rng = np.random.default_rng(7); K = [cand[i] for i in rng.permutation(len(cand)) if cand[i] in kept_set][:80]; Sk = [cand[i] for i in rng.permutation(len(cand)) if cand[i] not in kept_set][:80]
P(f'  sets: {len(K)} KEPT and {len(Sk)} SKIPPED S. dysgalactiae reads (40-190k samples)')
one = WD + 'one.pod5'; mk_pod5(K[:1], one); r1 = dorado(one, 'startup (1 read)'); ST0 = RES['dorado fast startup (1 read)']
def ident(seqs):
    fa_ = WD + 'tmp.fa'
    with open(fa_, 'w') as o:
        for n, s_ in seqs.items():
            if s_: o.write(f'>{n}\n{s_}\n')
    paf = subprocess.run(['minimap2', '-cx', 'map-ont', '-t', '4', '--secondary=no', MD + 'CP149485.fa', fa_], capture_output=True, text=True).stdout; best = {}
    for l in paf.splitlines():
        f = l.split('\t'); nm = int([x for x in f[12:] if x.startswith('NM:i:')][0][5:])
        if f[0] not in best or int(f[10]) > best[f[0]][1]: best[f[0]] = (nm, int(f[10]))
    return 100 * (1 - sum(v[0] for v in best.values()) / max(1, sum(v[1] for v in best.values()))), len(best)
for lab, bb in (('KEPT', K), ('SKIPPED', Sk)):
    pl = {n: sorted([p for p in ch[n] if p[1] >= 1.0] + rev.get(n, []), key=lambda o: -o[1]) for n in bb}; bs = sum(len(raw[n]) for n in bb)
    with Stage(f'Stack {lab}') as st:
        res = {n: caller.call_read(raw[n].astype(np.float32), [(raw[p[0]].astype(np.float32), p[2], p[3], p[4], p[5]) for p in pl[n]]) for n in bb}
    calls = {n: v[0] for n, v in res.items()}; mp = np.mean([v[1]['mean_partners'] for v in res.values()])
    pp = WD + f'{lab}.pod5'; mk_pod5(bb, pp); f60 = dorado(pp, f'{lab} reads')
    fseq = {l[0][1:].split()[0]: l[1] for l in (f60.split('\n')[i:i + 4] for i in range(0, len(f60.split('\n')) - 3, 4))}
    S_ = RES[f'Stack {lab}']; F_ = RES[f'dorado fast {lab} reads']
    for key, unit in (('wall', 's'), ('cpu', 'core-s'), ('energy', 'J')):
        f_ = F_[key] - ST0[key]; P(f'  {lab} ({bs/1e6:.2f} M samples): {key} {unit}: Stack {S_[key]:.0f} vs Dorado fast {F_[key]:.0f} minus startup {ST0[key]:.0f} = {f_:.0f}  ->  Stack is {S_[key]/max(f_, 1e-9):.1f}x')
    a, b = ident(calls), ident(fseq); h = ident({n: fq[n].split(chr(10))[1] for n in bb})
    P(f'  {lab}: partners per window {mp:.2f}; identity Stack {a[0]:.2f}% ({a[1]} mapped), Dorado fast {b[0]:.2f}% ({b[1]} mapped), hac public {h[0]:.2f}%')
P('KEPTDONE')
