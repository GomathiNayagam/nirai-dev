"""Where does the Nirai overlap pass spend its time? Same 10,000 strep reads, 4 cores (taskset), blocks of 400, per-stage timers."""
import os, sys, time, glob, pickle, collections, numpy as np, torch, pod5
sys.path.insert(0, os.path.expanduser('~/rawsamble_work/pylibs')); sys.path.insert(0, os.path.expanduser('~/nirai'))
import nirai.seeder as SD
torch.set_num_threads(4)
N = int(os.environ.get('N', 10000)); R0 = os.path.expanduser('~/rawsamble_work/'); MD = R0 + 'strepmix/'
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_frontend_profile.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
M = pickle.load(open(MD + 'mix_r6.pkl', 'rb')); names = M['names'][:N]; org = M['org']; raw = {}
for pat, tg in ((R0 + 'varied/MMC234_DYSG/raw/**/*.pod5', 'D'), (R0 + 'rdh275/raw/**/*.pod5', 'R')):
    sel = {n for n in names if org[n] == tg}
    for f in sorted(glob.glob(pat, recursive=True)):
        with pod5.Reader(f) as rd:
            have = [i for i in map(str, rd.read_ids) if i in sel]
            for rec in (rd.reads(selection=have) if have else []): raw[str(rec.read_id)] = rec.signal.astype(np.float32)
names = [n for n in names if n in raw]; N = len(names)
EF = int(os.environ.get('HNSW', 0)); sd = SD.Seeder(threads=4, run_once=True, hnsw_ef=EF or None)
HM = int(os.environ.get('HM', 0)); HC = int(os.environ.get('HC', 0))
if EF and (HM or HC):
    import faiss
    ix = faiss.IndexHNSWFlat(64, HM or 32, faiss.METRIC_INNER_PRODUCT); ix.hnsw.efConstruction = HC or 200; ix.hnsw.efSearch = EF; sd._faiss = ix
try:
    import faiss; fa = f'faiss {faiss.__version__}, omp threads {faiss.omp_get_max_threads()}, index {type(sd._faiss).__name__ if sd._faiss is not None else None}'
except Exception as e: fa = f'no faiss ({e})'
P(f'\\n=== front-end profile: {N} reads, {sum(len(raw[n]) for n in names)/1e6:.0f} M samples, 4 cores, run_once={sd.run_once}; HNSW efSearch {EF or 'off (exact)'}; {fa}; torch threads {torch.get_num_threads()} ===')
T = collections.defaultdict(float); C = collections.defaultdict(int)
def wrap(obj, attr, key):
    f = getattr(obj, attr)
    def g(*a, **k):
        t = time.perf_counter(); r = f(*a, **k); T[key] += time.perf_counter() - t; C[key] += 1; return r
    setattr(obj, attr, g)
_oa = sd._faiss.add
def _ta(E):
    t = time.perf_counter(); _oa(E); T['index add'] += time.perf_counter() - t
if sd._faiss is not None: sd._faiss.add = _ta
wrap(sd, '_embed', 'encoder (CNN over chunks)'); wrap(sd, '_search', 'bank search (inner product, K=10)')
SD.chain = (lambda f: (lambda *a, **k: (lambda t: (lambda r: (T.__setitem__('chaining (python line fit)', T['chaining (python line fit)'] + time.perf_counter() - t), r)[1])(f(*a, **k)))(time.perf_counter())))(SD.chain)
ch = {}; nch = 0; rows = []; t_all = time.perf_counter(); tb = 0
for b in range(0, N, 400):
    t0 = time.perf_counter(); before = dict(T); ch.update(sd.add_reads_chains(names[b:b + 400], [raw[n] for n in names[b:b + 400]])); dt = time.perf_counter() - t0
    e = T['encoder (CNN over chunks)'] - before.get('encoder (CNN over chunks)', 0); s_ = T['bank search (inner product, K=10)'] - before.get('bank search (inner product, K=10)', 0)
    rows.append((b, dt, e, s_, sd.n))
tot = time.perf_counter() - t_all
P('block (reads)  bank chunks   total s   encoder s   search s   other s')
for b, dt, e, s_, n in rows[::5] + [rows[-1]]: P(f'{b:>6}-{b+400:<6} {n:>10} {dt:>9.1f} {e:>11.1f} {s_:>10.1f} {dt-e-s_:>9.1f}')
other = tot - T['encoder (CNN over chunks)'] - T['bank search (inner product, K=10)']
P(f'index add {T["index add"]:.0f} s (M={HM or 32}, efConstruction={HC or 200})')
P(f'TOTAL {tot:.0f} s for {N} reads = {tot/N:.3f} s/read')
for k, v in sorted(T.items(), key=lambda kv: -kv[1]): P(f'  {k:<40} {v:7.1f} s  {100*v/tot:5.1f}%')
P(f'  everything else (votes in python, dict building, index add, pair loop) {other - T["chaining (python line fit)"]:.1f} s  {100*(other - T["chaining (python line fit)"])/tot:.1f}%   [chaining time is counted inside this python loop when listed above]')
P(f'bank chunks at end {sd.n}; chunks per read {sd.n/N:.0f}; first block {rows[0][1]:.1f} s vs last block {rows[-1][1]:.1f} s ({rows[-1][1]/rows[0][1]:.1f}x)')
if EF:
    from nirai.triage import triage
    E = pickle.load(open(MD + 'bench/chains_strep10k.pkl', 'rb'))['ch']
    def recs_of(c): return {n: [(t_, int(lo / 12.5), int(hi / 12.5)) for (t_, S_, lo, hi, sl, ic) in c[n] if S_ >= 1.0] for n in names}
    re_, rh = recs_of(E), recs_of(ch); pe = {(n, t_) for n in names for (t_, a, b) in re_[n]}; ph = {(n, t_) for n in names for (t_, a, b) in rh[n]}
    P(f'pairs with S>=1.0: exact {len(pe)}, HNSW {len(ph)}, found by both {len(pe & ph)} ({100*len(pe & ph)/len(pe):.1f}% of exact), HNSW only {len(ph - pe)}')
    ce = triage(names, sd.qlen, re_, D=5, length_correct=False); chh = triage(names, sd.qlen, rh, D=5, length_correct=False); ql = np.array([sd.qlen[n] for n in names], float)
    P(f'triage D=5 decisions: same for {100*(ce == chh).mean():.2f}% of reads; kept bases exact {100*ql[ce].sum()/ql.sum():.1f}% vs HNSW {100*ql[chh].sum()/ql.sum():.1f}%; differ on {int((ce != chh).sum())} reads')
P('PROFILEDONE')
