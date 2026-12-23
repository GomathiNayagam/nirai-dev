"""Design test 1b: per-window top-k covering partners by seeder score (fixes test 1, which cut to top-k over the whole read). Uses cached triage-pass partners (stackcache_kleb_r6.pkl). Run with taskset -c 0-3."""
import os, sys, time, pickle, subprocess, numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.expanduser('~/nirai')); import nirai.stack as ST
torch.set_num_threads(4); MD = os.path.expanduser('~/rawsamble_work/strepmix/'); REF = os.path.expanduser('~/rawsamble_work/pairs_ref/kpc2.fa')
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_stack_design_int8.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
C = pickle.load(open(MD + 'stackcache_kleb_r6.pkl', 'rb')); names = list(C)[:int(os.environ.get('NB', 60))]
cal = ST.StackCaller(threads=4); cal.call_read(C[names[0]]['sig'][:5000], []); import copy, torch.nn as nn
net_fp = cal._net_read; net_q = torch.quantization.quantize_dynamic(copy.deepcopy(net_fp), {nn.Linear, nn.GRU}, dtype=torch.qint8); NET = [net_fp]; S = ST.WIN; BASES = ST.BASES
def call(sig, parts, stride, top):
    bb = ST.normalize(sig).astype(np.float32); end = len(bb); wins = []; s0 = 0
    while s0 + S <= end: wins.append(s0); s0 += stride
    if wins and end - S > wins[-1] + 100: wins.append(end - S)
    if not wins: return '', 0, 0
    Pn = sorted(parts, key=lambda p: -p[5])
    Pn = [(ST.normalize(p[0]).astype(np.float32), p[1], p[2], p[3], p[4]) for p in Pn]
    def one(w0):
        xb = bb[w0:w0 + S]; grid = np.interp(np.linspace(0, len(xb) - 1, ST.T), np.arange(len(xb)), xb).astype(np.float32); al = []
        for sg, lo, hi, sl, ic in Pn:
            if len(al) >= (top or 8): break
            if not (lo <= w0 and w0 + S <= hi): continue
            o = ST.align(bb, w0, w0 + S, sg, sl * w0 + ic)
            if o is not None: al.append(o)
        al.sort(key=lambda o: o[1]); al = al[:3]
        X = np.zeros((4, ST.T), np.float32); X[0] = grid; cf = np.zeros((4, 2), np.float32); cf[0, 1] = 1; m = np.zeros(4, bool); m[0] = True
        for i, o in enumerate(al): X[1 + i] = o[0]; cf[1 + i] = ST.cost_features([o[1]])[1]; m[1 + i] = True
        return X, m, cf, len(al)
    t = time.time()
    with ThreadPoolExecutor(4) as ex: R = list(ex.map(one, wins))
    ta = time.time() - t; t = time.time()
    X = torch.from_numpy(np.stack([r[0] for r in R])); M_ = torch.from_numpy(np.stack([r[1] for r in R])); CF = torch.from_numpy(np.stack([r[2] for r in R]))
    with torch.no_grad(): lp = torch.cat([NET[0](X[i:i + 32], M_[i:i + 32], CF[i:i + 32]) for i in range(0, len(R), 32)])
    tn = time.time() - t
    off = (S - stride) // 2; kb = [0] + [w + off + stride for w in wins[:-1]] + [end]; seq = []
    for k, w0 in enumerate(wins):
        prev = 0
        for f, c in enumerate(lp[k].argmax(-1).numpy()):
            if c != prev and c != 0 and kb[k] <= w0 + (f + 0.5) * S / lp.shape[1] < kb[k + 1]: seq.append(BASES[c - 1])
            prev = c
    return ''.join(seq), ta, tn, float(np.mean([r[3] for r in R]))
def score(c, tag):
    fa = MD + f'design3_{tag}.fa'
    with open(fa, 'w') as o:
        for n, s in c.items():
            if s: o.write(f'>{n}\n{s}\n')
    paf = subprocess.run(['minimap2', '-cx', 'map-ont', '-t', '4', '--secondary=no', REF, fa], capture_output=True, text=True).stdout; best = {}
    for l in paf.splitlines():
        f = l.split('\t'); nm = int([x for x in f[12:] if x.startswith('NM:i:')][0][5:])
        if f[0] not in best or int(f[10]) > best[f[0]][1]: best[f[0]] = (nm, int(f[10]))
    return 100 * (1 - sum(v[0] for v in best.values()) / max(1, sum(v[1] for v in best.values()))), len(best)
ARMS = [('SHIPPED fp32: stride 600, up to 8 aligned', 600, 0, 0), ('NEW fp32: stride 900, top 3 per window', 900, 3, 0), ('NEW int8: stride 900, top 3 per window', 900, 3, 1), ('NEW int8: stride 900, top 4 per window', 900, 4, 1), ('int8 only: stride 600, up to 8 aligned', 600, 0, 1)]
P(f'\n=== Stack design test: stride and top-3 alignment, {len(names)} reads, 4 cores, triage-pass partners (kleb_r6) ===')
for i, (lab, st, top, q) in enumerate(ARMS):
    NET[0] = net_q if q else net_fp
    calls = {}; ta = tn = ns = 0; mp = []
    for n in names:
        s, a, b, m = call(C[n]['sig'], C[n]['partners'], st, top); calls[n] = s; ta += a; tn += b; ns += len(C[n]['sig']); mp.append(m)
    idn, nm = score(calls, f'a{i}'); tot = ta + tn
    P(f'{lab:<44} identity {idn:.2f}% (mapped {nm}); partners/window {np.mean(mp):.2f}; time per 98k-sample read: align {ta/ns*98000:.2f} s + network {tn/ns*98000:.2f} s = {tot/ns*98000:.2f} s')
P('(Dorado fast, same 4 cores: 0.40 s per 98k-sample read; accuracy 90.2-90.4%)'); P('DESIGNSTRIDEDONE')
