"""Stack efficiency tests without retraining, on 40 cached KPC2 targets (build_targets.py).
TEST 1 adaptive partners: per window compute the single-read call and the stacked call (3 partners); choose by single-read confidence; report identity vs share of windows stacked and estimated time.
TEST 2 DTW band / decimation: ST.ERR0 and ST.DEC changed, default call_read otherwise; identity and time."""
import os, sys, time, pickle, subprocess, numpy as np, torch
import nirai.stack as ST
torch.set_num_threads(4); W = os.path.expanduser('~/rawsamble_work/livetest/'); REF = os.path.expanduser('~/rawsamble_work/kpc2_truth/KPC2__202310/reference.fna')
TG = pickle.load(open(W + 'targets40.pkl', 'rb')); caller = ST.StackCaller(threads=4); caller.call_read(TG[0][1][:20000], []); NET = None
def ident(calls, tag):
    open(W + f'se_{tag}.fa', 'w').write(''.join(f'>{n}\n{s}\n' for n, s in calls.items()))
    out = subprocess.run(['minimap2', '-c', '-x', 'map-ont', '--secondary=no', REF, W + f'se_{tag}.fa'], capture_output=True, text=True).stdout.split('\n'); m = {}
    for l in out:
        c = l.split('\t')
        if len(c) > 11 and c[0] not in m: m[c[0]] = (int(c[9]), int(c[10]))
    return 100 * sum(a for a, b in m.values()) / max(1, sum(b for a, b in m.values())), len(m)
# ---------------- TEST 2: band and decimation
print('TEST 2: DTW band (ERR0) and decimation (DEC); 3 partners, stride 900', flush=True)
base = None
for err0, dec in ((1200, 3), (800, 3), (500, 3), (300, 3), (150, 3), (1200, 6), (500, 6)):
    ST.ERR0 = err0; ST.DEC = dec; t0 = time.time(); calls = {n: caller.call_read(sg, pt)[0] for n, sg, pt in TG}; el = time.time() - t0; a, m = ident(calls, f'b{err0}_{dec}')
    base = base or el; print(f'  ERR0 {err0} DEC {dec}: identity {a:.2f}% ({m}/40 mapped), {el:.1f} s ({el/base:.2f}x of default)', flush=True)
ST.ERR0 = 1200; ST.DEC = 3
# ---------------- TEST 1: adaptive use of partners
print('TEST 1: per-window choice between single-read call and stacked call (3 partners)', flush=True)
net = caller._net_read; S = ST.WIN; stride = 900; off = (S - stride) // 2; MAXP = 3; rec = {}; tm = dict(align=0.0, single=0.0, stack=0.0, nwin=0, nwin_p=0)
for n, sg, pt in TG:
    bb = ST.normalize(sg).astype(np.float32); end = len(bb); wins = []; s0 = 0
    while s0 + S <= end: wins.append(s0); s0 += stride
    if wins and end - S > wins[-1] + 100: wins.append(end - S)
    P = [(ST.normalize(a).astype(np.float32), lo, hi, sl, ic) for a, lo, hi, sl, ic in pt]; kb = [0] + [min(w + off + stride, end) for w in wins[:-1]] + [end]
    t0 = time.time(); R = []
    for w0 in wins:
        xb = bb[w0:w0 + S]; grid = np.interp(np.linspace(0, len(xb) - 1, ST.T), np.arange(len(xb)), xb).astype(np.float32); al = []
        for a, lo, hi, sl, ic in P:
            if len(al) >= MAXP: break
            if not (lo <= w0 and w0 + S <= hi): continue
            o = ST.align(bb, w0, w0 + S, a, sl * w0 + ic)
            if o is not None: al.append(o)
        al.sort(key=lambda o: o[1]); al = al[:MAXP]; X = np.zeros((1 + MAXP, ST.T), np.float32); X[0] = grid; cf = np.zeros((1 + MAXP, 2), np.float32); cf[0, 1] = 1.0; mk = np.zeros(1 + MAXP, bool); mk[0] = True
        for i, o in enumerate(al): X[1 + i] = o[0]; cf[1 + i] = ST.cost_features([o[1]])[1]; mk[1 + i] = True
        R.append((X, mk, cf, len(al)))
    tm['align'] += time.time() - t0
    X = torch.from_numpy(np.stack([r[0] for r in R])); Mk = torch.from_numpy(np.stack([r[1] for r in R])); CF = torch.from_numpy(np.stack([r[2] for r in R])); M1 = Mk.clone(); M1[:, 1:] = False
    with torch.no_grad():
        t0 = time.time(); l1 = torch.cat([net(X[i:i + 32], M1[i:i + 32], CF[i:i + 32]) for i in range(0, len(R), 32)]); tm['single'] += time.time() - t0
        t0 = time.time(); l3 = torch.cat([net(X[i:i + 32], Mk[i:i + 32], CF[i:i + 32]) for i in range(0, len(R), 32)]); tm['stack'] += time.time() - t0
    tm['nwin'] += len(R); tm['nwin_p'] += sum(r[3] > 0 for r in R); rec[n] = dict(wins=wins, kb=kb, l1=l1, l3=l3, np=[r[3] for r in R])
def stitch(r, choose):
    seq = []
    for k, w0 in enumerate(r['wins']):
        lp = r['l3'][k] if choose[k] else r['l1'][k]; prev = 0
        for f, c in enumerate(lp.argmax(-1).numpy()):
            if c != prev and c != 0 and r['kb'][k] <= w0 + (f + 0.5) * S / lp.shape[0] < r['kb'][k + 1]: seq.append(ST.BASES[c - 1])
            prev = c
    return ''.join(seq)
def conf(lp, kind):
    p = lp.exp(); mx = p.max(-1).values
    if kind == 'meanmax': return float(mx.mean())
    nb = lp.argmax(-1) != 0; return float(mx[nb].mean()) if nb.any() else 1.0
tw_al = tm['align'] / tm['nwin']; tw_s1 = tm['single'] / tm['nwin']; tw_s3 = tm['stack'] / tm['nwin']; full = tw_al + tw_s3
print(f"  per window: DTW+prep {tw_al*1000:.0f} ms, single-read net {tw_s1*1000:.0f} ms, stacked net {tw_s3*1000:.0f} ms ({tm['nwin']} windows, {100*tm['nwin_p']/tm['nwin']:.0f}% with a partner)", flush=True)
for name, ch in (('always single', lambda r: [False] * len(r['wins'])), ('always stack (partners where available)', lambda r: [x > 0 for x in r['np']])):
    a, m = ident({n: stitch(rec[n], ch(rec[n])) for n in rec}, 'ad_' + name[:6]); print(f'  {name}: identity {a:.2f}%', flush=True)
for kind in ('meanmax', 'nonblank'):
    allc = np.concatenate([[conf(r['l1'][k], kind) for k in range(len(r['wins']))] for r in rec.values()])
    for q in (0.2, 0.4, 0.6, 0.8):
        thr = float(np.quantile(allc, q)); calls = {}; ns = nt = 0
        for n, r in rec.items():
            ch = [(conf(r['l1'][k], kind) < thr) and r['np'][k] > 0 for k in range(len(r['wins']))]; calls[n] = stitch(r, ch); ns += sum(ch); nt += len(ch)
        a, m = ident(calls, f'ad_{kind}{q}'); frac = ns / nt; est = (tw_s1 + frac * full) / full
        print(f'  confidence={kind}, stack the least-confident {100*q:.0f}% of windows: identity {a:.2f}%, windows stacked {100*frac:.0f}%, estimated time {100*est:.0f}% of full stack (single pass for all + stack for those)', flush=True)
print('SEDONE')
