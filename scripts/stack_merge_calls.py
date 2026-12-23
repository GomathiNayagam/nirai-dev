"""PoreOver-style late merging: every read is called ONCE on its own; each called base keeps its network probabilities; partner profiles are aligned to the backbone profile and combined per position (star consensus). No training, no raw-signal DTW.
Rules fixed before looking at results: gap 1.5, band 400 bases, partner ignored where < 60% of 100 neighbouring columns agree, backbone weight = partner weight = 1, bases weighted by probability."""
import os, sys, time, pickle, ctypes, hashlib, subprocess, numpy as np, torch
sys.path.insert(0, os.path.expanduser('~/rawsamble_work/pylibs')); sys.path.insert(0, os.path.expanduser('~/nirai')); import nirai.stack as ST
torch.set_num_threads(4); R = os.path.expanduser('~/rawsamble_work/'); W = R + 'stackmerge/'; REF = R + 'kpc2_truth/KPC2__202310/reference.fna'
lib = ctypes.CDLL(W + 'libpa.so'); lib.prof_align.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
TG = pickle.load(open(R + 'livetest/targets40.pkl', 'rb')); caller = ST.StackCaller(threads=4); caller.call_read(TG[0][1][:20000], []); net = caller._net_read
def ident(calls, tag):
    f = W + f'm_{tag}.fa'; open(f, 'w').write(''.join(f'>{n}\n{s}\n' for n, s in calls.items())); m = {}
    for l in subprocess.run(['minimap2', '-c', '-x', 'map-ont', '--secondary=no', REF, f], capture_output=True, text=True).stdout.split('\n'):
        c = l.split('\t')
        if len(c) > 11 and c[0] not in m: m[c[0]] = (int(c[9]), int(c[10]), int(c[3]) - int(c[2]))
    return 100 * sum(v[0] for v in m.values()) / max(1, sum(v[1] for v in m.values())), len(m), 100 * sum(v[2] for v in m.values()) / sum(len(s) for s in calls.values())
def single(sig, stride=900):   # one single-read pass -> (sample position of each base, profile [n,4])
    bb = ST.normalize(sig); S = ST.WIN; end = len(bb); ws = list(range(0, end - S + 1, stride)); 
    if not ws: return np.zeros(0), np.zeros((0, 4), np.float32)
    if end - S > ws[-1] + 100: ws.append(end - S)
    g = np.linspace(0, S - 1, ST.T); X = np.stack([np.interp(g, np.arange(S), bb[w:w + S]) for w in ws]).astype(np.float32)[:, None]; cf = torch.zeros(len(ws), 1, 2); cf[:, 0, 1] = 1; M = torch.ones(len(ws), 1, dtype=torch.bool); X = torch.from_numpy(X)
    with torch.no_grad(): P = torch.cat([net(X[i:i + 32], M[i:i + 32], cf[i:i + 32]) for i in range(0, len(ws), 32)]).exp().numpy()
    off = (S - stride) // 2; kb = [0] + [min(w + off + stride, end) for w in ws[:-1]] + [end]; pos = []; prof = []
    for k, w in enumerate(ws):
        a = P[k].argmax(1); st = np.flatnonzero((a != 0) & (a != np.r_[0, a[:-1]])); sp = w + (st + .5) * S / len(a); ok = (sp >= kb[k]) & (sp < kb[k + 1])
        pos.append(sp[ok]); prof.append(P[k][st[ok], 1:])
    q = np.concatenate(prof); return np.concatenate(pos), (q / q.sum(1, keepdims=True)).astype(np.float32)
def merge(bp, bq, parts, maxcov):
    n = len(bp); V = bq.copy(); D = np.zeros(n); cov = np.ones(n); used = np.zeros(n, int); ins = {}
    for pp, pq, lo, hi, sl, ic in parts:
        i0, i1 = np.searchsorted(bp, [lo, hi])
        if i1 - i0 < 50 or len(pp) < 50: continue
        c = np.searchsorted(pp, sl * bp[i0:i1] + ic).astype(np.int32); a = np.ascontiguousarray(bq[i0:i1]); o = np.zeros(i1 - i0, np.int32)
        if lib.prof_align(a.ctypes.data, len(a), pq.ctypes.data, len(pq), c.ctypes.data, 400, 1.5, o.ctypes.data) < 50: continue
        al = o >= 0; same = np.zeros(len(o)); same[al] = a[al].argmax(1) == pq[o[al]].argmax(1); sm = np.convolve(same, np.ones(101), 'same') / np.convolve(np.ones(len(o)), np.ones(101), 'same')
        use = (o != -2) & (sm >= 0.6) & (used[i0:i1] < maxcov); ix = np.flatnonzero(use); used[i0 + ix] += 1; cov[i0 + ix] += 1
        h = ix[al[ix]]; V[i0 + h] += pq[o[h]]; d = ix[~al[ix]]; D[i0 + d] += 1
        last = None                      # insertions: partner bases between two used aligned columns
        for x in ix:
            if o[x] < 0: continue
            if last is not None and o[x] - o[last] > 1 and x - last < 5:
                for r, j in enumerate(range(o[last] + 1, min(o[x], o[last] + 6))): ins.setdefault((i0 + last, r), np.zeros(5)); ins[(i0 + last, r)][:4] += pq[j]; ins[(i0 + last, r)][4] += 1
            last = x
    seq = []
    extra = {}
    for (i, r), v in ins.items():
        if v[4] > cov[i] / 2: extra.setdefault(i, []).append((r, 'ACGT'[int(v[:4].argmax())]))
    b = V.argmax(1); keep = D <= cov / 2
    for i in range(n):
        if keep[i]: seq.append('ACGT'[b[i]])
        if i in extra: seq += [c for _, c in sorted(extra[i])]
    return ''.join(seq), used.mean()
def main(src):
    if src == 'net': get = {}; t = time.time(); B = [single(sg) for _, sg, _ in TG]; tb = time.time() - t; t = time.time(); PR = [[(*single(p[0]), *p[1:]) for p in pt] for _, _, pt in TG]; tp = time.time() - t
    else: B, PR = pickle.load(open(W + 'dorado_prof.pkl', 'rb')); tb = tp = float('nan')
    seqs = {n: ''.join('ACGT'[k] for k in q.argmax(1)) for (n, _, _), (p, q) in zip(TG, B)}; a = ident(seqs, src + '_one'); print(f'{src}: single read {a[0]:.2f}% ({a[1]}/40, {a[2]:.0f}% of bases aligned); calling backbones {tb:.1f} s, all partners {tp:.1f} s', flush=True)
    for mc in (1, 2, 3, 8):
        t = time.time(); out = {}; u = []
        for (n, _, _), (p, q), pt in zip(TG, B, PR): out[n], k = merge(p, q, pt, mc); u.append(k)
        el = time.time() - t; a = ident(out, f'{src}_m{mc}'); print(f'{src}: merged with up to {mc} partners {a[0]:.2f}% ({a[1]}/40, {a[2]:.0f}% aligned), mean partners used {np.mean(u):.2f}, merge {el:.1f} s', flush=True)
if __name__ == '__main__':
    t = time.time(); c = {n: caller.call_read(sg, pt)[0] for n, sg, pt in TG}; el = time.time() - t; a = ident(c, 'stack'); print(f'current Stack {a[0]:.2f}% ({a[1]}/40, {a[2]:.0f}% aligned), {el:.1f} s, {sum(len(x[1]) for x in TG)/1e6:.1f} M samples', flush=True); main('net')
