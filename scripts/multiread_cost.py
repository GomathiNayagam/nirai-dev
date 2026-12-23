"""Multi-read basecaller (Nirai 'stack' arm), stage 2: train on REAL DTW alignments and give the model the DTW cost of every read as an input.
Reuses the data loading and helpers of multiread_poc.py (melb2 labels, 80-base loci, T=1000 samples per read, held-out last quarter of chromosome_1).
Modes (env MODE):
  GEN   build a training set of loci whose partner reads are aligned by banded DTW from a noisy coarse start (normal sd 400 samples, like the seeder's start error;
        10% of partners are DECOYS: a random stretch of an unrelated read, like a false seeder overlap). Env GEN_N, GEN_PROCS, DATA_OUT (npz).
  TRAIN fine-tune from the jitter-trained model n4j (env INIT) on that set. Env COST=1 gives the model the cost (and a backbone flag) of every read; COST=0 is the same model with the cost hidden
        (ablation, same data, same steps). Env STEPS, DATA_IN, MODEL_OUT, TAG.
  EVAL  test models on saved seeder-anchored stacks (items pickles from multiread_poc.py with ITEMS_OUT). Env ITEMS (comma list), MODELS (name:path:cost,...).
Cost model: per read, features [(cost-0.4)/0.1, is_backbone]. They add a learned vector to the read's frame features and set a learned weight (0..1) for the weighted mean and the max over reads.
usage: MODE=GEN|TRAIN|EVAL multiread_cost.py"""
import os, sys
_src = open(os.path.expanduser('~/thusumbu_repo/scripts/multiread_poc.py')).read()
exec(compile(_src[:_src.index('class Net(nn.Module):')], 'multiread_head', 'exec'), globals())
import ctypes, multiprocessing as mp
MODE = os.environ.get('MODE', 'TRAIN'); DEC = 3; SLK = 1600; ERR0 = 1200
lib = ctypes.CDLL(os.path.expanduser('~/rawsamble_work/signal_poc/libdtw.so')); lib.dtw_band.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p]
def robust(x): m = np.median(x); return m, 1.4826 * np.median(np.abs(x - m)) + 1e-6
def dec_(x): n = len(x) // DEC; return x[:n * DEC].reshape(n, DEC).mean(1).astype(np.float32)
def dtw_align(rb, rk, sb0, sb1, rr, decoy=False):
    """align read rk to the window [sb0, sb1) of backbone rb by banded DTW; -> (signal on the T grid, cost, error in bases or 99) or None"""
    n = sb1 - sb0; A = sig[rb][sb0:sb1].astype(np.float32); ma, sda = robust(A); ad = dec_((A - ma) / sda)
    ub, okb, bsb = R[rb][0], R[rb][1], R[rb][2]; uk, okk, bsk = R[rk][0], R[rk][1], R[rk][2]
    g = np.linspace(sb0, sb1 - 1, T); x = np.interp(g, bsb[okb].astype(np.float64), ub.astype(np.float64)); truth = np.interp(x, uk.astype(np.float64), bsk[okk].astype(np.float64))
    covers = not (truth[0] < 0 or truth[-1] > len(sig[rk]) - 1 or not (0.4 * T < truth[-1] - truth[0] < 3 * T))
    if decoy: start = int(rr.integers(0, max(1, len(sig[rk]) - n)))
    else:
        if not covers: return None
        start = int(truth[0] + np.clip(rr.normal(0, 400), -1500, 1500))
    s0 = max(0, start - SLK); seg = sig[rk][s0:s0 + int(1.3 * n) + 2 * SLK].astype(np.float32)
    if len(seg) < n // 2: return None
    mb, sdb = robust(seg); bd = dec_((seg - mb) / sdb); Bd = int((ERR0 + 0.15 * n) // DEC); jp = np.full(len(ad), -1, np.float32); tot = ctypes.c_float()
    if lib.dtw_band(ad.ctypes.data, len(ad), bd.ctypes.data, len(bd), SLK // DEC, Bd, ctypes.c_float(0.3), jp.ctypes.data, ctypes.byref(tot)) != 0: return None
    good = jp >= 0
    if good.sum() < 20: return None
    tt = np.arange(n); jj = np.interp(tt / DEC, np.flatnonzero(good) + 0.5, jp[good] * DEC + DEC / 2); sk = s0 + np.interp(np.linspace(0, n - 1, T), tt, jj)
    if sk[0] < 0 or sk[-1] > len(sig[rk]) - 1: return None
    return np.interp(sk, np.arange(len(sig[rk])), sig[rk].astype(np.float32)).astype(np.float32), tot.value / len(ad), (float(np.median(np.abs(sk - truth)) / 12.5) if covers else 99.0)
def gen_one(seed):
    rr = np.random.default_rng(seed)
    while True:
        a = RN[rr.integers(len(RN))]; u, ok, bs, st, ch = R[a]; lo, hi = (u[0], u[-1]) if st == '+' else (-u[-1], -u[0])
        if hi - lo < L + 10: continue
        p = int(rr.integers(lo, hi - L))
        if in_test(ch, p - 800) or in_test(ch, p + L + 800) or 'N' in REF[ch][p:p + L]: continue
        rg = seg_range(a, p)
        if rg is None: continue
        xb = sig[a][rg[0]:rg[1]].astype(np.float32); X = [np.interp(np.linspace(0, len(xb) - 1, T), np.arange(len(xb)), xb).astype(np.float32)]; C = [0.0]; E = [0.0]
        cands = list({r for r in covering(ch, st, p) if r != a}); rr.shuffle(cands)
        for r in cands[:14]:
            if len(X) == 4: break
            decoy = rr.random() < 0.10
            if decoy: r = RN[rr.integers(len(RN))]
            if r == a: continue
            o = dtw_align(a, r, *rg, rr, decoy)
            if o is not None: X.append(o[0]); C.append(o[1]); E.append(o[2])
        if len(X) == 4: return np.stack(X).astype(np.float16), np.array(C, np.float32), np.array(E, np.float32), tgt(ch, st, p)
class NetC(nn.Module):
    def __init__(s, usecost, wd=1):   # wd = width factor: all layer widths times wd (wd=2 gives about 4x the parameters)
        super().__init__(); s.usecost = usecost; a, b, c = 32 * wd, 64 * wd, 128 * wd; s.enc = nn.Sequential(nn.Conv1d(1, a, 9, 1, 4), nn.BatchNorm1d(a), nn.GELU(), nn.Conv1d(a, b, 9, 2, 4), nn.BatchNorm1d(b), nn.GELU(), nn.Conv1d(b, c, 9, 2, 4), nn.BatchNorm1d(c), nn.GELU())
        s.fuse = nn.Linear(2 * c, c); s.rnn = nn.GRU(c, c, 2, batch_first=True, bidirectional=True); s.out = nn.Linear(2 * c, 5)
        s.cemb = nn.Linear(2, c); s.cw = nn.Sequential(nn.Linear(2, 16), nn.GELU(), nn.Linear(16, 1)); nn.init.zeros_(s.cemb.weight); nn.init.zeros_(s.cemb.bias); nn.init.zeros_(s.cw[2].weight); nn.init.constant_(s.cw[2].bias, 4.0)   # start = plain model (weight sigmoid(4)=0.98)
    def forward(s, x, m, cf):   # x [B,N,T], m [B,N] valid, cf [B,N,2] cost features
        b, n, t = x.shape; fv = s.enc(x[m][:, None, :]); f = torch.zeros(b, n, fv.shape[1], fv.shape[2]); f[m] = fv; mm = m[:, :, None, None]
        if s.usecost:
            f = f + s.cemb(cf)[:, :, :, None]; w = torch.sigmoid(s.cw(cf))[:, :, :, None]   # [B,N,1,1]
        else: w = torch.ones(b, n, 1, 1)
        wm = w * mm; mean = (f * wm).sum(1) / wm.sum(1).clamp(min=1e-3); mx = (f * w).masked_fill(~mm, -1e4).max(1).values
        h = F.gelu(s.fuse(torch.cat([mean, mx], 1).transpose(1, 2))); h, _ = s.rnn(h); return s.out(h).log_softmax(-1)
def cfeat(C, usecost):   # C [N,4] costs (backbone 0) -> [N,4,2]
    f = np.zeros(C.shape + (2,), np.float32); f[:, 0, 1] = 1.0
    if usecost: f[:, 1:, 0] = (C[:, 1:] - 0.4) / 0.1
    return f
def decode_(lp):
    out = []
    for s_ in lp.argmax(-1).numpy():
        prev = 0; o = []
        for c in s_:
            if c != prev and c != 0: o.append(TS[c - 1])
            prev = c
        out.append(''.join(o))
    return out
def evaluate_(net, X, C, Y):
    """X [N,4,T] float32, C [N,4], Y [N,L] -> accuracy for the first n reads, n=1..4"""
    net.eval(); acc = {}; cf = torch.from_numpy(cfeat(C, net.usecost))
    with torch.no_grad():
        for n in range(1, 5):
            Xn = X.copy(); Xn[:, n:] = 0; M = torch.from_numpy(np.array([[True] * n + [False] * (4 - n)] * len(X))); pred = []
            for i in range(0, len(X), 100): pred += decode_(net(torch.from_numpy(Xn[i:i + 100]), M[i:i + 100], cf[i:i + 100]))
            ed = [edlib.align(p_, ''.join(TS[c - 1] for c in y), mode='NW')['editDistance'] for p_, y in zip(pred, Y)]; acc[n] = 1 - np.mean(ed) / L
    net.train(); return acc
if __name__ == '__main__':
    if MODE == 'GEN':
        N = int(os.environ.get('GEN_N', 40000)); procs = int(os.environ.get('GEN_PROCS', 14)); t0 = time.time(); res = []
        with mp.get_context('fork').Pool(procs) as pool:
            for i, r in enumerate(pool.imap_unordered(gen_one, range(1000, 1000 + N), chunksize=8)):
                res.append(r)
                if i % 1000 == 0: P(f'[{TAG}] gen {i}/{N} {time.time()-t0:.0f}s')
        np.savez(os.environ['DATA_OUT'], X=np.stack([r[0] for r in res]), C=np.stack([r[1] for r in res]), E=np.stack([r[2] for r in res]), Y=np.stack([r[3] for r in res]))
        E = np.concatenate([r[2][1:] for r in res]); P(f'[{TAG}] GEN_DONE {len(res)} loci in {time.time()-t0:.0f}s; partner error: median {np.median(E[E < 99]):.2f} bases, within 2 bases {100*np.mean(E <= 2):.0f}%, over 5 bases or decoy {100*np.mean(E > 5):.0f}%')
    elif MODE == 'TRAIN':
        torch.set_num_threads(TH); STEPS = int(os.environ.get('STEPS', 8000)); COST = os.environ.get('COST', '1') == '1'; d = np.load(os.environ['DATA_IN']); X, C, Y = d['X'], d['C'], d['Y']; N = len(X); rng = np.random.default_rng(0); torch.manual_seed(0)
        net = NetC(COST); P(f'[{TAG}] load {os.environ.get("INIT")}: ' + str(net.load_state_dict(torch.load(os.environ['INIT']), strict=False))); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=STEPS); t0 = time.time(); net.train()
        for step in range(STEPS):
            idx = rng.integers(N, size=B); xb = np.zeros((B, 4, T), np.float32); cb = np.zeros((B, 4), np.float32); mb = np.zeros((B, 4), bool)
            for k, i in enumerate(idx):
                n = int(rng.integers(1, 5)); perm = 1 + rng.permutation(3)[:n - 1]; sel = np.r_[0, perm]
                xb[k, :n] = X[i][sel]; cb[k, :n] = C[i][sel]; mb[k, :n] = True
            lp = net(torch.from_numpy(xb), torch.from_numpy(mb), torch.from_numpy(cfeat(cb, COST))); y = torch.from_numpy(Y[idx])
            loss = F.ctc_loss(lp.transpose(0, 1), y, torch.full((B,), lp.shape[1], dtype=torch.long), torch.full((B,), L, dtype=torch.long), blank=0, zero_infinity=True)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sch.step()
            if step % 200 == 0: P(f'[{TAG}] step {step} loss {loss.item():.3f} {time.time()-t0:.0f}s')
        torch.save(net.state_dict(), os.environ['MODEL_OUT']); P(f'[{TAG}] TRAIN_DONE')
    elif MODE == 'EVAL':
        for ip in os.environ['ITEMS'].split(','):
            items = pickle.load(open(ip, 'rb')); P(f'[{TAG}] items {ip}: {len(items)} loci (>=3 partners)')
            for spec in os.environ['MODELS'].split(','):
                name, path, cost = spec.split(':'); net = NetC(cost == '1'); net.load_state_dict(torch.load(path), strict=False)
                for sel in ('seeder-order', 'lowest-cost'):
                    Xs, Cs, Ys = [], [], []
                    for segs, y, c, e in items:
                        o = list(range(1, len(segs))) if sel == 'seeder-order' else list(1 + np.argsort(c[1:]))
                        o = [0] + o[:3]; Xs.append(np.stack([segs[j] for j in o])); Cs.append(np.array([c[j] for j in o], np.float32)); Ys.append(y)
                    a = evaluate_(net, np.stack(Xs), np.stack(Cs), np.stack(Ys)); P(f'[{TAG}] {os.path.basename(ip)} {name} ({sel}, first 3 partners): ' + ' '.join(f'n={k}: {100*v:.1f}%' for k, v in a.items()))
