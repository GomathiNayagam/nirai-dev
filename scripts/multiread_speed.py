"""Nirai Stack, whole-read test: call WHOLE reads (not 80-base windows) with the multi-read model, using the seeder's partners and DTW, and measure accuracy against the reference.
Windows are fixed in SAMPLES (S=1200, about 96 bases) with a variable number of bases; targets are the reference bases of the window (variable length), CTC. Windows are tiled with stride S/2 and only the central half of each window's call
(by CTC frame position) is kept, so the pieces join without duplicates. Partners come from the frozen seeder v4 (exact search over a bank of all reads) with a coarse start from the chained matches; DTW aligns them; the model
uses the 3 partners with the lowest DTW cost. Comparison on the same stretches: the single-read model (same data and steps, always 1 read) and Dorado fast (the calls the labels came from).
Modes (env WMODE): GEN (env GEN_N, GEN_PROCS, DATA_OUT), TRAIN (env STEPS, DATA_IN, INIT, MODEL_OUT, NFIX=1 for the single-read model, THREADS), CALL (env DATA=kpc2 for K. pneumoniae with SEEDER bank of all reads, NREADS, SMIN, MODELS=name:path:cost:nmax,...).
-> results/nirai_multiread_poc.txt"""
import os, sys
sys.path.insert(0, os.path.expanduser('~/thusumbu_repo/scripts'))
from multiread_cost import *
import multiread_cost as mc
WMODE = os.environ.get('WMODE', 'CALL'); S = 1200; YMAX = 200; COMP = str.maketrans('ACGT', 'TGCA')
def win_target(r, s0, s1):
    """reference bases (in read direction) under the aligned bases of read r whose sample lies in [s0, s1): (ref lo, ref hi, sequence) or None"""
    u, ok, bs, st, ch = R[r]; b = bs[ok]; i0 = int(np.searchsorted(b, s0, 'left')); i1 = int(np.searchsorted(b, s1, 'left'))
    if i1 - i0 < 20: return None
    lo, hi = u[i0], u[i1 - 1]
    if st == '+': p, q = int(lo), int(hi) + 1; seq = REF[ch][p:q]
    else: p, q = int(-hi), int(-lo) + 1; seq = REF[ch][p:q][::-1].translate(COMP)
    return p, q, seq
def covering_range(ch, st, p, q):
    seen = set()
    for b in range(p // 500, q // 500 + 1): seen.update(r for r in IDX[(ch, st, b)] if R[r][3] == st)
    return seen
def gen_win(seed):
    rr = np.random.default_rng(seed)
    while True:
        a = RN[rr.integers(len(RN))]; u, ok, bs, st, ch = R[a]; b = bs[ok]
        if b[-1] - b[0] < S + 100: continue
        s0 = int(rr.integers(b[0], b[-1] - S)); s1 = s0 + S
        if s1 > len(sig[a]): continue
        tg = win_target(a, s0, s1)
        if tg is None or not (40 <= len(tg[2]) <= 190) or 'N' in tg[2]: continue
        p, q, seq = tg
        if in_test(ch, p - 800) or in_test(ch, q + 800): continue
        xb = sig[a][s0:s1].astype(np.float32); X = [np.interp(np.linspace(0, len(xb) - 1, T), np.arange(len(xb)), xb).astype(np.float32)]; C = [0.0]; E = [0.0]
        cands = list(covering_range(ch, st, p, q) - {a}); rr.shuffle(cands)
        for r in ([] if os.environ.get('SINGLE') else cands[:14]):
            if len(X) == 4: break
            decoy = rr.random() < 0.10
            if decoy: r = RN[rr.integers(len(RN))]
            if r == a: continue
            o = dtw_align(a, r, s0, s1, rr, decoy)
            if o is not None: X.append(o[0]); C.append(o[1]); E.append(o[2])
        if len(X) == (1 if os.environ.get('SINGLE') else 4):
            y = np.zeros(YMAX, np.int64); y[:len(seq)] = [TS.find(c) + 1 for c in seq]; return np.stack(X).astype(np.float16), np.array(C, np.float32), np.array(E, np.float32), y, len(seq)
def frames_decode(lp):
    """greedy CTC decode of one window: list of (frame, base)"""
    out = []; prev = 0
    for f, c in enumerate(lp.argmax(-1).numpy()):
        if c != prev and c != 0: out.append((f, TS[c - 1]))
        prev = c
    return out
def seeder_hits(back_ids, smin, tag):
    """partners of every backbone read from the frozen seeder v4: {read: [(score, partner, span lo, span hi, slope, intercept)]}; bank = all reads of `sig`, embeddings cached on disk"""
    sys.path.insert(0, os.path.expanduser('~/nirai')); sys.path.append(os.path.expanduser('~/rawsamble_work/pylibs'))
    import nirai.seeder as NS, faiss, pickle
    sd = NS.Seeder(threads=TH, run_once=True); SC = sd.score_scale; ids = list(sig); cache = os.path.expanduser(f'~/rawsamble_work/multiread/cache_{tag}'); os.makedirs(cache, exist_ok=True); t0 = time.time()
    if os.path.exists(cache + '/E.npy') and pickle.load(open(cache + '/ids.pkl', 'rb')) == ids:
        Eall = np.load(cache + '/E.npy'); rid = np.load(cache + '/rid.npy'); pos = np.load(cache + '/pos.npy')
    else:
        allE = []; rid = []; pos = []
        for i, r in enumerate(ids):
            E, cs = sd._embed(sig[r].astype(np.float32))
            if len(E): allE.append(E); rid += [i] * len(E); pos += [int(c) for c in cs]
            if i % 5000 == 0: P(f'[{TAG}] seeder encode {i}/{len(ids)} {time.time()-t0:.0f}s')
        Eall = np.ascontiguousarray(np.concatenate(allE), np.float32); rid = np.array(rid); pos = np.array(pos); np.save(cache + '/E.npy', Eall); np.save(cache + '/rid.npy', rid); np.save(cache + '/pos.npy', pos); pickle.dump(ids, open(cache + '/ids.pkl', 'wb'))
    fx = faiss.IndexFlatIP(64); fx.add(Eall); P(f'[{TAG}] seeder bank {fx.ntotal} windows from {len(ids)} reads ({time.time()-t0:.0f}s)'); idx_of = {r: i for i, r in enumerate(ids)}; hits = {}
    for n, a in enumerate(back_ids):
        E, cs = sd._embed(sig[a].astype(np.float32))
        if len(E) == 0: hits[a] = []; continue
        Dk, Ik = fx.search(np.ascontiguousarray(E, np.float32), NS.K); votes = collections.defaultdict(list)
        for q in range(len(cs)):
            gap = float(Dk[q, 0] - Dk[q, NS.K - 1])
            for rk in range(NS.RANK):
                t = Ik[q, rk]
                if t >= 0 and Dk[q, rk] >= NS.MIN_SIM and rid[t] != idx_of[a]: votes[int(rid[t])].append((int(cs[q]), int(pos[t]), float(Dk[q, rk]), gap))
        out = []
        for j, vv in votes.items():
            if len(vv) < 3: continue
            uu = {}
            for cq, ct, sm, g in vv:
                if g <= NS.CROWD_GAP: continue
                if (cq, ct) not in uu or sm > uu[(cq, ct)]: uu[(cq, ct)] = sm
            if len(uu) < 3: continue
            pts = np.array(sorted((x, y, sm) for (x, y), sm in uu.items()))[:40]; m = NS.chain(pts)
            if m.sum() < 3: continue
            c = pts[m]; Sc = float((c[:, 2] - NS.MIN_SIM).clip(0).sum()) * SC
            if Sc < smin: continue
            sl, ic = np.polyfit(c[:, 0], c[:, 1], 1) if len(c) > 2 and np.ptp(c[:, 0]) > 0 else (1.0, 0.0)
            out.append((Sc, ids[j], float(c[:, 0].min() - NS.CH // 2), float(c[:, 0].max() + NS.CH // 2), sl, ic))
        hits[a] = sorted(out, key=lambda o: -o[0])
        if n % 50 == 0: P(f'[{TAG}] seeder search {n}/{len(back_ids)} {time.time()-t0:.0f}s')
    return hits
if __name__ == '__main__':
    if WMODE == 'GEN':
        N = int(os.environ.get('GEN_N', 120000)); procs = int(os.environ.get('GEN_PROCS', 14)); t0 = time.time(); res = []
        with mp.get_context('fork').Pool(procs) as pool:
            for i, r in enumerate(pool.imap_unordered(gen_win, range(5000, 5000 + N), chunksize=8)):
                res.append(r)
                if i % 5000 == 0: P(f'[{TAG}] gen {i}/{N} {time.time()-t0:.0f}s')
        np.savez(os.environ['DATA_OUT'], X=np.stack([r[0] for r in res]), C=np.stack([r[1] for r in res]), E=np.stack([r[2] for r in res]), Y=np.stack([r[3] for r in res]), YL=np.array([r[4] for r in res]))
        P(f'[{TAG}] GEN_DONE {len(res)} windows in {time.time()-t0:.0f}s; mean bases per window {np.mean([r[4] for r in res]):.1f}')
    elif WMODE == 'TRAIN':
        torch.set_num_threads(TH); STEPS = int(os.environ.get('STEPS', 12000)); NFIX = int(os.environ.get('NFIX', 0)); ds_ = [np.load(f) for f in os.environ['DATA_IN'].split(',')]; X, C, Y, YL = [np.concatenate([d[k] for d in ds_]) for k in ('X', 'C', 'Y', 'YL')]; N = len(X); rng = np.random.default_rng(0); torch.manual_seed(0)
        net = NetC(True, int(os.environ.get('WIDTH', 1))); P(f'[{TAG}] width {os.environ.get("WIDTH", 1)}, parameters {sum(p_.numel() for p_ in net.parameters())}, windows {N}'); (P(f'[{TAG}] load {os.environ["INIT"]}: ' + str(net.load_state_dict(torch.load(os.environ['INIT']), strict=False))) if os.environ.get('INIT') else P(f'[{TAG}] from scratch')); LR = float(os.environ.get('LR', 1e-3)); opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS); t0 = time.time(); net.train()
        for step in range(STEPS):
            idx = rng.integers(N, size=B); xb = np.zeros((B, 4, T), np.float32); cb = np.zeros((B, 4), np.float32); mb = np.zeros((B, 4), bool)
            for k, i in enumerate(idx):
                n = NFIX or int(rng.integers(1, 5)); sel = np.r_[0, 1 + rng.permutation(3)[:n - 1]]; xb[k, :n] = X[i][sel]; cb[k, :n] = C[i][sel]; mb[k, :n] = True
            lp = net(torch.from_numpy(xb), torch.from_numpy(mb), torch.from_numpy(cfeat(cb, True)))
            loss = F.ctc_loss(lp.transpose(0, 1), torch.from_numpy(Y[idx]), torch.full((B,), lp.shape[1], dtype=torch.long), torch.from_numpy(YL[idx]), blank=0, zero_infinity=True)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sch.step()
            if step % 200 == 0: P(f'[{TAG}] step {step} loss {loss.item():.3f} {time.time()-t0:.0f}s')
        torch.save(net.state_dict(), os.environ['MODEL_OUT']); P(f'[{TAG}] TRAIN_DONE')
    elif WMODE == 'CALL':
        sys.path.insert(0, os.path.expanduser('~/nirai')); import nirai.stack as NSK, nirai.seeder as NSK_S
        KPm = os.environ.get('DATA') == 'kpc2'; NR = int(os.environ.get('NREADS', 200)); smin = float(os.environ.get('SMIN', 0.5)); rng = np.random.default_rng(77)
        fq = os.path.expanduser('~/rawsamble_work/kpc2_pool/moves/kpc2.fastq' if KPm else '~/rawsamble_work/melb2/moves/s50k.fastq'); dseq = {}
        cand = []
        for r in RN:
            u, ok, bs, st, ch = R[r]; b = bs[ok]
            if ch != CHR or (b[-1] - b[0]) < (2000 if not KPm else 3000) * 12 * 0.8 or len(sig.get(r, [])) == 0: continue
            lo, hi = (u[0], u[-1]) if st == '+' else (-u[-1], -u[0])
            if (not KPm or os.environ.get('HELD') == '1') and not (lo >= TEST_LO): continue    # melb2: whole read inside the held-out last quarter of chromosome_1
            cand.append(r)
        sel = [cand[i] for i in rng.permutation(len(cand))[:NR]]; want = set(sel)
        with open(fq) as f:
            for i, line in enumerate(f):
                if i % 4 == 0: rid_ = line[1:].split()[0]
                elif i % 4 == 1 and rid_ in want: dseq[rid_] = line.strip()
        _ts = time.perf_counter(); hits = seeder_hits(sel, smin, 'kpc2' if KPm else 'melb2'); specs = [x.split(':') for x in os.environ['MODELS'].split(',')]
        SEEDER_T = time.perf_counter() - _ts
        nets = {}
        for sp_ in specs: name, path, cost, nmax = sp_[:4]; net = NetC(True, int(sp_[4]) if len(sp_) > 4 else 1); net.load_state_dict(torch.load(path), strict=False); net.eval(); nets[name] = (net, int(nmax))
        # ---- SPEED: time each part of Stack on the same reads; accuracy of the 8-aligned and 3-aligned variants ----
        open(os.environ['IDS_OUT'], 'w').write('\n'.join(sel) + '\n')
        net1 = nets['stack_old'][0]; net2 = nets['x4'][0]; pc = time.perf_counter
        TM = dict(align8=0.0, align3=0.0, s1_step=0.0, s1_batch=0.0, x4_batch=0.0, s1_single_batch=0.0, x4_single_batch=0.0); nbases = 0; nwin = 0; ED = {'s1_align8': [0, 0], 's1_align3': [0, 0]}
        def run(net, Xw, nmax, kb, wins, batched):
            seq = []
            if batched:
                for c0 in range(0, len(wins), 32):
                    ks = list(range(c0, min(len(wins), c0 + 32))); Xs, Ms, Cs = [], [], []
                    for k in ks:
                        bb, al = Xw[k]; pp = al[:nmax - 1]; nn_ = 1 + len(pp)
                        Xs.append(np.stack([bb] + [p_[0] for p_ in pp] + [np.zeros(T, np.float32)] * (4 - nn_))); Ms.append([True] * nn_ + [False] * (4 - nn_)); Cs.append([0.0] + [p_[1] for p_ in pp] + [0.0] * (4 - nn_))
                    X = torch.from_numpy(np.stack(Xs)); M = torch.tensor(Ms); cf = torch.from_numpy(cfeat(np.array(Cs, np.float32), True))
                    with torch.no_grad(): lps = net(X, M, cf)
                    for j, k in enumerate(ks):
                        for f, c in frames_decode(lps[j]):
                            smp = wins[k] + (f + 0.5) * S / lps.shape[1]
                            if kb[k] <= smp < kb[k + 1]: seq.append(c)
            else:
                for k, w0 in enumerate(wins):
                    bb, al = Xw[k]; pp = al[:nmax - 1]; nn_ = 1 + len(pp)
                    X = torch.from_numpy(np.stack([bb] + [p_[0] for p_ in pp] + [np.zeros(T, np.float32)] * (4 - nn_)))[None]; M = torch.tensor([[True] * nn_ + [False] * (4 - nn_)]); cf = torch.from_numpy(cfeat(np.array([[0.0] + [p_[1] for p_ in pp] + [0.0] * (4 - nn_)], np.float32), True))
                    with torch.no_grad(): lp = net(X, M, cf)[0]
                    for f, c in frames_decode(lp):
                        smp = w0 + (f + 0.5) * S / lp.shape[0]
                        if kb[k] <= smp < kb[k + 1]: seq.append(c)
            return ''.join(seq)
        for n, a in enumerate(sel):
            u, ok, bs, st, ch = R[a]; b = bs[ok]; first = int(b[0]); end = int(b[-1]); xs = sig[a].astype(np.float32); wins = []; s0 = first
            while s0 + S <= end: wins.append(s0); s0 += S // 2
            if wins and end - S > wins[-1] + 100: wins.append(end - S)
            if len(wins) < 3: continue
            ref = win_target(a, first, end)
            if ref is None: continue
            refseq = ref[2]; kb = [first] + [min(w + 3 * S // 4, end) for w in wins[:-1]] + [end]; X8, X3 = [], []
            for (maxal, store, key) in ((8, X8, 'align8'), (3, X3, 'align3')):
                t0 = pc()
                for w0 in wins:
                    xb = xs[w0:w0 + S]; bb = np.interp(np.linspace(0, len(xb) - 1, T), np.arange(len(xb)), xb).astype(np.float32); al = []
                    for Sc, r, qlo, qhi, sl, ic in hits.get(a, []):
                        if len(al) >= maxal: break
                        if not (qlo <= w0 and w0 + S <= qhi) or r not in sig: continue
                        o = NSK.align(xs, w0, w0 + S, sig[r].astype(np.float32), sl * w0 + ic)
                        if o is not None: al.append((o[0], o[1]))
                    al.sort(key=lambda o: o[1]); store.append((bb, al))
                TM[key] += pc() - t0
            nbases += len(refseq); nwin += len(wins)
            t0 = pc(); s = run(net1, X8, 4, kb, wins, False); TM['s1_step'] += pc() - t0; ED['s1_align8'][0] += edlib.align(s, refseq, mode='NW')['editDistance']; ED['s1_align8'][1] += len(refseq)
            t0 = pc(); run(net1, X8, 4, kb, wins, True); TM['s1_batch'] += pc() - t0
            s = run(net1, X3, 4, kb, wins, True); ED['s1_align3'][0] += edlib.align(s, refseq, mode='NW')['editDistance']; ED['s1_align3'][1] += len(refseq)
            t0 = pc(); run(net2, X8, 4, kb, wins, True); TM['x4_batch'] += pc() - t0
            t0 = pc(); run(net1, X8, 1, kb, wins, True); TM['s1_single_batch'] += pc() - t0
            t0 = pc(); run(net2, X8, 1, kb, wins, True); TM['x4_single_batch'] += pc() - t0
            if n % 20 == 0: P(f'[{TAG}] read {n}/{len(sel)} windows {nwin} bases {nbases}')
        mb = nbases / 1e6
        P(f'[{TAG}] FINAL {nwin} windows, {nbases} reference bases ({mb:.3f} Mb), threads {TH}')
        P(f'[{TAG}] seconds per Mb (single process, {TH} torch threads for the network):')
        P(f'[{TAG}]   seeder (embed + search for the selected reads, bank already built): {SEEDER_T:.1f} s total, {SEEDER_T/mb:.1f} s/Mb (covers all selected reads, including those skipped for <3 windows)')
        for k, v in TM.items(): P(f'[{TAG}]   {k}: {v:.1f} s total, {v/mb:.1f} s/Mb')
        for k, v in ED.items(): P(f'[{TAG}]   accuracy {k}: {100*(1-v[0]/v[1]):.2f}%')
