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
        hits = seeder_hits(sel, smin, 'kpc2' if KPm else 'melb2'); specs = [x.split(':') for x in os.environ['MODELS'].split(',')]
        nets = {}
        for sp_ in specs: name, path, cost, nmax = sp_[:4]; net = NetC(True, int(sp_[4]) if len(sp_) > 4 else 1); net.load_state_dict(torch.load(path), strict=False); net.eval(); nets[name] = (net, int(nmax))
        # ---- PROBE: one model, several ways of feeding it; errors by type, by homopolymer length, by partner count/cost ----
        net, _ = nets[specs[0][0]]
        def hp_class(L): return 0 if L == 1 else 1 if L == 2 else 2 if L <= 4 else 3
        def err_stats(seq, refseq, acc):
            """edit path; acc = dict with per-class counts: n (ref bases), sub, dele, ins by homopolymer class of the reference base"""
            al = edlib.align(seq, refseq, mode='NW', task='path'); cg = al['cigar']; ext = []; num = ''
            for ch_ in cg:
                if ch_.isdigit(): num += ch_
                else: ext.append((int(num), ch_)); num = ''
            runs = np.zeros(len(refseq), int); i = 0
            while i < len(refseq):
                j = i
                while j < len(refseq) and refseq[j] == refseq[i]: j += 1
                runs[i:j] = j - i; i = j
            rp = 0
            for n_, op in ext:
                for _ in range(n_):
                    if op in '=X':
                        c = hp_class(runs[rp]); acc['n'][c] += 1; acc['sub'][c] += (op == 'X'); rp += 1
                    elif op == 'D':   # reference base missing from the call (edlib: in target, not in query)
                        c = hp_class(runs[rp]); acc['n'][c] += 1; acc['dele'][c] += 1; rp += 1
                    else:             # I: extra base in the call
                        c = hp_class(runs[min(rp, len(refseq) - 1)]); acc['ins'][c] += 1
        def new_acc(): return {k: np.zeros(4) for k in ('n', 'sub', 'dele', 'ins')}
        VARS = ['base', 'single']
        res = {k: [0, 0] for k in VARS + ['dorado_fast']}; acc = {k: new_acc() for k in VARS + ['dorado_fast']}; wstat = []   # per window: (n partners, mean cost, ed base, ed single, ref len)
        npart = []; prevX = None; t0 = time.time(); nwin = 0
        for n, a in enumerate(sel):
            u, ok, bs, st, ch = R[a]; b = bs[ok]; first = int(b[0]); end = int(b[-1]); xs = sig[a].astype(np.float32); wins = []; s0 = first
            while s0 + S <= end: wins.append(s0); s0 += S // 2
            if wins and end - S > wins[-1] + 100: wins.append(end - S)
            if len(wins) < 3: continue
            Xw = []   # per window: backbone, then ALL aligned partners (up to 8) as (signal, cost)
            for w0 in wins:
                xb = xs[w0:w0 + S]; bb = np.interp(np.linspace(0, len(xb) - 1, T), np.arange(len(xb)), xb).astype(np.float32); al = []
                for Sc, r, qlo, qhi, sl, ic in hits.get(a, []):
                    if len(al) >= 8: break
                    if not (qlo <= w0 and w0 + S <= qhi) or r not in sig: continue
                    o = NSK.align(xs, w0, w0 + S, sig[r].astype(np.float32), sl * w0 + ic)
                    if o is not None: al.append((o[0], o[1]))
                al.sort(key=lambda o: o[1]); Xw.append((bb, al))
            ref = win_target(a, first, end)
            if ref is None: continue
            refseq = ref[2]; kb = [first] + [min(w + 3 * S // 4, end) for w in wins[:-1]] + [end]
            def pick(k, var):
                bb, al = Xw[k]
                if var == 'base': pp = al[:3]
                elif var == 'single': pp = []
                elif var == 'two': pp = al[:2]
                elif var == 'worst3': pp = al[-3:] if len(al) > 3 else al
                elif var == 'const_cost': pp = [(s_, 0.4) for s_, c_ in al[:3]]
                elif var == 'wrong_partners':   # same number of partners, but taken from the previous read's windows (real signal, wrong place)
                    pp = (prevX[k % len(prevX)][1][:3] if prevX else [])[:len(al[:3])]
                return pp
            loc = {}
            for var in VARS:
                seq = []; sw = []
                for k, w0 in enumerate(wins):
                    pp = pick(k, var); nn_ = 1 + len(pp); segs = [Xw[k][0]] + [p_[0] for p_ in pp]; cs = [0.0] + [p_[1] for p_ in pp]
                    X = torch.from_numpy(np.stack(segs + [np.zeros(T, np.float32)] * (4 - nn_)))[None]; M = torch.tensor([[True] * nn_ + [False] * (4 - nn_)])
                    cf = torch.from_numpy(cfeat(np.array([cs + [0.0] * (4 - nn_)], np.float32), True))
                    with torch.no_grad(): lp = net(X, M, cf)[0]
                    piece = []
                    for f, c in frames_decode(lp):
                        smp = w0 + (f + 0.5) * S / lp.shape[0]
                        if kb[k] <= smp < kb[k + 1]: piece.append(c)
                    seq += piece; sw.append(''.join(piece))
                ed = edlib.align(''.join(seq), refseq, mode='NW')['editDistance']; res[var][0] += ed; res[var][1] += len(refseq)
                if var in ('base', 'single', 'dorado_fast'): err_stats(''.join(seq), refseq, acc[var])
                if var in ('base', 'single'):
                    for k in range(len(wins)):
                        wr = win_target(a, kb[k], kb[k + 1])
                        if wr is None: continue
                        e_ = edlib.align(sw[k], wr[2], mode='NW')['editDistance']
                        if var == 'base': cs_ = [c_ for _, c_ in Xw[k][1][:3]]; loc[k] = [len(cs_), float(np.mean(cs_)) if cs_ else -1.0, e_, -1, len(wr[2])]
                        elif k in loc: loc[k][3] = e_
            for k, v in loc.items():
                if v[3] < 0 or a not in dseq: continue
                bsa = R[a][2]; i0 = int(np.searchsorted(bsa, kb[k], 'left')); i1 = int(np.searchsorted(bsa, kb[k + 1], 'left')); wr = win_target(a, kb[k], kb[k + 1])
                v.append(edlib.align(dseq[a][i0:i1], wr[2], mode='NW')['editDistance']); wstat.append(v)
            if a in dseq:
                bsa = R[a][2]; i0 = int(np.searchsorted(bsa, first, 'left')); i1 = int(np.searchsorted(bsa, end, 'left')); dq = dseq[a][i0:i1]
                ed = edlib.align(dq, refseq, mode='NW')['editDistance']; res['dorado_fast'][0] += ed; res['dorado_fast'][1] += len(refseq); err_stats(dq, refseq, acc['dorado_fast'])
            prevX = Xw; nwin += len(wins)
            if n % 20 == 0: P(f'[{TAG}] read {n}/{len(sel)} windows {nwin} {time.time()-t0:.0f}s ' + ' '.join(f'{k}: {100*(1-v[0]/max(1,v[1])):.1f}%' for k, v in res.items()))
        P(f'[{TAG}] FINAL {nwin} windows')
        for k, v in res.items(): P(f'[{TAG}] {k}: pooled accuracy {100*(1-v[0]/max(1,v[1])):.2f}% (ref bases {v[1]})')
        P(f'[{TAG}] ERRORS per reference base by homopolymer class (run length 1 / 2 / 3-4 / 5+): substitution, deletion, insertion rates in %')
        for k in ('base', 'single', 'dorado_fast'):
            a_ = acc[k]; nn = np.maximum(a_['n'], 1); P(f'[{TAG}] {k}: bases {a_["n"].astype(int).tolist()} | sub ' + ' '.join(f'{100*x:.1f}' for x in a_['sub'] / nn) + ' | del ' + ' '.join(f'{100*x:.1f}' for x in a_['dele'] / nn) + ' | ins ' + ' '.join(f'{100*x:.1f}' for x in a_['ins'] / nn))
        W = np.array(wstat, float)   # n partners, mean cost, ed stack, ed single, ref len, ed dorado fast
        def acc_(m, c): return 100 * (1 - W[m, c].sum() / W[m, 4].sum())
        allm = np.ones(len(W), bool)
        P(f'[{TAG}] SAME WINDOWS: {len(W)} windows with all three calls. Pooled accuracy: stack {acc_(allm,2):.2f}, single {acc_(allm,3):.2f}, dorado fast {acc_(allm,5):.2f}')
        P(f'[{TAG}] share of windows where stack has fewer or equal errors than dorado fast: {100*np.mean(W[:,2] <= W[:,5]):.1f}%, strictly fewer: {100*np.mean(W[:,2] < W[:,5]):.1f}%')
        P(f'[{TAG}] BY NUMBER OF PARTNERS: windows, stack, single, dorado fast, share stack<=dorado')
        for npn in range(4):
            m = W[:, 0] == npn
            if m.sum(): P(f'[{TAG}]   partners={npn}: {int(m.sum())}, stack {acc_(m,2):.1f}, single {acc_(m,3):.1f}, dorado {acc_(m,5):.1f}, stack<=dorado {100*np.mean(W[m,2] <= W[m,5]):.0f}%')
        m3 = W[:, 0] == 3; q = np.quantile(W[m3, 1], [0, .25, .5, .75, 1])
        P(f'[{TAG}] 3-PARTNER WINDOWS BY MEAN DTW COST QUARTILE: windows, stack, single, dorado fast, share stack<=dorado')
        for i in range(4):
            m = m3 & (W[:, 1] >= q[i]) & (W[:, 1] <= q[i + 1]); P(f'[{TAG}]   cost {q[i]:.3f}-{q[i+1]:.3f}: {int(m.sum())}, stack {acc_(m,2):.1f}, single {acc_(m,3):.1f}, dorado {acc_(m,5):.1f}, stack<=dorado {100*np.mean(W[m,2] <= W[m,5]):.0f}%')
        hard = W[:, 5] / W[:, 4] > np.quantile(W[:, 5] / W[:, 4], 0.75)
        P(f'[{TAG}] WINDOWS WHERE DORADO FAST IS WORST (top quartile of its error rate): stack {acc_(hard,2):.1f}, single {acc_(hard,3):.1f}, dorado {acc_(hard,5):.1f}')
