"""LABEL-FREE dry run of the pass/fail gate over a whole run, in arrival order (no Q labels, no basecalls are read).
Run = all melb2 (ATCC 17802) POD5 files available locally (142 files, ~568k reads, a thinned subset of the flow cell), sorted by start_sample.
Model = 1D CNN (0.4 s prefix + scalars + kit) trained on the OTHER runs + extra RDH275 reads (melb2 never in training), standardisation from training data only,
run-relative scalars use the first 500 reads of the stream (as a live run would).  Threshold = CalibratedGate(keep, warmup 300, window 1000, update 100).
Logs per block: threshold, skip rate, skip rate a FIXED warm-up threshold would give (drift), skipped signal share, and who gets skipped (length, channels).
usage: gate_dryrun_fullrun.py [keep=0.98] [block=10000]"""
import os, sys, glob, numpy as np, pod5, torch, torch.nn as nn
from multiprocessing import get_context
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)).rsplit('/scripts', 1)[0])
from nirai.features import read_pa, signal_features
from nirai.gate import CalibratedGate
KEEP = float(sys.argv[1]) if len(sys.argv) > 1 else 0.98; BLOCK = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
W = os.path.expanduser('~/rawsamble_work/'); D = W + 'gate_loro/'; OUT = W + 'melb2/gate_eval/'; NP = 2000; QC = 10
def work(f):
    ids, st, ns, ch, X, S = [], [], [], [], [], []
    with pod5.Reader(f) as r:
        for rec in r.reads():
            x = read_pa(rec); n = len(x); ids.append(str(rec.read_id)); st.append(int(rec.start_sample)); ns.append(n); ch.append(int(rec.pore.channel))
            if n >= NP:
                p = x[:NP].astype(np.float16); pf = p.astype(np.float32); X.append(p); S.append(signal_features(pf) + [float(np.median(pf))])
            else: X.append(np.zeros(NP, np.float16)); S.append([np.nan] * 4)
    return ids, np.array(st), np.array(ns), np.array(ch), np.stack(X), np.array(S, np.float32)
if __name__ == '__main__':
    torch.set_num_threads(8); torch.manual_seed(0); np.random.seed(0)
    files = sorted(glob.glob(W + 'melb2/raw/**/*.pod5', recursive=True)); print(f'{len(files)} POD5 files', flush=True)
    with get_context('fork').Pool(8) as pool: parts = list(pool.imap(work, files))
    ids = [i for p in parts for i in p[0]]; st = np.concatenate([p[1] for p in parts]); ns = np.concatenate([p[2] for p in parts]); ch = np.concatenate([p[3] for p in parts])
    XM = np.concatenate([p[4] for p in parts]); SM = np.concatenate([p[5] for p in parts]); del parts
    o = np.argsort(st, kind='stable'); ids = [ids[i] for i in o]; st, ns, ch, XM, SM = st[o], ns[o], ch[o], XM[o], SM[o]
    N = len(ids); hrs = (st - st[0]) / 5000 / 3600; print(f'{N} reads, stream spans {hrs[-1]:.1f} h, {int((ns < NP).sum())} reads < 0.4 s (always basecalled)', flush=True)
    # ---- training data (other runs + extra RDH275 reads), same prep as gate_rdh275_failaug.py
    z = np.load(D + 'kit_data.npz', allow_pickle=True); XR, Q, R, I = z['XR'][:, :NP], z['Q'], z['R'], z['I']
    e = np.load(D + 'failaug/extra.npz', allow_pickle=True); XE, QE = e['XE'][:, :NP], e['QE']
    XR = np.concatenate([XR, XE]); Q = np.concatenate([Q, QE]); R = np.concatenate([R, np.array(['RDH275'] * len(QE))]); I = np.concatenate([I, 100000 + np.arange(len(QE))])
    keep_tr = ~np.isin(R, ['LADDER_Oct']); XR, Q, R, I = XR[keep_tr], Q[keep_tr], R[keep_tr], I[keep_tr]
    def norm(raw16):
        raw = raw16.astype(np.float32); med = np.median(raw, 1, keepdims=True); mad = np.median(np.abs(raw - med), 1, keepdims=True) + 1e-3
        return np.clip((raw - med) / (1.4826 * mad), -6, 6).astype(np.float16)
    Xtr = np.concatenate([norm(XR[i:i + 20000]) for i in range(0, len(XR), 20000)])
    Str = np.array([signal_features(r) + [float(np.median(r))] for r in XR.astype(np.float32)], np.float32); S2 = np.zeros_like(Str)
    for run in np.unique(R):
        m = R == run; ref = np.median(Str[m][np.argsort(I[m])[:500]], axis=0); S2[m, :3] = Str[m, :3] / (ref[:3] + 1e-9); S2[m, 3] = (Str[m, 3] - ref[3]) / 10
    S2 = np.hstack([S2, np.log(Str[:, :3] + 1e-6)]); mu, sd = S2.mean(0), S2.std(0) + 1e-9; S2 = (S2 - mu) / sd
    KIT = {'RDH275': 0, 'KPC2_FAX76295': 0, 'KPC2_FAX39616': 0, 'KPC2_FAX39617': 0, 'ECOLI_ATCC25922': 0, 'KPC2_FAV69578': 1, 'ZYMO': 2}
    SCtr = np.hstack([S2, np.eye(3, dtype=np.float32)[[KIT[r] for r in R]]]); ytr = (Q < QC).astype(np.float32)
    class Net(nn.Module):
        def __init__(s, ns):
            super().__init__(); c = lambda i, o, k, st_: nn.Sequential(nn.Conv1d(i, o, k, st_, k // 2), nn.BatchNorm1d(o), nn.ReLU())
            s.conv = nn.Sequential(c(1, 16, 9, 2), c(16, 32, 9, 4), c(32, 48, 9, 4), c(48, 64, 5, 2), nn.AdaptiveAvgPool1d(1), nn.Flatten())
            s.head = nn.Sequential(nn.Linear(64 + ns, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 1))
        def forward(s, x, sc): return s.head(torch.cat([s.conv(x), sc], 1)).squeeze(1)
    m = Net(SCtr.shape[1]); pw = min((1 - ytr.mean()) / ytr.mean(), 20.0); opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-2); lf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw))
    for ep in range(6):
        m.train(); perm = np.random.permutation(len(ytr))
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]; loss = lf(m(torch.from_numpy(Xtr[b].astype(np.float32))[:, None], torch.from_numpy(SCtr[b])), torch.from_numpy(ytr[b])); opt.zero_grad(); loss.backward(); opt.step()
    print(f'trained on {len(ytr)} reads from other runs (low share {ytr.mean():.3f})', flush=True); del Xtr, XR
    # ---- score the whole melb2 stream
    ok = ns >= NP; S2m = np.full((N, 7), np.nan, np.float32); first = np.where(ok)[0][:500]; ref = np.median(SM[first], axis=0)   # run-relative reference = first 500 scorable reads
    S2m[ok, :3] = SM[ok, :3] / (ref[:3] + 1e-9); S2m[ok, 3] = (SM[ok, 3] - ref[3]) / 10; S2m[ok] = np.hstack([S2m[ok, :4], np.log(SM[ok, :3] + 1e-6)]); S2m = (S2m - mu) / sd
    SCm = np.hstack([np.nan_to_num(S2m), np.tile(np.array([1, 0, 0], np.float32), (N, 1))]).astype(np.float32); pl = np.full(N, np.nan, np.float32)
    m.eval()
    with torch.no_grad():
        idx = np.where(ok)[0]
        for i in range(0, len(idx), 2048):
            b = idx[i:i + 2048]; pl[b] = torch.sigmoid(m(torch.from_numpy(norm(XM[b]).astype(np.float32))[:, None], torch.from_numpy(SCm[b]))).numpy()
    ps = 1 - pl; np.save(OUT + 'dryrun_scores.npy', ps); print('scored', int(ok.sum()), 'reads', flush=True)
    def rescore(zero_scalars=False, zero_wave=False):   # ablations for the drift study: which input drives the score?
        out = np.full(N, np.nan, np.float32); sc = SCm.copy()
        if zero_scalars: sc[:, :7] = 0
        with torch.no_grad():
            for i in range(0, len(idx), 2048):
                b = idx[i:i + 2048]; xin = torch.zeros(len(b), 1, NP) if zero_wave else torch.from_numpy(norm(XM[b]).astype(np.float32))[:, None]
                out[b] = 1 - torch.sigmoid(m(xin, torch.from_numpy(sc[b]))).numpy()
        return out
    ps_cnn = rescore(zero_scalars=True); ps_scal = rescore(zero_wave=True)
    np.savez(OUT + 'dryrun_features.npz', ids=np.array(ids), st=st, ns=ns, ch=ch, SM=SM, ps=ps, ps_cnn=ps_cnn, ps_scal=ps_scal)
    # ---- stream through the gate
    cg = CalibratedGate(keep=KEEP); skip = np.zeros(N, bool); thr_at = np.full(N, np.nan); decided = np.zeros(N, bool)
    for k in range(N):
        for rid, s, d in cg.push(k, float(ps[k])): skip[rid] = (d == 'skip'); decided[rid] = True; thr_at[rid] = cg.thr
    for rid, s, d in cg.flush(): skip[rid] = (d == 'skip'); decided[rid] = True
    first_thr = thr_at[np.where(decided)[0][0]]; fixed_skip = (~np.isnan(ps)) & (ps < first_thr)
    chn = np.bincount(ch, minlength=ch.max() + 1); sk_ch = np.bincount(ch[skip], minlength=ch.max() + 1); top = np.argsort(sk_ch)[::-1]
    print(f'\nwarm-up threshold (first 300 reads) = {first_thr:.4f}; final rolling threshold = {cg.thr:.4f}; keep = {KEEP}')
    print(f'{"reads":>14} {"hours":>11} {"thr":>7} {"median score":>13} {"skip %":>7} {"fixed-thr skip %":>17} {"skipped signal %":>17} {"median len kept/skipped (s)":>28}')
    rows = []
    for a in range(0, N, BLOCK):
        b = min(N, a + BLOCK); sl = slice(a, b); sk = skip[sl]; ok_b = ok[sl]
        r = (a, b, hrs[a], hrs[b - 1], np.nanmean(thr_at[sl]), np.nanmedian(ps[sl]), 100 * sk.mean(), 100 * fixed_skip[sl].mean(), 100 * ns[sl][sk].sum() / ns[sl].sum(),
             np.median(ns[sl][~sk]) / 5000, (np.median(ns[sl][sk]) / 5000) if sk.any() else float('nan')); rows.append(r)
        print(f'{a:>7}-{b:<6} {r[2]:>4.1f}-{r[3]:<5.1f} {r[4]:>7.3f} {r[5]:>13.3f} {r[6]:>7.2f} {r[7]:>17.2f} {r[8]:>17.2f} {r[9]:>14.2f} / {r[10]:<6.2f}')
    print(f'\nWHOLE RUN: {N} reads, {ns.sum() / 5000 / 3600:.0f} h of signal -> gate skips {int(skip.sum())} reads ({100 * skip.mean():.2f}%) = {100 * ns[skip].sum() / ns.sum():.2f}% of signal time ({ns[skip].sum() / 5000 / 3600:.1f} h)')
    print(f'skipped reads: median {np.median(ns[skip]) / 5000:.2f} s vs kept {np.median(ns[~skip]) / 5000:.2f} s;  {int((ns[skip] < 15000).sum())} of the skipped reads are < 3 s')
    print(f'channels: {int((chn > 0).sum())} active; the 20 channels with most skips hold {100 * sk_ch[top[:20]].sum() / max(1, skip.sum()):.1f}% of skipped reads (uniform would be {100 * 20 / max(1, int((chn > 0).sum())):.1f}%); '
          f'worst channel skip rate {100 * (sk_ch[top[0]] / max(1, chn[top[0]])):.0f}% ({chn[top[0]]} reads)')
    np.savez(OUT + 'dryrun_result.npz', rows=np.array(rows), skip=skip, hrs=hrs, ns=ns, ch=ch, ps=ps, thr_at=thr_at)
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        w = 2000; k = np.convolve(skip.astype(float), np.ones(w) / w, 'valid') * 100; fx = np.convolve(fixed_skip.astype(float), np.ones(w) / w, 'valid') * 100; xh = hrs[w // 2: w // 2 + len(k)]
        fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
        ax[0].plot(hrs, thr_at, lw=0.8); ax[0].set_ylabel('rolling threshold\n(P(pass) cutoff)'); ax[0].set_title(f'Label-free gate dry run, melb2 (keep={KEEP}, {N} reads)')
        ax[1].plot(xh, k, label='rolling gate'); ax[1].plot(xh, fx, label=f'fixed warm-up threshold ({first_thr:.2f})', alpha=0.7); ax[1].set_ylabel('skipped % of reads\n(2,000-read window)'); ax[1].legend()
        ax[2].plot(hrs[w // 2: w // 2 + len(k)], np.convolve(np.nan_to_num(ps), np.ones(w) / w, 'valid'), color='gray'); ax[2].set_ylabel('mean P(pass)'); ax[2].set_xlabel('hours into the run (thinned subset)')
        plt.tight_layout(); plt.savefig(OUT + 'dryrun.png', dpi=110); print('plot:', OUT + 'dryrun.png')
    except Exception as ex: print('plot failed:', repr(ex))
