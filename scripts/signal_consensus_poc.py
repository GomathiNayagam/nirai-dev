"""Proof of concept: merge the SIGNALS of overlapping reads first, then basecall the merged signal once (instead of basecalling every overlapping read).
Stage 1 (alignment quality): banded DTW aligns an overlapping read's signal to a backbone read window; the match is checked against truth (Dorado-fast move tables + minimap2 to the reference, kpc2_pool/moves/labels.pkl).
Stage 2 (accuracy): backbone window + N-1 aligned reads averaged sample by sample on the backbone's timeline -> new POD5 read -> Dorado fast (CPU) -> minimap2 -> identity, mismatch and indel rates, compared with the backbone window basecalled alone.
Limits (be honest in any write-up): overlaps are chosen from TRUTH positions with a random +-600-sample start error (mimics the seeder's coarse match; the real seeder anchors are not used yet); same-strand ('+') reads only; one organism (KPC2); only the fast model is run; truth for stage 1 comes from a basecaller, so it has about 1-2 bases of its own noise.
usage: signal_consensus_poc.py [TRIALS] [WINDOW_BASES]   env: OUT (dir), SEED, MODEL (fast/hac model dir), CORES (taskset list for dorado)"""
import os, sys, ctypes, pickle, uuid, dataclasses, subprocess, numpy as np, pod5, pysam
R0 = os.path.expanduser('~/rawsamble_work/'); T = int(sys.argv[1]) if len(sys.argv) > 1 else 10; WB = int(sys.argv[2]) if len(sys.argv) > 2 else 2500
OUT = os.environ.get('OUT', R0 + 'signal_poc/run'); os.makedirs(OUT, exist_ok=True); SEED = int(os.environ.get('SEED', 0)); rng = np.random.default_rng(SEED)
MODEL = os.environ.get('MODEL', R0 + 'dorado_dl/models/dna_r10.4.1_e8.2_400bps_fast@v5.2.0'); CORES = os.environ.get('CORES', '0-5')
SMOOTH = int(os.environ.get('SMOOTH', 1)); ORACLE = os.environ.get('ORACLE') == '1'; QCQ = float(os.environ.get('QC', 0)); MERGE = os.environ.get('MERGE', 'median'); DEC = 3; SL = 800; ERR0 = 600; NMAX = 8; ARMS = [1, 3, 5, 8]; REF = R0 + 'kpc2_truth/KPC2__202310/reference.fna'
lib = ctypes.CDLL(R0 + 'signal_poc/libdtw.so'); lib.dtw_band.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p]
LOG = open(OUT + '/log.txt', 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); LOG.write(s + '\n'); LOG.flush()
lab = pickle.load(open(R0 + 'kpc2_pool/moves/labels.pkl', 'rb'))
chrs = collections = None
def prep(v):
    r, s = v['base_ref'].astype(np.int64), v['base_sample'].astype(np.float64); ok = r >= 0; r, s = r[ok], s[ok]; o = np.argsort(r, kind='stable'); r, s = r[o], s[o]; u = np.r_[True, np.diff(r) > 0]; return r[u], s[u]
ids = [k for k, v in lab.items() if v['strand'] == '+' and v['chrom'] == 'chromosome' and (v['base_ref'] >= 0).sum() > 500]
span = {k: (int(lab[k]['base_ref'][lab[k]['base_ref'] >= 0].min()), int(lab[k]['base_ref'][lab[k]['base_ref'] >= 0].max())) for k in ids}
st = np.array([span[k][0] for k in ids]); en = np.array([span[k][1] for k in ids]); P(f'candidate + strand reads: {len(ids)}; median span {np.median(en - st):.0f} bases')
# ---- choose trials from truth
trials = []; tries = 0
while len(trials) < T and tries < 100000:
    tries += 1; b = int(rng.integers(len(ids)))
    if en[b] - st[b] < WB + 600: continue
    r0 = int(rng.integers(st[b] + 200, en[b] - WB - 200)); cov = np.flatnonzero((st <= r0 - 300) & (en >= r0 + WB + 300)); cov = cov[cov != b]
    if len(cov) < NMAX - 1: continue
    trials.append((ids[b], r0, [ids[i] for i in rng.choice(cov, NMAX - 1, replace=False)]))
P(f'{len(trials)} trials, window {WB} bases, up to {NMAX} reads each')
need = set(); [need.update([t[0]] + t[2]) for t in trials]; sig = {}; recs = {}
with pod5.Reader(R0 + 'kpc2_pool/pooled.pod5') as rd:
    for rec in rd.reads(selection=list(need)):
        k = str(rec.read_id); sig[k] = rec.signal.astype(np.float32)
        if k in {t[0] for t in trials}: recs[k] = rec.to_read()
P(f'signals loaded {len(sig)} of {len(need)}')
def robust(x): m = np.median(x); return m, 1.4826 * np.median(np.abs(x - m)) + 1e-6
def dec(x): n = len(x) // DEC; return x[:n * DEC].reshape(n, DEC).mean(1).astype(np.float32)
errs = []; costs = []; cons = {}   # (trial, N) -> int16 signal
for ti, (bid, r0, others) in enumerate(trials):
    ra, sa = prep(lab[bid]); a0, a1 = int(np.interp(r0, ra, sa)), int(np.interp(r0 + WB, ra, sa)); A = sig[bid][a0:a1]; n = len(A); ma, sda = robust(A)
    ad = dec((A - ma) / sda); acc = [A.astype(np.float64)]; cnt = 1; tt = np.arange(n); ref_t = np.interp(a0 + tt, sa, ra)
    cons[(ti, 1)] = np.clip(np.round(A), -32768, 32767).astype(np.int16)
    for oi, oid in enumerate(others):
        rb, sb = prep(lab[oid]); s0 = int(np.interp(r0, rb, sb)) + int(rng.integers(-ERR0, ERR0 + 1)) - SL; s0 = max(0, s0); seg = sig[oid][s0:s0 + int(1.3 * n) + 2 * SL]
        mb, sdb = robust(seg); bd = dec((seg - mb) / sdb); off = (SL // DEC); B = int((ERR0 + 0.15 * n) // DEC)
        jp = np.full(len(ad), -1, np.float32); tot = ctypes.c_float(); rc = lib.dtw_band(ad.ctypes.data, len(ad), bd.ctypes.data, len(bd), off, B, ctypes.c_float(0.3), jp.ctypes.data, ctypes.byref(tot))
        if rc != 0: P(f'  trial {ti} read {oi}: dtw failed {rc}'); continue
        good = jp >= 0; jj = np.interp(tt / DEC, np.flatnonzero(good) + 0.5, jp[good] * DEC + DEC / 2)   # matched sample index (in segment) for each backbone sample
        jabs = s0 + jj; truth = np.interp(ref_t, rb, sb); e = (jabs - truth) / 12.5; errs.append(e); cpp = tot.value / len(ad); costs.append(cpp)
        if QCQ and cpp > QCQ: continue   # unsupervised alignment filter: DTW cost per point
        if ORACLE: jj = truth - s0   # upper-bound test: perfect (move-table) alignment instead of DTW
        sc = (seg - mb) / sdb * sda + ma
        if SMOOTH > 1: sc = np.convolve(sc, np.ones(SMOOTH) / SMOOTH, mode='same')   # box filter on the other reads before sampling, to cut per-sample jitter of the warped path
        acc.append(sc[np.clip(np.round(jj).astype(int), 0, len(sc) - 1)].astype(np.float64)); cnt += 1
        if cnt in ARMS and MERGE != 'event': cons[(ti, cnt)] = np.clip(np.round((np.median(acc, 0) if (MERGE == 'median' and cnt >= 3) else np.mean(acc, 0))), -32768, 32767).astype(np.int16)
    if MERGE == 'event':   # chunk-mean merge: average across reads, then average inside EV-sample chunks of the backbone timeline (piecewise-constant signal); N=-1 is the single read chunked the same way (control)
        EV = int(os.environ.get('EV', 6))
        def chunkmean(x):
            m = len(x) // EV * EV; y = np.array(x, np.float64); y[:m] = np.repeat(y[:m].reshape(-1, EV).mean(1), EV)
            if m < len(y): y[m:] = y[m - 1]
            return np.clip(np.round(y), -32768, 32767).astype(np.int16)
        cons[(ti, -1)] = chunkmean(A)
        for N in ARMS:
            if N > 1 and cnt >= N: cons[(ti, N)] = chunkmean(np.mean(acc[:N], 0))
    if ti % 5 == 0: P(f'  trial {ti + 1}/{len(trials)} done (reads merged {cnt})')
E = np.concatenate(errs); aE = np.abs(E)
P(f'\nSTAGE 1 alignment quality vs truth, {len(errs)} read-vs-backbone alignments, {len(E)} sample positions: median |error| {np.median(aE):.2f} bases; within 1 base {100*(aE<=1).mean():.1f}%, within 2 {100*(aE<=2).mean():.1f}%, within 5 {100*(aE<=5).mean():.1f}%, within 20 {100*(aE<=20).mean():.1f}%')
pe = [np.median(np.abs(x)) for x in errs]; cc = np.array(costs); P(f'  DTW cost per point vs median error: spearman {np.corrcoef(np.argsort(np.argsort(cc)), np.argsort(np.argsort(pe)))[0,1]:.2f}; cost quantiles 25/50/75/90: ' + ' '.join(f'{q:.3f}' for q in np.percentile(cc,[25,50,75,90])))
pe = [np.median(np.abs(x)) for x in errs]; P(f'  per-alignment median |error| (bases): p10 {np.percentile(pe,10):.2f} p50 {np.percentile(pe,50):.2f} p90 {np.percentile(pe,90):.2f}; alignments with median error <=2 bases: {100*np.mean(np.array(pe)<=2):.0f}%')
# ---- stage 2: pod5 + dorado
pf = OUT + '/cons.pod5'
if os.path.exists(pf): os.remove(pf)
names = {}
with pod5.Writer(pf) as w:
    for (ti, N), s in cons.items():
        r = dataclasses.replace(recs[trials[ti][0]], read_id=uuid.uuid5(uuid.NAMESPACE_URL, f'{SEED}-{ti}-{N}'), signal=s); w.add_read(r); names[str(r.read_id)] = (ti, N)
fq = OUT + '/cons.fastq'; cmd = f'taskset -c {CORES} nice -n 10 {R0}dorado_dl/bin/bin/dorado basecaller {MODEL} {pf} --device cpu --no-trim --disable-read-splitting --emit-fastq > {fq} 2> {OUT}/dorado.err'
P('running dorado ...'); subprocess.run(cmd, shell=True, check=True)
bam = OUT + '/cons.sam'; subprocess.run(f'minimap2 -ax map-ont -t 4 --secondary=no {REF} {fq} > {bam} 2>/dev/null', shell=True, check=True)
# keep only trials where all arms mapped, for a fair paired comparison
byt = {}
for a in pysam.AlignmentFile(bam):
    if a.is_unmapped or a.is_secondary or a.is_supplementary: continue
    nm = a.get_tag('NM'); ins = sum(l for o, l in a.cigartuples if o == 1); dl = sum(l for o, l in a.cigartuples if o == 2); aln = a.query_alignment_length + dl
    ti, N = names[a.query_name]; byt.setdefault(ti, {})[N] = (nm / max(aln, 1), (nm - ins - dl) / max(aln, 1), (ins + dl) / max(aln, 1), a.query_alignment_length)
P(f'\nSTAGE 2 accuracy (Dorado fast, CPU), window {WB} bases, merge={MERGE}, qc={QCQ}: {len(trials)} trials')
P(f'  {"reads merged":<14}{"mapped":>8}{"error rate":>11}{"mismatch":>10}{"indel":>8}{"Q":>6}   (means over MAPPED reads; error = (mismatch+indel)/aligned)')
for N in ([1, -1] if MERGE == 'event' else [1]) + ARMS[1:]:
    v = np.array([d[N][:3] for d in byt.values() if N in d])
    if len(v) == 0: P(f'  {N:<14}{0:>4}/{len(trials)}'); continue
    e = v[:, 0].mean(); P(f'  {("1 chunked" if N == -1 else N):<14}{len(v):>4}/{len(trials):<3}{100*e:>10.2f}%{100*v[:,1].mean():>9.2f}%{100*v[:,2].mean():>7.2f}%{-10*np.log10(max(e,1e-6)):>6.1f}')
full = [t for t, d in byt.items() if all(N in d for N in ARMS)]; P(f'  trials where every arm mapped: {len(full)}')
P('CONS_POC_DONE')
