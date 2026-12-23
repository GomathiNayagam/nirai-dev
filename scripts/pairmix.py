"""Close-pair mock mix: a DOMINANT commensal-like genome (S. dysgalactiae MMC234, ~40x) plus a RARE pathogen genome (S. pyogenes RDH275) at a chosen depth, arriving in random order.
Question 1: does the triage keep the rare pathogen (low depth, target D) while thinning the dominant genome, compared with first-come and random subsets of the SAME bases?
Question 2 (cross-species overlaps): how many reported overlaps join reads of the two species, and do they make the triage skip pathogen reads it should keep? Extra arm = same-species pairs only.
Frozen v4 seeder, zero-shot; exact faiss search (K=10, blocks of 400 reads), keep rank<3 and sim>=0.70; per-pair chain score (crowd filter ON, score>=1.0) -> nirai.triage (shorts always basecalled) at D.
Scores (no variant truth used): coverage of each genome by its own selected reads (mean depth, breadth >=1x/3x/5x/10x) via minimap2 + samtools; bases kept per genome.
usage: pairmix.py TAG RARE_DEPTH [D ...]   -> results/nirai_strepmix.txt, caches in strepmix/"""
import os, sys, re, glob, pickle, subprocess, collections, numpy as np, pod5, torch
from multiprocessing import Pool
sys.path.append(os.path.expanduser('~/rawsamble_work/pylibs')); import faiss
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)).rsplit('/scripts', 1)[0])
PAIR = os.environ.get('PAIR', 'strep'); _R = os.path.expanduser('~/rawsamble_work/')
CFG = {
 'strep': dict(dom=(_R+'varied/MMC234_DYSG/hac.fastq', _R+'varied/MMC234_DYSG/raw/**/*.pod5', _R+'strepmix/CP149485.fa', 2204985, 'S. dysgalactiae'),
               rar=(_R+'strepmix/rdh_hac.fastq', _R+'rdh275/raw/**/*.pod5', _R+'strepmix/CP149486.fa', 1793507, 'S. pyogenes'), vt=_R+'rdh275/truth/RDH275__202311/', rids=None),
 'kleb':  dict(dom=(_R+'varied/AJ292_KVAR/hac.fastq', _R+'varied/AJ292_KVAR/raw/**/*.pod5', _R+'pairs_ref/ajvar.fa', 5445132, 'K. variicola'),
               rar=(_R+'kpc2_pool/pooled.fastq', _R+'kpc2_pool/pooled.pod5', _R+'pairs_ref/kpc2.fa', 5664404, 'K. pneumoniae'), vt=_R+'kpc2_truth/KPC2__202310/', rids=_R+'mockmix/kpc2_mapped.ids'),
 'gut':   dict(dom=(_R+'varied/ECOLI_25922/hac.fastq', _R+'varied/ECOLI_25922/raw/**/*.pod5', _R+'pairs_ref/ecoli25922.fa', 5209985, 'E. coli'),
               rar=(_R+'varied/SALM_10708/hac.fastq', _R+'varied/SALM_10708/raw/**/*.pod5', _R+'pairs_ref/salm10708.fa', 4801704, 'Salmonella'), vt=None, rids=None)}[PAIR]
if CFG['vt']: os.environ['VAR_TRUTH'] = CFG['vt']
import var_eval_lib as V
from nirai.triage import triage
MAXM = int(os.environ.get('MAXM', 40)); NC = '' if MAXM == 40 else '_nocap'; TAG = sys.argv[1]; RD = float(sys.argv[2]); DS = [int(x) for x in sys.argv[3:]] or [5, 10]
DOMD = float(os.environ.get('DOMD', 40)); CH = 2000; STRIDE = 500; BLOCK = 400; K = 10; RK = 3
torch.set_num_threads(16); faiss.omp_set_num_threads(16); R0 = os.path.expanduser('~/rawsamble_work/'); MD = R0 + 'strepmix/'
DOMFQ, DOMPOD, DOMREF, DOMGEN, DOMNAME = CFG['dom']; RARFQ, RARPOD, RARREF, RARGEN, RARNAME = CFG['rar']; PRE = '' if PAIR == 'strep' else PAIR + '_'
TAG0 = TAG; TAG = PRE + TAG; OT = TAG + NC
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_' + ('strepmix' if PAIR == 'strep' else PAIR + 'mix') + NC + '.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
def chain(pts, tol=0.1, slack=600, smin=0.55, smax=1.8):
    n = len(pts); P_, Q_ = pts[:, 0], pts[:, 1]; best = (1, None)
    for x in range(n):
        di, dj = P_ - P_[x], Q_ - Q_[x]; ys = np.flatnonzero((di > 0) & (dj > 0) & (dj >= smin * di) & (dj <= smax * di))
        if len(ys) == 0: continue
        s = dj[ys] / di[ys]; M = (di[None, :] > 0) & (dj[None, :] > 0) & (np.abs(dj[None, :] - s[:, None] * di[None, :]) <= tol * di[None, :] + slack)
        cnt = M.sum(1) + 1
        if cnt.max() > best[0]: m = M[cnt.argmax()].copy(); m[x] = True; best = (int(cnt.max()), m)
    return best[1] if best[1] is not None else np.zeros(n, bool)
def feat(job):
    i, j, vv = job; u = {}
    for cq, ct, s, g in vv:
        if g <= 0.08: continue
        k = (cq, ct)
        if k not in u or s > u[k]: u[k] = s
    if len(u) < 3: return None
    pts = np.array(sorted((x, y, s) for (x, y), s in u.items()))[:MAXM]; m = chain(pts)
    if m.sum() < 3: return None
    c = pts[m]; hi = pts[pts[:, 2] >= 0.85]; n85 = int(chain(hi).sum()) if len(hi) >= 3 else 0
    return (i, j, int(m.sum()), float((c[:, 2] - 0.70).clip(0).sum()), int(c[:, 0].min()), int(c[:, 0].max()), n85)
def readfq(path):
    d = {}
    with open(path) as f:
        rec = []
        for l in f:
            rec.append(l)
            if len(rec) == 4: d[rec[0][1:].split()[0]] = ''.join(rec); rec = []
    return d
# ---- build the mix (cached): dominant reads in file order up to DOMD x, rare reads at random up to RD x, random arrival order
MIXF = MD + f'mix_{TAG}.pkl'
if not os.path.exists(MIXF):
    dfq = readfq(DOMFQ); rfq = readfq(RARFQ); rng = np.random.default_rng(7)
    dn = sorted(dfq); rng.shuffle(dn); dpick = []; b = 0
    for n in dn:
        dpick.append(n); b += len(dfq[n].split('\n')[1])
        if b >= DOMD * DOMGEN: break
    ok = set(open(CFG['rids']).read().split()) if CFG['rids'] else None; rn = sorted(n for n in rfq if ok is None or n in ok); rng.shuffle(rn); rpick = []; b = 0
    for n in rn:
        rpick.append(n); b += len(rfq[n].split('\n')[1])
        if b >= RD * RARGEN: break
    allnames = dpick + rpick; key = rng.random(len(allnames)); order = np.argsort(key, kind='stable'); names = [allnames[i] for i in order]
    org = {n: 'D' for n in dpick}; org.update({n: 'R' for n in rpick}); fq = {**{n: dfq[n] for n in dpick}, **{n: rfq[n] for n in rpick}}
    pickle.dump(dict(names=names, org=org, fq=fq), open(MIXF, 'wb'))
M = pickle.load(open(MIXF, 'rb')); names, org, fq = M['names'], M['org'], M['fq']; N = len(names); qlen = {n: len(fq[n].split('\n')[1]) for n in names}; real = np.array([qlen[n] for n in names]); isR = np.array([org[n] == 'R' for n in names])
P(f'\n=== close-pair mix {TAG}: {N} reads; dominant {DOMNAME} {int((~isR).sum())} reads {real[~isR].sum()/1e6:.0f} Mb ({real[~isR].sum()/DOMGEN:.1f}x); rare {RARNAME} {int(isR.sum())} reads {real[isR].sum()/1e6:.1f} Mb ({real[isR].sum()/RARGEN:.1f}x), {100*real[isR].sum()/real.sum():.1f}% of bases ===')
CACHE = MD + f'pairs_{TAG}{NC}.pkl'
if not os.path.exists(CACHE):
    src = open(os.path.dirname(os.path.abspath(__file__)) + '/overlap_train.py').read(); ns = {}
    exec(re.search(r'class Enc\(nn\.Module\):.*?\n(?=net = )', src, re.S).group(0), {'nn': torch.nn, 'F': torch.nn.functional, 'torch': torch}, ns)
    net = ns['Enc'](); net.load_state_dict(torch.load(R0 + 'melb2/moves/overlap_enc_v4.pt')); net.eval(); sig = {}
    def load(files, sel):
        for f in files:
            with pod5.Reader(f) as rd:
                have = [i for i in map(str, rd.read_ids) if i in sel]
                if not have: continue
                for rec in rd.reads(selection=have):
                    x = rec.signal.astype(np.float32); m = np.median(x); sig[str(rec.read_id)] = np.clip((x - m) / (1.4826 * np.median(np.abs(x - m)) + 1e-6), -4, 4).astype(np.float16)
    load(sorted(glob.glob(DOMPOD, recursive=True)), {n for n in names if org[n] == 'D'}); load(sorted(glob.glob(RARPOD, recursive=True)), {n for n in names if org[n] == 'R'})
    P(f'signals loaded {len(sig)} of {N}; exact search stride {STRIDE}, blocks of {BLOCK}')
    index = faiss.IndexFlatIP(64); RID = []; CP = []; PAIRS = []; siglen = {}; pool = Pool(12)
    for b0 in range(0, N, BLOCK):
        E, rr, cc = [], [], []
        with torch.no_grad():
            for i in range(b0, min(N, b0 + BLOCK)):
                if names[i] not in sig: continue
                x = sig[names[i]]; siglen[i] = len(x); cs = np.arange(CH // 2, len(x) - CH // 2, STRIDE)
                if len(cs) == 0: continue
                E.append(net(torch.tensor(np.stack([x[c - CH // 2: c + CH // 2].astype(np.float32) for c in cs]))[:, None]).numpy()); rr += [i] * len(cs); cc += list(cs)
        if not E: continue
        E = np.ascontiguousarray(np.concatenate(E), dtype=np.float32)
        if index.ntotal:
            D_, I_ = index.search(E, K); RIDa = np.array(RID); CPa = np.array(CP); votes = collections.defaultdict(list)
            for q in range(len(E)):
                gap = float(D_[q, 0] - D_[q, K - 1])
                for rk in range(RK):
                    t = I_[q, rk]
                    if t >= 0 and D_[q, rk] >= 0.70: votes[(rr[q], int(RIDa[t]))].append((int(cc[q]), int(CPa[t]), float(D_[q, rk]), gap))
            for o in pool.imap_unordered(feat, [(i, j, vv) for (i, j), vv in votes.items() if len(vv) >= 3], chunksize=64):
                if o is not None: PAIRS.append(o)
        index.add(E); RID += rr; CP += cc
        if (b0 // BLOCK) % 20 == 0: P(f'  block {b0 // BLOCK}/{N // BLOCK}: bank {index.ntotal} chunks, pairs {len(PAIRS)}')
    pickle.dump(dict(PAIRS=PAIRS, siglen=siglen), open(CACHE, 'wb')); pool.close()
D = pickle.load(open(CACHE, 'rb')); F = np.array(D['PAIRS']); siglen = D['siglen']
ii = F[:, 0].astype(int); jj = F[:, 1].astype(int); cross = isR[ii] != isR[jj]
def recs_from(mask):
    out = {r: [] for r in names}
    for k in np.flatnonzero(mask):
        i, j, n, S, lo, hi, n85 = F[k]; i, j = int(i), int(j); f = qlen[names[i]] / siglen[i]; out[names[i]].append((names[j], int(max(0, lo - CH // 2) * f), int(min(siglen[i], hi + CH // 2) * f)))
    return out
sc = F[:, 3] >= 1.0
P(f'pairs with score>=1.0: {int(sc.sum())}; between the two species {int((sc & cross).sum())} ({100*(sc & cross).sum()/max(1,sc.sum()):.2f}%)')
for lab, qm in (('rare (pathogen) query reads', isR), ('dominant query reads', ~isR)):
    qi = np.flatnonzero(qm); has = np.zeros(N, bool); hasx = np.zeros(N, bool)
    has[ii[sc]] = True; hasx[ii[sc & cross]] = True
    P(f'  {lab}: {int(has[qi].sum())} of {len(qi)} have an overlap; {int(hasx[qi].sum())} have a cross-species overlap ({100*hasx[qi].sum()/max(1,len(qi)):.1f}%)')
ARMS = {'score>=1.0 (all pairs)': recs_from(sc), 'score>=1.0 (same-species pairs only)': recs_from(sc & ~cross)}
def cov(sel, ref, tag, want):
    import pysam
    sel = [i for i in sel if isR[i] == want]; d = MD + f'cov_{OT}_{tag}_{"R" if want else "D"}'; os.makedirs(d, exist_ok=True); fa = d + '/reads.fastq'
    with open(fa, 'w') as o: o.writelines(fq[names[i]] for i in sel)
    with open(d + '/a.sam', 'wb') as o: subprocess.run(['minimap2', '-ax', 'map-ont', '-t', '8', '--secondary=no', ref, fa], stdout=o, stderr=subprocess.DEVNULL)
    pysam.view('-F', '2308', '-q', '10', '-b', '-o', d + '/f.bam', d + '/a.sam', catch_stdout=False); pysam.sort('-o', d + '/a.bam', d + '/f.bam'); pysam.index(d + '/a.bam')
    dp = np.array([int(l.rsplit('\t', 1)[1]) for l in pysam.samtools.depth('-a', d + '/a.bam', catch_stdout=True).splitlines()])
    os.remove(d + '/a.sam'); os.remove(d + '/f.bam')
    return [float(dp.mean())] + [float(100 * (dp >= t).mean()) for t in (1, 3, 5, 10)]
def line(label, sel, tag):
    if os.environ.get('ASMONLY'): return
    r = cov(sel, RARREF, tag, True); d = cov(sel, DOMREF, tag, False); sel = np.asarray(sel)
    vr = V.score(MD + f'cov_{OT}_{tag}_R/reads.fastq', MD + f'var_{OT}_{tag}', threads=16) if CFG['vt'] else None
    rb = real[sel][isR[sel]].sum() / 1e6; db = real[sel][~isR[sel]].sum() / 1e6
    P(f"{label:<34} pathogen kept {rb:5.1f} of {real[isR].sum()/1e6:.1f} Mb: depth {r[0]:.1f}x, >=1x {r[1]:.1f}% >=3x {r[2]:.1f}% >=5x {r[3]:.1f}% >=10x {r[4]:.1f}% | dominant kept {db:5.0f} of {real[~isR].sum()/1e6:.0f} Mb: depth {d[0]:.1f}x, >=10x {d[4]:.1f}% " + (f" | pathogen SNP F1 {vr['SNP']['F1']:.2f} indel F1 {vr['indel']['F1']:.2f}" if vr else ''))
def at_bases(order, b): return order[: int(np.searchsorted(np.cumsum(real[order]), b)) + 1]
rng = np.random.default_rng(1)
if not (os.environ.get('ADAPTONLY') or os.environ.get('GATEONLY')): line('ALL reads', np.arange(N), 'all')
for Dd in ([] if (os.environ.get('ADAPTONLY') or os.environ.get('GATEONLY')) else DS):
    for ai, (lab, sr) in enumerate(ARMS.items()):
        ch = triage(names, qlen, sr, Dd, length_correct=False); sel = np.flatnonzero(ch); b = real[sel].sum(); tag = f'a{ai}D{Dd}'
        P(f'-- {lab}, D={Dd}: chosen {100*ch.mean():.1f}% of reads, saving {100*(1-b/real.sum()):.1f}% of all bases; pathogen bases kept {100*real[sel][isR[sel]].sum()/real[isR].sum():.1f}%, dominant bases kept {100*real[sel][~isR[sel]].sum()/real[~isR].sum():.1f}%')
        line('  seeder', sel, tag)
        if ai == 0:
            line('  first-come, same bases', at_bases(np.arange(N), b), tag + '_fc')
            for k in range(2): line(f'  random {k}, same bases', at_bases(rng.permutation(N), b), f'{tag}_r{k}')
def asm(label, sel, tag):
    sel = [i for i in sel if isR[i]]; d = MD + f'asm_{OT}_{tag}'; os.makedirs(d, exist_ok=True); fa = d + '/reads.fastq'
    with open(fa, 'w') as o: o.writelines(fq[names[i]] for i in sel)
    bases = real[sel].sum()
    subprocess.run(['flye', '--nano-hq', fa, '--genome-size', str(RARGEN), '--out-dir', d + '/flye', '--threads', '12'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    af = d + '/flye/assembly.fasta'
    if not os.path.exists(af): P(f'{label:<34} pathogen {bases/1e6:6.1f} Mb ({bases/RARGEN:.1f}x): NO ASSEMBLY'); return
    L = []; seq = None
    for l in open(af):
        if l[0] == '>': L.append(0)
        else: L[-1] += len(l.strip())
    L.sort(reverse=True); tot = sum(L); acc = 0
    for x in L:
        acc += x
        if acc >= tot / 2: n50 = x; break
    paf = subprocess.run(['minimap2', '-cx', 'asm5', '-t', '8', '--secondary=no', RARREF, af], capture_output=True, text=True).stdout
    iv = []; mt = bl = nm = 0
    for l in paf.splitlines():
        f = l.split('\t')
        if 'tp:A:P' not in l: continue
        iv.append((int(f[7]), int(f[8]))); mt += int(f[9]); bl += int(f[10]); nm += int([x for x in f[12:] if x.startswith('NM:i:')][0][5:])
    iv.sort(); cv = 0; e = -1
    for a, b in iv:
        a = max(a, e); cv += max(0, b - a); e = max(e, b)
    P(f'{label:<34} pathogen {bases/1e6:6.1f} Mb ({bases/RARGEN:.1f}x): contigs {len(L)}, total {tot/1e6:.2f} Mb, N50 {n50/1e6:.2f} Mb, reference covered {100*cv/RARGEN:.1f}%, errors per 100 kb aligned {100000*nm/max(1,bl):.1f} (identity {100*(1-nm/max(1,bl)):.3f}%)')
def adaptive():
    PRE_B = int(os.environ.get('PREFIX', 500)); TAU = 0.25; WIN = 1000
    wd = MD + f'adapt_{OT}/'; os.makedirs(wd, exist_ok=True)
    with open(wd + 'ref.fa', 'w') as o:
        for tg, rf in (('D', DOMREF), ('R', RARREF)):
            for l in open(rf): o.write(('>' + tg + '|' + l[1:]) if l[0] == '>' else l)
    with open(wd + 'full.fq', 'w') as o, open(wd + 'pre.fa', 'w') as p:
        for n in names:
            r = fq[n].split('\n'); o.write(fq[n]); p.write('>' + n + '\n' + r[1][:PRE_B] + '\n')
    def mm(q, out):
        with open(out, 'w') as o: subprocess.run(['minimap2', '-x', 'map-ont', '-t', '16', wd + 'ref.fa', q], stdout=o, stderr=subprocess.DEVNULL)
        best = {}
        for l in open(out):
            f = l.split('\t')
            if int(f[11]) < 5: continue
            n = f[0]; sp, ct = f[5].split('|', 1); m = int(f[9])
            if n not in best or m > best[n][0]: best[n] = (m, sp, f[5], int(f[7]), int(f[8]))
        return best
    pre = mm(wd + 'pre.fa', wd + 'pre.paf')
    full = {}
    with open(wd + 'full.paf', 'w') as o: subprocess.run(['minimap2', '-x', 'map-ont', '-t', '16', '--secondary=yes', '-N', '3', wd + 'ref.fa', wd + 'full.fq'], stdout=o, stderr=subprocess.DEVNULL)
    for l in open(wd + 'full.paf'):
        f = l.split('\t')
        if int(f[11]) < 5: continue
        k = (f[0], f[5].split('|', 1)[0]); m = int(f[9])
        if k not in full or m > full[k][0]: full[k] = (m, f[5], int(f[7]), int(f[8]))
    sizes = {}
    for tg, rf in (('D', DOMREF), ('R', RARREF)):
        c = None
        for l in open(rf):
            if l[0] == '>': c = tg + '|' + l[1:].split()[0]; sizes[c] = 0
            else: sizes[c] += len(l.strip())
    def run(Dd, oracle, enrich=False):
        dep = {c: np.zeros(sz // WIN + 2) for c, sz in sizes.items()}; sel = []; mis = 0; unk = 0
        for i, n in enumerate(names):
            sp = ('R' if isR[i] else 'D') if oracle else (pre[n][1] if n in pre else None)
            if sp is not None and not oracle and sp != ('R' if isR[i] else 'D'): mis += 1
            if sp is None: unk += 1; sel.append(i); continue
            if enrich:
                if sp == 'R': sel.append(i)
                continue
            h = full.get((n, sp))
            if h is None: sel.append(i); continue
            w0, w1 = h[2] // WIN, max(h[2] // WIN, (h[3] - 1) // WIN); d = dep[h[1]][w0:w1 + 1]
            if np.mean(np.maximum(0, Dd - d)) / Dd >= TAU: sel.append(i); dep[h[1]][w0:w1 + 1] += 1
        return np.array(sel), mis, unk
    allb = real.sum()
    for lab, Dd, orc, enr in [('target-only enrichment (eject all but pathogen), prefix-classified', 0, False, True), ('target-only enrichment, species known', 0, True, True)] + [(f'depth-capped adaptive D={d}, prefix-classified', d, False, False) for d in DS] + [(f'depth-capped adaptive D={d}, species known', d, True, False) for d in DS]:
        sel, mis, unk = run(Dd, orc, enr); kept = real[sel].sum(); ej = np.ones(N, bool); ej[sel] = False; pcost = np.minimum(real[ej], PRE_B).sum(); tot = kept + pcost
        P(f'-- ADAPTIVE {lab}: accepted {100*len(sel)/N:.1f}% of reads; basecalled {100*tot/allb:.1f}% of all bases (kept {100*kept/allb:.1f}% + ejected prefixes {100*pcost/allb:.1f}%, prefix {PRE_B} bases) = saving {100*(1-tot/allb):.1f}%; pathogen bases kept {100*real[sel][isR[sel]].sum()/real[isR].sum():.1f}%, dominant kept {100*real[sel][~isR[sel]].sum()/real[~isR].sum():.1f}%; misclassified {mis}, unclassified {unk}')
        tg = ('ad_' + ('e' if enr else f'd{Dd}') + ('o' if orc else 'p'))
        line('  adaptive', sel, tg)
        line('  first-come, same basecalled bases', at_bases(np.arange(N), tot), tg + '_fc')

def gatearm():
    from nirai.gate_cnn import load_cnn_gate
    from nirai.gate import CalibratedGate
    from nirai.features import read_pa
    NP = 5000; win = {}
    for pat, tg in ((DOMPOD, 'D'), (RARPOD, 'R')):
        sel = {n for n in names if org[n] == tg}
        for f in sorted(glob.glob(pat, recursive=True)):
            with pod5.Reader(f) as rd:
                have = [i for i in map(str, rd.read_ids) if i in sel]
                if not have: continue
                for rec in rd.reads(selection=have):
                    x = read_pa(rec)
                    if len(x) >= NP: win[str(rec.read_id)] = x[:NP].astype(np.float16)
    P(f'gate windows: {len(win)} of {N} reads have >= 1.0 s of signal (shorter reads are always basecalled)')
    g = load_cnn_gate(R0 + '../thusumbu_repo/models/nirai_gate_cnn_1.0s.pt'); have = [n for n in names if n in win]
    ref = g.run_reference(np.stack([win[n] for n in have[:500]]).astype(np.float32)); sc = g.score(np.stack([win[n] for n in have]).astype(np.float32), ref, 'native'); score = dict(zip(have, sc))
    cg = CalibratedGate(keep=0.98, anchor='median', offset_warmup=3000); dec = {}
    for n in names:
        for r, s_, d in cg.push(n, score.get(n, float('nan'))): dec[r] = d
    for r, s_, d in cg.flush(): dec[r] = d
    skip = np.array([dec.get(n, 'basecall') == 'skip' for n in names])
    Q = np.array([-10 * np.log10(np.mean(10.0 ** (-(np.frombuffer(fq[n].split('\n')[3].encode(), np.uint8).astype(float) - 33) / 10))) for n in names]); low = Q < 10
    for lab, m in (('pathogen reads', isR), ('abundant reads', ~isR)):
        P(f'  gate on {lab}: {int(m.sum())} reads, Q<10 {100*low[m].mean():.1f}%; skipped {100*skip[m].mean():.1f}% of reads ({100*real[skip&m].sum()/real[m].sum():.1f}% of bases); caught {100*(skip&low&m).sum()/max(1,(low&m).sum()):.1f}% of the low reads; good reads kept {100*(~skip&~low&m).sum()/max(1,(~low&m).sum()):.1f}%; precision of skips {100*(skip&low&m).sum()/max(1,(skip&m).sum()):.1f}%')
    keep = ~skip; rg = np.random.default_rng(3)
    sc_ = ARMS['score>=1.0 (all pairs)']
    def arm(lab, sel, tag):
        b = real[sel].sum(); P(f'-- GATE {lab}: basecalled {100*b/real.sum():.1f}% of bases (saving {100*(1-b/real.sum()):.1f}%); pathogen bases kept {100*real[sel][isR[sel]].sum()/real[isR].sum():.1f}%; low-Q reads kept in pathogen set {int(low[sel][isR[sel]].sum())}')
        line('  ' + lab, sel, tag); line('  first-come, same bases', at_bases(np.arange(N), b), tag + '_fc'); line('  random, same bases', at_bases(rg.permutation(N), b), tag + '_r')
    arm('gate alone (median anchor, keep 0.98)', np.flatnonzero(keep), 'g')
    for Dd in DS:
        arm(f'triage D={Dd} alone', np.flatnonzero(triage(names, qlen, sc_, Dd, length_correct=False)), f'gt{Dd}')
        arm(f'gate + triage D={Dd}', np.flatnonzero(triage(names, qlen, sc_, Dd, length_correct=False, eligible=keep) & keep), f'ggt{Dd}')

if os.environ.get('GATE'):
    gatearm()
if os.environ.get('ADAPT'):
    adaptive()
if os.environ.get('ASM'):
    P('-- ASSEMBLY of pathogen reads only (Flye --nano-hq, labelled species)')
    asm('ALL reads', np.arange(N), 'all')
    for Dd in DS:
        for ai, (lab, sr) in enumerate(ARMS.items()):
            ch = triage(names, qlen, sr, Dd, length_correct=False); sel = np.flatnonzero(ch); b = real[sel].sum(); tag = f'a{ai}D{Dd}'
            asm(f'D={Dd} triage ' + ('(all pairs)' if ai == 0 else '(same-species oracle)'), sel, tag)
            if ai == 0:
                asm(f'D={Dd} first-come, same bases', at_bases(np.arange(N), b), tag + '_fc')
                asm(f'D={Dd} random, same bases', at_bases(rng.permutation(N), b), tag + '_r0')
P('PAIRMIX_DONE ' + TAG)
