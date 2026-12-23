"""Mock mix: a dominant genome (KPC2, K. pneumoniae, reads that map to the KPC2 reference only; ~44x) plus a RARE genome (S. aureus BPH2947, own reads) at a chosen depth, arriving in random order.
Question: does the triage keep the rare genome (low depth, target D) while thinning the dominant one, compared with first-come and random subsets of the SAME bases?
Frozen v4 seeder, zero-shot; exact faiss search (K=10, blocks of 400 reads), keep rank<3 and sim>=0.70; per-pair chain score S (crowd filter ON) -> arms by rule -> nirai.triage (shorts always basecalled) at D.
Scores: KPC2 SNP/indel F1 (var_eval_lib); S. aureus share of the Flye reference (built from 60x of its own reads) covered at >=1x/3x/5x and mean depth; bases kept per genome.
usage: mockmix_saur.py TAG SA_DEPTH [D ...]   (e.g. mockmix_saur.py r6 6 5 10) -> results/nirai_mockmix_saur.txt, cache in mockmix/"""
import os, sys, re, glob, pickle, subprocess, collections, numpy as np, pod5, torch
from multiprocessing import Pool
sys.path.append(os.path.expanduser('~/rawsamble_work/pylibs')); import faiss
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)).rsplit('/scripts', 1)[0])
import var_eval_lib as V
from nirai.triage import triage
MAXM = int(os.environ.get('MAXM', 40)); NC = '' if MAXM == 40 else '_nocap'; TAG = sys.argv[1]; SAD = float(sys.argv[2]); DS = [int(x) for x in sys.argv[3:]] or [5, 10]; CH = 2000; STRIDE = 500; BLOCK = 400; K = 10; RK = 3
torch.set_num_threads(16); faiss.omp_set_num_threads(16); R0 = os.path.expanduser('~/rawsamble_work/'); PD = R0 + 'kpc2_pool/'; MD = R0 + 'mockmix/'; SA = R0 + 'varied/SAUR_BPH2947/'; SAREF = MD + 'saur_asm/assembly.fasta'; SAGEN = 3.08e6
LENTAB = os.environ.get('LENTAB'); SUF = os.environ.get('SUF', '') + NC; OT = TAG + SUF   # LENTAB = json {edges, recall}: seeder length-correction table (see mockmix_lencorr.py); SUF = suffix for output dirs
if LENTAB:
    import json, nirai.triage as TT; _t = json.load(open(LENTAB)); TT.RECALL_BY_LEN = tuple(zip(_t['edges'], _t['recall']))
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_mockmix_saur' + ('_lencorr' if LENTAB else '') + NC + '.txt'), 'a')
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
# ---- build the mix (cached)
MIXF = MD + f'mix_{TAG}.pkl'
if not os.path.exists(MIXF):
    kfq = readfq(PD + 'pooled.fastq'); mapped = set(open(MD + 'kpc2_mapped.ids').read().split()); kn = list(dict.fromkeys(n for n in (l.split('\t')[0] for l in open(PD + 'online.paf')) if n in kfq and n in mapped))
    sfq = readfq(SA + 'hac.fastq'); rng = np.random.default_rng(7); sn = sorted(sfq); rng.shuffle(sn); pick = []; b = 0
    for n in sn:
        pick.append(n); b += len(sfq[n].split('\n')[1])
        if b >= SAD * SAGEN: break
    key = np.r_[np.arange(len(kn)) / len(kn), rng.random(len(pick))]; allnames = kn + pick; order = np.argsort(key, kind='stable'); names = [allnames[i] for i in order]
    org = {n: 'K' for n in kn}; org.update({n: 'S' for n in pick}); fq = {**{n: kfq[n] for n in kn}, **{n: sfq[n] for n in pick}}
    pickle.dump(dict(names=names, org=org, fq=fq), open(MIXF, 'wb'))
M = pickle.load(open(MIXF, 'rb')); names, org, fq = M['names'], M['org'], M['fq']; N = len(names); qlen = {n: len(fq[n].split('\n')[1]) for n in names}; real = np.array([qlen[n] for n in names]); isS = np.array([org[n] == 'S' for n in names])
P(f'\n=== mock mix {TAG}: {N} reads, KPC2 {int((~isS).sum())} reads {real[~isS].sum()/1e6:.0f} Mb ({real[~isS].sum()/5.67e6:.1f}x), S. aureus {int(isS.sum())} reads {real[isS].sum()/1e6:.1f} Mb ({real[isS].sum()/SAGEN:.1f}x), S. aureus share of bases {100*real[isS].sum()/real.sum():.1f}% ===')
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
    load([PD + 'pooled.pod5'], {n for n in names if org[n] == 'K'}); load(sorted(glob.glob(SA + 'raw/**/*.pod5', recursive=True)), {n for n in names if org[n] == 'S'})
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
        if (b0 // BLOCK) % 5 == 0: P(f'  block {b0 // BLOCK}/{N // BLOCK}: bank {index.ntotal} chunks, pairs {len(PAIRS)}')
    pickle.dump(dict(PAIRS=PAIRS, siglen=siglen), open(CACHE, 'wb')); pool.close()
D = pickle.load(open(CACHE, 'rb')); F = np.array(D['PAIRS']); siglen = D['siglen']
def recs_from(mask):
    out = {r: [] for r in names}
    for k in np.flatnonzero(mask):
        i, j, n, S, lo, hi, n85 = F[k]; i, j = int(i), int(j); f = qlen[names[i]] / siglen[i]; out[names[i]].append((names[j], int(max(0, lo - CH // 2) * f), int(min(siglen[i], hi + CH // 2) * f)))
    return out
ARMS = {'score>=1.0 (crowd ON)': recs_from(F[:, 3] >= 1.0), 'score>=0.5 (crowd ON)': recs_from(F[:, 3] >= 0.5), 'old rule (sim>=0.85, chain>=3)': recs_from(F[:, 6] >= 3)}
P('pairs per arm: ' + '; '.join(f'{k}: {sum(len(v) for v in r.values())}' for k, r in ARMS.items()))
def sa_cov(sel, tag):
    d = MD + f'cov_{OT}_{tag}'; os.makedirs(d, exist_ok=True); fa = d + '/reads.fastq'
    with open(fa, 'w') as o: o.writelines(fq[names[i]] for i in sel)
    sh = f"export PATH=/home/sgomathi/miniconda3/bin:$PATH; minimap2 -ax map-ont -t 8 --secondary=no {SAREF} {fa} 2>/dev/null | samtools view -F 2308 -q 10 -u - | samtools sort -@4 -o {d}/a.bam - ; samtools depth -a {d}/a.bam | awk '{{n++;s+=$3;if($3>=1)a++;if($3>=3)b++;if($3>=5)c++;if($3>=10)e++}}END{{printf \"%.2f %.1f %.1f %.1f %.1f\",s/n,100*a/n,100*b/n,100*c/n,100*e/n}}'"
    r = subprocess.run(['bash', '-c', sh], capture_output=True, text=True).stdout.split(); return [float(x) for x in r]
def kpc2_score(sel, tag):
    d = MD + f'var_{OT}_{tag}'; os.makedirs(d, exist_ok=True)
    with open(d + '/reads.fastq', 'w') as o: o.writelines(fq[names[i]] for i in sel)
    return V.score(d + '/reads.fastq', d, threads=16)
def line(label, sel, tag, var=True):
    s = sa_cov(sel, tag); kb = real[sel][~isS[sel]].sum() / 1e6; sb = real[sel][isS[sel]].sum() / 1e6; txt = f"{label:<30} KPC2 {kb:6.0f} Mb  S.aureus kept {sb:5.1f} of {real[isS].sum()/1e6:.1f} Mb | S.aureus ref depth {s[0]:.1f}x, covered >=1x {s[1]:.1f}% >=3x {s[2]:.1f}% >=5x {s[3]:.1f}%"
    if var: r = kpc2_score(sel, tag); txt += f" | KPC2 SNP F1 {r['SNP']['F1']:.2f} indel F1 {r['indel']['F1']:.2f}"
    P(txt)
def at_bases(order, b): return order[: int(np.searchsorted(np.cumsum(real[order]), b)) + 1]
rng = np.random.default_rng(1)
if LENTAB: ARMS = dict(list(ARMS.items())[:1])
else: line('ALL reads', np.arange(N), 'all')
for Dd in DS:
    for ai, (lab, sr) in enumerate(ARMS.items()):
        ch = triage(names, qlen, sr, Dd, length_correct=bool(LENTAB)); sel = np.flatnonzero(ch); b = real[sel].sum(); tag = f'a{ai}D{Dd}'; main = ai == 0
        P(f'-- {lab}, D={Dd}: chosen {100*ch.mean():.1f}% of reads, saving {100*(1-b/real.sum()):.1f}% of all bases; S. aureus bases kept {100*real[sel][isS[sel]].sum()/real[isS].sum():.1f}%, KPC2 bases kept {100*real[sel][~isS[sel]].sum()/real[~isS].sum():.1f}%')
        line('  seeder', sel, tag, var=main); line('  first-come, same bases', at_bases(np.arange(N), b), tag + '_fc', var=main)
        for k in range(2): line(f'  random {k}, same bases', at_bases(rng.permutation(N), b), f'{tag}_r{k}', var=main)
P('MOCKMIX_DONE ' + TAG)
