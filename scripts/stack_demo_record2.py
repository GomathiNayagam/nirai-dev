"""Record a real Nirai Stack call for the animated demo (generic version): picks, after a seeder pass over the first NBANK reads of an arrival-ordered stream, a read of 40-110k samples with many partners.
env: POD5, ORDER (tsv: read_id, start_sample first two columns, header), REF (fasta), HACFQ (fastq with calls), NBANK, SKIP (candidates to skip, to get a different read), OUT"""
import os, sys, json, subprocess, collections, numpy as np, torch, pod5
import nirai.stack as ST
from nirai.seeder import Seeder, partners_from_chains
torch.set_num_threads(4); W = os.path.expanduser('~/rawsamble_work/livetest/'); E = os.environ; REF = E['REF']; NB = int(E.get('NBANK', 1500)); SKIP = int(E.get('SKIP', 0)); OUT = E['OUT']
rows = [l.split('\t') for l in open(E['ORDER'])][1:]; rows.sort(key=lambda r: int(r[1])); ids = [r[0] for r in rows[:NB + 60]]
sig = {}
with pod5.Reader(E['POD5']) as rd:
    for r in rd.reads(selection=ids): sig[str(r.read_id)] = r.signal
sd = Seeder(threads=4); chains = {}
for k in range(0, NB, 100):
    nm = ids[k:k + 100]; chains.update(sd.add_reads_chains(nm, [sig[n] for n in nm]))
cn = ids[NB:NB + 60]; ch2 = sd.add_reads_chains(cn, [sig[n] for n in cn]); chains.update(ch2)
cands = sorted([(len(set(p[0] for p in ch2[n] if p[1] >= 1.0)), n) for n in cn if 40000 <= len(sig[n]) <= 110000], reverse=True)
print('candidates', cands[:6], flush=True); target = cands[SKIP][1]; P = partners_from_chains(chains, target, 1.0)
print('target', target, 'partners', len(P), flush=True); pt = [(sig[p], lo, hi, sl, ic) for p, sc, lo, hi, sl, ic in P if p in sig]
caller = ST.StackCaller(); net = ST.StackNet(True); net.load_state_dict(torch.load(ST.READ_WEIGHTS, map_location='cpu')); net.eval()
bb_raw = sig[target]; bb = ST.normalize(bb_raw); S = ST.WIN; stride = 900; off = (S - stride) // 2; Pn = [(ST.normalize(s), lo, hi, sl, ic) for s, lo, hi, sl, ic in pt]
def run(X, cf):
    with torch.no_grad(): lp = net(torch.from_numpy(X)[None], torch.from_numpy(np.ones((1, len(X)), bool)), torch.from_numpy(cf)[None])[0]
    a = lp.argmax(-1).numpy(); prev = 0; em = []
    for f, c in enumerate(a):
        if c != prev and c != 0: em.append((f, ST.BASES[c - 1]))
        prev = c
    return em, len(a)
q = lambda v: [round(float(x), 2) for x in v]; wins = []; w0 = 0
while w0 + S <= len(bb) and len(wins) < 10:
    al = []; coarse = []
    for sg, lo, hi, sl, ic in Pn:
        if not (lo <= w0 and w0 + S <= hi): continue
        o = ST.align(bb, w0, w0 + S, sg, sl * w0 + ic)
        if o is None: continue
        st = int(sl * w0 + ic); seg = sg[max(0, st):max(0, st) + S]
        if len(seg) < S // 2: continue
        al.append(o); coarse.append(np.interp(np.linspace(0, len(seg) - 1, ST.T), np.arange(len(seg)), seg).astype(np.float32))
        if len(al) >= 3: break
    if len(al) < 2: w0 += stride; continue
    grid = np.interp(np.linspace(0, S - 1, ST.T), np.arange(S), bb[w0:w0 + S]).astype(np.float32)
    X = np.zeros((4, ST.T), np.float32); X[0] = grid; cf = np.zeros((4, 2), np.float32); cf[0, 1] = 1.0; mk = np.zeros(4, bool); mk[0] = True
    for i, o in enumerate(al): X[1 + i] = o[0]; cf[1 + i] = ST.cost_features([o[1]])[1]
    mk[1:1 + len(al)] = True
    with torch.no_grad(): lp = net(torch.from_numpy(X)[None], torch.from_numpy(mk)[None], torch.from_numpy(cf)[None])[0]
    def emis(lp):
        a = lp.argmax(-1).numpy(); prev = 0; em = []
        for f, c in enumerate(a):
            if c != prev and c != 0: em.append((f, ST.BASES[c - 1]))
            prev = c
        return em, len(a)
    em, F = emis(lp); X1 = np.zeros((4, ST.T), np.float32); X1[0] = grid; mk1 = np.zeros(4, bool); mk1[0] = True
    with torch.no_grad(): lp1 = net(torch.from_numpy(X1)[None], torch.from_numpy(mk1)[None], torch.from_numpy(cf)[None])[0]
    em1, _ = emis(lp1); keep = lambda f: off <= (f + 0.5) * S / F < off + stride
    wins.append(dict(w0=int(w0), grid=q(grid), coarse=[q(c) for c in coarse], aligned=[q(o[0]) for o in al], costs=[round(float(o[1]), 3) for o in al], F=F,
                     stack=[(int(f), b, bool(keep(f))) for f, b in em], single=[(int(f), b, bool(keep(f))) for f, b in em1])); w0 += stride; print('window', len(wins), flush=True)
def ident(seq, name):
    open(W + f'demo_{OUT}_{name}.fa', 'w').write(f'>{name}\n{seq}\n'); r = subprocess.run(['minimap2', '-c', '-x', 'map-ont', '--secondary=no', REF, W + f'demo_{OUT}_{name}.fa'], capture_output=True, text=True).stdout.split('\n')[0].split('\t')
    return (round(100 * int(r[9]) / int(r[10]), 2), int(r[10])) if len(r) > 10 else (None, 0)
s_bases, _ = caller.call_read(bb_raw, pt); one_bases, _ = caller.call_read(bb_raw, []); hac = None
rd_ = open(E['HACFQ']); 
for l in rd_:
    if l.startswith('@' + target + '\t') or l.startswith('@' + target + ' ') or l.strip() == '@' + target: hac = next(rd_).strip(); break
res = dict(read=target, samples=len(bb_raw), partners_total=len(pt), stack=ident(s_bases, 'stack'), single=ident(one_bases, 'single'), hac=ident(hac, 'hac') if hac else None, windows=wins, bases_stack=len(s_bases), bases_single=len(one_bases), S=S, stride=stride, off=off)
json.dump(res, open(W + f'demo_{OUT}.json', 'w')); print({k: v for k, v in res.items() if k != 'windows'})
