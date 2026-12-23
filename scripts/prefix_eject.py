"""Seeder prefix test (simulated ejection) on the pooled KPC2 stream (31,422 reads, 44.6x), from cached chunk embeddings (no signal needed).
MODE=full : triage as shipped (whole read seen, chosen-only bank, D, tau 0.25, reads < 1000 bases always chosen) -- the baseline.
MODE=prefix PFX=<samples> : the decision is made from the first PFX samples only (same seeder, same HNSW, same deficit rule on the one window the prefix covers). A read that ends within the prefix is kept
(nothing left to eject; read length is unknown at decision time, so the 1 kb short-read rule cannot apply). Chosen reads join the bank with their whole read; ejected reads add nothing.
Output: results pickle with the chosen flags; evaluation (coverage from true alignments, pore time saved, wrong ejections) in prefix_eject_eval.py. Blocks of 100 reads (a block does not see itself)."""
import os, sys, time, pickle, numpy as np, torch
sys.path.insert(0, os.path.expanduser('~/rawsamble_work/pylibs')); sys.path.insert(0, os.path.expanduser('~/nirai'))
import nirai.seeder as SD
from nirai.triage import read_paf, StreamTriage
torch.set_num_threads(4)
PD = os.path.expanduser('~/rawsamble_work/kpc2_pool/'); MODE = os.environ.get('MODE', 'full'); PFX = int(os.environ.get('PFX', 5000)); D = int(os.environ.get('D', 5)); BLK = 100; N = int(os.environ.get('N', 0))
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_prefix_eject.txt'), 'a'); TAG = f'{MODE}{PFX if MODE == "prefix" else ""}_D{D}'
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(f'[{TAG}] ' + s + '\n'); OUT.flush()
names, qlen, _ = read_paf(PD + 'online.paf'); names = names[:N] if N else names; N = len(names)
EM, NS = pickle.load(open(PD + 'moves/emb_run_once_31422.pkl', 'rb')); CS = {n: np.arange(len(EM[n]), dtype=np.int64) * 480 + 1000 for n in names}
class Fk:
    def __init__(s, n, emb): s.n = n; s.emb = emb
    def __len__(s): return s.n
sd = SD.Seeder(threads=4, run_once=True); sd._embed = lambda f: f.emb
nrec = []; st = StreamTriage(D, 0.25, 1000, 1000 if MODE == 'full' else 0, False, 'basecall'); chosen = np.zeros(N, bool); t0 = time.time()
for b in range(0, N, BLK):
    nm = names[b:b + BLK]; fk = []; forced = []
    for n in nm:
        E = EM[n].astype(np.float32); cs = CS[n]
        if MODE == 'full' or NS[n] <= PFX: fk.append(Fk(NS[n], (E, cs))); forced.append(MODE != 'full')
        else:
            m = cs + 1000 <= PFX; fk.append(Fk(PFX, (np.ascontiguousarray(E[m]), cs[m]))); forced.append(False)
    first = len(sd.names); got = []
    def decide(recs):
        if not got: got.extend(st.push(nm, sd.qlen, recs))
        return [False] * len(nm)
    rr_ = sd.add_reads(nm, fk, index=decide); nrec.extend(len(v) for v in rr_.values())
    for k, ((n, c), fo) in enumerate(zip(got, forced)):
        c = c or fo; chosen[b + k] = c
        if c and len(EM[n]):
            E = EM[n].astype(np.float32); sd._faiss.add(E); sd.rid += [first + k] * len(E); sd.pos += [int(x) for x in CS[n]]; sd.n += len(E)
    for k, (n, c) in enumerate(got):       # keep StreamTriage's own flags in line with the final decision (forced keeps)
        if forced[k]: st.chosen[b + k] = True
    if (b // BLK) % 50 == 0: P(f'  overlaps per read (last 1000): mean {np.mean(nrec[-1000:]):.2f}, share with >=4: {100*np.mean(np.array(nrec[-1000:])>=4):.0f}%'); P(f'  {b + len(nm)}/{N} reads, chosen so far {chosen[:b + len(nm)].mean() * 100:.1f}%, {time.time() - t0:.0f} s')
tot = sum(NS[n] for n in names); kept = sum(NS[n] for n, c in zip(names, chosen) if c)
saved = sum(max(0, NS[n] - (PFX if MODE == 'prefix' else NS[n])) for n, c in zip(names, chosen) if not c)
P(f'chosen {chosen.mean() * 100:.1f}% of reads; samples of chosen reads {100 * kept / tot:.1f}%; ejected-read tails (pore time not spent) {100 * saved / tot:.1f}% of all samples; search+index {time.time() - t0:.0f} s')
pickle.dump(dict(names=names, chosen=chosen, NS=[NS[n] for n in names], mode=MODE, pfx=PFX, D=D), open(PD + f'moves/prefix_{TAG}.pkl', 'wb')); P('PFXDONE')
