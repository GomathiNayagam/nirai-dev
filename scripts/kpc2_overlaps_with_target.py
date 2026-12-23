"""Stage A of the partial-read triage test: run the release Seeder (defaults: run-once, S>=1.0 scaled, crowd ON, 40-match cap; HNSW 256 for speed) on the pooled KPC2 stream and keep, for every reported overlap, BOTH the span on the new read and the span on the earlier read (needed to know which part of an earlier read is covered).
Output moves/kpc2_overlaps_target.pkl: {read: [(target, q_start, q_end, t_start, t_end)]} in basecall-length units (rescaled to the real basecalled length of each read)."""
import os, sys, time, pickle, numpy as np, pod5, torch, collections
sys.path.append(os.path.expanduser('~/rawsamble_work/pylibs')); sys.path.insert(0, os.path.expanduser('~/nirai'))
import nirai.seeder as SD
from nirai.seeder import Seeder, chain, CH, MIN_SIM, CROWD_GAP, SAMPLES_PER_BASE, K, RANK
from nirai.triage import read_paf
torch.set_num_threads(16); PD = os.path.expanduser('~/rawsamble_work/kpc2_pool/')
def pair_score_t(votes, crowd, max_matches):
    u = {}
    for cq, ct, s, g in votes:
        if crowd and g <= CROWD_GAP: continue
        k = (cq, ct)
        if k not in u or s > u[k]: u[k] = s
    if len(u) < 3: return None
    pts = np.array(sorted((x, y, s) for (x, y), s in u.items()))[:max_matches]; m = chain(pts)
    if m.sum() < 3: return None
    c = pts[m]; return float((c[:, 2] - MIN_SIM).clip(0).sum()), int(c[:, 0].min()), int(c[:, 0].max()), int(c[:, 1].min()), int(c[:, 1].max())
class TSeeder(Seeder):
    def add_reads(self, names, signals):
        emb = []; recs = {}
        for nm, sig in zip(names, signals):
            self.names.append(nm); self.nsamples[nm] = len(sig); self.qlen[nm] = int(len(sig) / SAMPLES_PER_BASE); recs[nm] = []; emb.append(self._embed(sig))
        rid_all = np.array(self.rid, np.int64); pos_all = np.array(self.pos, np.int64); first = len(self.names) - len(names)
        if self.n:
            ne = [len(E) for E, _ in emb]; DD, II = self._search(np.ascontiguousarray(np.concatenate([E for E, _ in emb]), np.float32)) if sum(ne) else (None, None); off = np.r_[0, np.cumsum(ne)]
            for k, (E, cs) in enumerate(emb):
                if len(E) == 0: continue
                D_, I_ = DD[off[k]:off[k + 1]], II[off[k]:off[k + 1]]; votes = collections.defaultdict(list); nm = names[k]
                for q in range(len(E)):
                    gap = float(D_[q, 0] - D_[q, K - 1])
                    for rk in range(min(RANK, D_.shape[1])):
                        t = I_[q, rk]
                        if t >= 0 and D_[q, rk] >= MIN_SIM: votes[int(rid_all[t])].append((int(cs[q]), int(pos_all[t]), float(D_[q, rk]), gap))
                for j, vv in votes.items():
                    if len(vv) < 3: continue
                    r = pair_score_t(vv, self.crowd, self.max_matches)
                    if r is not None and r[0] * self.score_scale >= self.min_score:
                        spb = SAMPLES_PER_BASE; recs[nm].append((self.names[j], int(max(0, r[1] - CH // 2) / spb), int(min(len(signals[k]), r[2] + CH // 2) / spb), int(max(0, r[3] - CH // 2) / spb), int((r[4] + CH // 2) / spb)))
        for k, (E, cs) in enumerate(emb):
            if len(E) == 0: continue
            self._faiss.add(E) if self._faiss is not None else self.bank.append(E)
            self.rid += [first + k] * len(cs); self.pos += [int(c) for c in cs]; self.n += len(cs)
        return recs
if __name__ == '__main__':
    names, qlen, _ = read_paf(PD + 'online.paf'); N = len(names); sig = {}
    with pod5.Reader(PD + 'pooled.pod5') as rd:
        for rec in rd.reads(selection=names): sig[str(rec.read_id)] = rec.signal.astype(np.float16)
    s = TSeeder(threads=16, hnsw_ef=256); recs = {}; t0 = time.time()
    for b0 in range(0, N, 400):
        nm = [n for n in names[b0:b0 + 400] if n in sig]; recs.update(s.add_reads(nm, [sig[n].astype(np.float32) for n in nm]))
        if (b0 // 400) % 10 == 0: print(f'block {b0 // 400}/{N // 400} {time.time()-t0:.0f}s', flush=True)
    out = {}
    for r in names:   # rescale both spans to the real basecalled length of each read
        fq = qlen[r] / max(1, s.qlen.get(r, 1)); out[r] = [(t, int(a * fq), int(b * fq), int(c * qlen[t] / max(1, s.qlen.get(t, 1))), int(d * qlen[t] / max(1, s.qlen.get(t, 1)))) for t, a, b, c, d in recs.get(r, [])]
    pickle.dump(out, open(PD + 'moves/kpc2_overlaps_target.pkl', 'wb')); print('seeder time', time.time() - t0, 'overlaps', sum(len(v) for v in out.values()), 'TARGET_OVERLAPS_DONE')
