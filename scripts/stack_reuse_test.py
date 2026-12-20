"""Can Stack reuse triage's overlap pass? Same chains, with slope+intercept kept. Compares with Seeder.partners() on a small bank, and times both (run with taskset -c 0-3)."""
import sys, os, time, glob, pickle, collections, numpy as np, torch, pod5
sys.path.insert(0, os.path.expanduser('~/rawsamble_work/pylibs')); sys.path.insert(0, os.path.expanduser('~/nirai'))
import nirai.seeder as SD
torch.set_num_threads(4)
NR = int(os.environ.get('NR', 3000)); R0 = os.path.expanduser('~/rawsamble_work/'); MD = R0 + 'strepmix/'
M = pickle.load(open(MD + 'mix_kleb_r6.pkl', 'rb')); names, org = M['names'][:NR], M['org']
pods = ((R0 + 'varied/AJ292_KVAR/raw/**/*.pod5', 'D'), (R0 + 'kpc2_pool/pooled.pod5', 'R')); sig = {}
for pat, tg in pods:
    sel = {n for n in names if org[n] == tg}
    for f in sorted(glob.glob(pat, recursive=True)):
        with pod5.Reader(f) as rd:
            have = [i for i in map(str, rd.read_ids) if i in sel]
            if have:
                for rec in rd.reads(selection=have): sig[str(rec.read_id)] = rec.signal.astype(np.float32)
names = [n for n in names if n in sig]; print('reads', len(names), flush=True)

class SeederStack(SD.Seeder):
    def add_reads_chains(self, nms, signals, min_score=0.5):
        """like add_reads, but keeps the full chain result per pair: {name: [(target, S, lo, hi, slope, intercept)]} with lo/hi in samples of the new read; S >= min_score (triage uses S >= 1.0 of the same list)"""
        emb = []; out = {}
        for nm, s in zip(nms, signals): self.names.append(nm); self.nsamples[nm] = len(s); self.qlen[nm] = int(len(s) / SD.SAMPLES_PER_BASE); out[nm] = []; emb.append(self._embed(s))
        rid_all = np.array(self.rid, np.int64); pos_all = np.array(self.pos, np.int64); first = len(self.names) - len(nms)
        if self.n:
            ne = [len(E) for E, _ in emb]; DD, II = self._search(np.ascontiguousarray(np.concatenate([E for E, _ in emb]), np.float32)) if sum(ne) else (None, None); off = np.r_[0, np.cumsum(ne)]
            for k, (E, cs) in enumerate(emb):
                if len(E) == 0: continue
                D_, I_ = DD[off[k]:off[k + 1]], II[off[k]:off[k + 1]]; votes = collections.defaultdict(list)
                for q in range(len(E)):
                    gap = float(D_[q, 0] - D_[q, SD.K - 1])
                    for rk in range(min(SD.RANK, D_.shape[1])):
                        t = I_[q, rk]
                        if t >= 0 and D_[q, rk] >= SD.MIN_SIM: votes[int(rid_all[t])].append((int(cs[q]), int(pos_all[t]), float(D_[q, rk]), gap))
                for j, vv in votes.items():
                    if len(vv) < 3: continue
                    u = {}
                    for cq, ct, s, g in vv:
                        if self.crowd and g <= SD.CROWD_GAP: continue
                        if (cq, ct) not in u or s > u[(cq, ct)]: u[(cq, ct)] = s
                    if len(u) < 3: continue
                    pts = np.array(sorted((x, y, s) for (x, y), s in u.items()))[:self.max_matches]; m = SD.chain(pts)
                    if m.sum() < 3: continue
                    c = pts[m]; sc = float((c[:, 2] - SD.MIN_SIM).clip(0).sum()) * self.score_scale
                    if sc < min_score: continue
                    sl, ic = np.polyfit(c[:, 0], c[:, 1], 1) if len(c) > 2 and np.ptp(c[:, 0]) > 0 else (1.0, 0.0)
                    out[nms[k]].append((self.names[j], sc, float(c[:, 0].min() - SD.CH // 2), float(c[:, 0].max() + SD.CH // 2), float(sl), float(ic)))
        for k, (E, cs) in enumerate(emb):
            if len(E) == 0: continue
            if self._faiss is not None: self._faiss.add(E)
            else: self.bank.append(E)
            self.rid += [first + k] * len(cs); self.pos += [int(c) for c in cs]; self.n += len(cs)
        return out

sd = SeederStack(threads=4, run_once=True); ch = {}; t0 = time.time()
for b in range(0, len(names), 400): ch.update(sd.add_reads_chains(names[b:b + 400], [sig[n] for n in names[b:b + 400]]))
tb = time.time() - t0; print('bank build (this IS the triage overlap pass): %.1f s for %d reads = %.3f s/read, 4 threads' % (tb, len(names), tb / len(names)), flush=True)
sc_all = np.array([p[1] for l in ch.values() for p in l]); print('forward pairs with S>=0.5: %d; of them S<1.0: %d (%.1f%%); by length of overlap: S<1.0 median %.1f kb, S>=1.0 median %.1f kb' % (len(sc_all), (sc_all < 1).sum(), 100 * (sc_all < 1).mean(), np.median([(p[3]-p[2])/12500 for l in ch.values() for p in l if p[1] < 1]), np.median([(p[3]-p[2])/12500 for l in ch.values() for p in l if p[1] >= 1])), flush=True)
if os.environ.get('COUNTONLY'): print('COUNTDONE'); sys.exit()
# reverse pairs: target j sees query i with the inverse line (query sample x -> target y = sl x + ic  =>  target y -> query x = (y - ic)/sl)
rev = collections.defaultdict(list)
for q, lst in ch.items():
    for (t, sc, lo, hi, sl, ic) in lst: rev[t].append((q, sc, (sl * lo + ic), (sl * hi + ic), 1 / sl, -ic / sl))
rng = np.random.default_rng(1); test = [names[i] for i in rng.choice(np.arange(200, len(names) // 2), 30, replace=False)]
tp = 0; hit = tot_p = tot_c = 0; dsl = []
for n in test:
    t = time.time(); pt = sd.partners(n, sig[n], 0.5); tp += time.time() - t
    P = {p[0]: p for p in pt}; C = {p[0]: p for p in ch[n] + rev[n]}
    both = set(P) & set(C); hit += len(both); tot_p += len(P); tot_c += len(C)
    for k in both: dsl.append((abs(P[k][4] - C[k][4]), abs(P[k][5] - C[k][5]) / 12.5))
print('partners() on a bank of %d reads: %.3f s/read (4 threads)' % (len(names), tp / len(test)))
print('30 test reads: partners() finds %d pairs, reuse (forward + reverse of triage pass) finds %d, in both %d (%.0f%% of partners(), %.0f%% of reuse)' % (tot_p, tot_c, hit, 100 * hit / max(1, tot_p), 100 * hit / max(1, tot_c)))
d = np.array(dsl); print('shared pairs: median |slope diff| %.4f, median |intercept diff| %.1f bases' % (np.median(d[:, 0]), np.median(d[:, 1])))
print('REUSEDONE')
