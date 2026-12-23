"""Pair-level check of the fan-out rule on BACTERIA (mock mixes: KPC2 45x + S. aureus 6x/20x; true overlaps from alignments, same strand, >=100 bases, causal).
Candidate pairs = v4 seeder pairs (score S, crowd ON, S>=0.4; features as in hg002_adaptive.py).  fan_i = number of earlier reads that read i has candidate pairs with (S>=0.4).
Rules: fixed S>=T, and S >= T + a*log2(1+fan_i) (human setting: T=0.4, a=0.2).  A pair is TRUE when the target read is in the query's true-overlap list; cross-genome and unaligned pairs are false.
Reports precision and recall by true overlap length (500-1k/1-2k/2-4k/4k+) per genome of the query read, and fan_i quantiles for true vs false pairs (human chr20 for comparison: 1/1 1/3 3/9 5/14).
usage: mockmix_fan_check.py -> results/nirai_mockmix_fan_check.txt"""
import os, pickle, numpy as np
R0 = os.path.expanduser('~/rawsamble_work/'); MD = R0 + 'mockmix/'; OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_mockmix_fan_check.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
for TAG in ('r6', 'r20'):
    M = pickle.load(open(MD + f'mix_{TAG}.pkl', 'rb')); names, org = M['names'], M['org']; N = len(names); isS = np.array([org[n] == 'S' for n in names])
    rec_o, mapped = pickle.load(open(MD + f'oracle_{TAG}.pkl', 'rb')); F = np.array(pickle.load(open(MD + f'pairs_{TAG}.pkl', 'rb'))['PAIRS'])
    F = F[F[:, 3] >= 0.4]; I = F[:, 0].astype(int); J = F[:, 1].astype(int); S = F[:, 3]; idx = {n: i for i, n in enumerate(names)}
    truth = {}
    for i, n in enumerate(names):
        for t, qs, qe in rec_o[n]: truth[(i, idx[t])] = truth.get((i, idx[t]), 0) + (qe - qs)
    ISP = np.array([(i, j) in truth for i, j in zip(I, J)]); fan = np.bincount(I, minlength=N)[I]; q = lambda x: '/'.join(f'{np.percentile(x, p):.0f}' for p in (25, 50, 75, 90))
    P(f'\n=== fan-out check, mix {TAG}: {len(F)} candidate pairs S>=0.4, true {int(ISP.sum())} ({100*ISP.mean():.1f}%); true overlap pairs in mix {len(truth)}; fan_i quantiles 25/50/75/90 true {q(fan[ISP])} false {q(fan[~ISP])} ===')
    bins = [(500, 1000), (1000, 2000), (2000, 4000), (4000, 10 ** 9)]; ks = list(truth.items())
    for gname, gi in (('KPC2 queries', ~isS), ('S. aureus queries', isS)):
        gm = gi[I]; tg = [[k for k, o in ks if lo <= o < hi and gi[k[0]]] for lo, hi in bins]
        for nm, rule in (('S>=0.5', S >= 0.5), ('S>=1.0', S >= 1.0), ('S>=2.0', S >= 2.0), ('S>=0.4+0.2*log2(1+fan)  [human setting]', S >= 0.4 + 0.2 * np.log2(1 + fan)), ('S>=0.4+0.1*log2(1+fan)', S >= 0.4 + 0.1 * np.log2(1 + fan)), ('S>=0.6+0.5*log2(1+fan)  [human 80% setting]', S >= 0.6 + 0.5 * np.log2(1 + fan))):
            m = rule & gm; R = set(zip(I[m & ISP].tolist(), J[m & ISP].tolist())); rc = [100 * np.mean([k in R for k in kk]) if kk else float('nan') for kk in tg]
            P(f'  {gname:<18} {nm:<44} reported {int(m.sum()):6d}  precision {100*ISP[m].mean():5.1f}%  recall 500-1k/1-2k/2-4k/4k+ ' + '/'.join(f'{x:.0f}' for x in rc))
P('FANCHECK_DONE')
