"""Depth-normalised fan-out rule, one rule for all organisms (no organism label, no reference at run time).
nf_i = fan_i / max(1, running median of fan_i over the last W earlier reads that had >=1 candidate pair); rule: S >= T + a*log2(1+nf_i).
T,a are fitted on HUMAN chr20 only (real + simulated rows), then frozen and scored on bacterial mixes r6/r20 (KPC2 + S. aureus) with no refit.
Fit goal: maximise mean(2-4k, 4k+ recall) over real and sim, subject to precision >= PMIN on both.  Truth is used only for scoring.
usage: PMIN=70 fan_norm_test.py -> results/nirai_fan_norm_test.txt"""
import os, pickle, itertools, numpy as np
R0 = os.path.expanduser('~/rawsamble_work/'); PMIN = float(os.environ.get('PMIN', 70)); W = 500
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_fan_norm_test.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
bins = [(500, 1000), (1000, 2000), (2000, 4000), (4000, 10 ** 9)]
def normfan(I, N):
    fr = np.bincount(I, minlength=N).astype(float); nf = np.zeros(N); hist = []
    for i in range(N):
        med = np.median(hist[-W:]) if len(hist) >= 20 else 1.0
        nf[i] = fr[i] / max(1.0, med)
        if fr[i] > 0: hist.append(fr[i])
    return nf
def mk(I, J, S, ISP, truth, N, gi=None):
    fan = np.bincount(I, minlength=N)[I]; nf = normfan(I, N)[I]
    keep = np.ones(len(I), bool) if gi is None else gi[I]
    tg = [[k for k, o in truth.items() if lo <= o < hi and (gi is None or gi[k[0]])] for lo, hi in bins]
    return dict(I=I, J=J, S=S, ISP=ISP, fan=fan, nf=nf, keep=keep, tg=tg)
def ev(D, m):
    m = m & D['keep']; R = set(zip(D['I'][m & D['ISP']].tolist(), D['J'][m & D['ISP']].tolist()))
    rc = [100 * np.mean([k in R for k in kk]) if kk else float('nan') for kk in D['tg']]; return (100 * D['ISP'][m].mean() if m.sum() else float('nan')), rc, int(m.sum())
sets = {}
for tag in ('real', 'sim'):
    d = pickle.load(open(R0 + f'simhuman/rows_{tag}.pkl', 'rb')); rows = d['rows']
    I = np.array([r[0] for r in rows]); J = np.array([r[1] for r in rows]); S = np.array([r[2] for r in rows]); ISP = np.array([r[5] for r in rows], bool)
    sets['human-' + tag] = mk(I, J, S, ISP, d['tp'], d['n'])
for tag in ('r6', 'r20'):
    M = pickle.load(open(R0 + f'mockmix/mix_{tag}.pkl', 'rb')); names, org = M['names'], M['org']; N = len(names); isS = np.array([org[n] == 'S' for n in names])
    rec_o, mapped = pickle.load(open(R0 + f'mockmix/oracle_{tag}.pkl', 'rb')); F = np.array(pickle.load(open(R0 + f'mockmix/pairs_{tag}.pkl', 'rb'))['PAIRS']); F = F[F[:, 3] >= 0.4]
    I = F[:, 0].astype(int); J = F[:, 1].astype(int); S = F[:, 3]; idx = {n: i for i, n in enumerate(names)}; truth = {}
    for i, n in enumerate(names):
        for t, qs, qe in rec_o[n]: truth[(i, idx[t])] = truth.get((i, idx[t]), 0) + (qe - qs)
    ISP = np.array([(i, j) in truth for i, j in zip(I, J)])
    sets[f'{tag}-KPC2'] = mk(I, J, S, ISP, truth, N, ~isS); sets[f'{tag}-Saur'] = mk(I, J, S, ISP, truth, N, isS)
P(f'\n=== depth-normalised fan rule, fit on human only, precision floor {PMIN}% ===')
for k, D in sets.items(): P(f'{k}: pairs {int(D["keep"].sum())}, median fan {np.median(D["fan"][D["keep"]]):.0f}, median normalised fan {np.median(D["nf"][D["keep"]]):.2f}')
def rule(D, T, a, kind): return D['S'] >= T + a * np.log2(1 + D[kind])
best = {}
for kind in ('nf', 'fan'):
    c = []
    for T, a in itertools.product((0.4, 0.5, 0.6, 0.8, 1.0), (0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2)):
        rs = [ev(sets[k], rule(sets[k], T, a, kind)) for k in ('human-real', 'human-sim')]
        if min(r[0] for r in rs) >= PMIN: c.append((np.mean([np.mean(r[1][2:]) for r in rs]), T, a))
    best[kind] = max(c) if c else None; P(f'best [{kind}] on human: {best[kind]}')
    if best[kind] is None: continue
    _, T, a = best[kind]
    for k, D in sets.items():
        p, rc, n = ev(D, rule(D, T, a, kind)); P(f'  {kind} T={T} a={a}  {k:<12} reported {n:6d} precision {p:5.1f}%  recall 500-1k/1-2k/2-4k/4k+ ' + '/'.join(f'{x:.0f}' for x in rc))
P('reference rules (no fan):')
for T in (0.5, 1.0, 2.0):
    for k, D in sets.items():
        p, rc, n = ev(D, D['S'] >= T); P(f'  S>={T:<4} {k:<12} reported {n:6d} precision {p:5.1f}%  recall ' + '/'.join(f'{x:.0f}' for x in rc))
P('FANNORM_DONE')
