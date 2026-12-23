"""Evaluate the simulated-ejection runs (prefix_eject.py) on pooled KPC2 with the true alignments (kpc2_pool/truth_bc.paf, 24k of 31k reads map; unmapped reads are ignored in these numbers).
For each run: share of samples basecalled and of pore time saved (tails of ejected reads), genome coverage if ejected reads keep only their prefix, first-come at the SAME pore time, and the share of ejections that were wrong
(the oracle rule, same strand, deficit >= 0.25 against the reads kept so far, would have chosen the read: its tail window(s) were not yet covered)."""
import os, sys, pickle, numpy as np
PD = os.path.expanduser('~/rawsamble_work/kpc2_pool/'); G = 5399985; D = int(os.environ.get('D', 5))
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_prefix_eject.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write('[eval] ' + s + '\n'); OUT.flush()
T = {}
for l in open(PD + 'truth_bc.paf'):
    c = l.split('\t')
    if c[5] == 'chromosome' and c[0] not in T: T[c[0]] = (c[4] == '+', int(c[7]), int(c[8]), int(c[1]))
runs = [f for f in sorted(os.listdir(PD + 'moves')) if f.startswith('prefix_') and f.endswith(f'_D{D}.pkl')]
def span(n, frac):   # aligned genome span covered by the first `frac` of the read (from the read's start)
    st, a, b, _ = T[n]; L = int((b - a) * min(1.0, frac))
    return (a, a + L) if st else (b - L, b)
def stats(cov):
    return f'mean {cov.mean():.1f}x, >=5x {100*(cov>=5).mean():.1f}%, >=10x {100*(cov>=10).mean():.1f}%, >=20x {100*(cov>=20).mean():.1f}%'
for f in runs:
    R = pickle.load(open(PD + 'moves/' + f, 'rb')); names, chosen, NS, pfx, mode = R['names'], R['chosen'], R['NS'], R['pfx'], R['mode']; N = len(names)
    tot = sum(NS); kept_s = sum(s for s, c in zip(NS, chosen) if c); ej_tail = sum(max(0, s - pfx) for s, c in zip(NS, chosen) if not c) if mode == 'prefix' else 0
    spent = kept_s + (sum(min(s, pfx) for s, c in zip(NS, chosen) if not c) if mode == 'prefix' else 0)
    P(f'\n=== {f[7:-4]}: {100*chosen.mean():.1f}% of reads chosen; basecalled {100*kept_s/tot:.1f}% of samples; pore time spent {100*spent/tot:.1f}% (saved {100*(1-spent/tot):.1f}%) ===')
    cp = np.zeros(G, np.int32); cm = np.zeros(G, np.int32); allc = np.zeros(G, np.int32); fc = np.zeros(G, np.int32); sp = 0; wrong = tested = 0; lost = tailbases = 0; head_def = []
    cs_ = [np.zeros(G, np.int32), np.zeros(G, np.int32)]   # same-strand depth of chosen reads so far (+, -)
    for i, n in enumerate(names):
        if n not in T: 
            continue
        st, a, b, _ = T[n]; allc[a:b] += 1; sidx = 0 if st else 1
        if chosen[i]:
            fa, fb = span(n, 1.0); cs_[sidx][fa:fb] += 1; cm[fa:fb] += 1
        else:
            if mode == 'prefix':
                frac = pfx / NS[i]; ha, hb = span(n, frac); cm[ha:hb] += 1
                ta, tb = (hb, b) if st else (a, ha)
                if tb - ta >= 1000:
                    d = cs_[sidx][ta:tb]; defi = np.maximum(0, D - d).mean() / D; tested += 1; tailbases += tb - ta
                    if defi >= 0.25: wrong += 1; lost += (tb - ta) * defi
                if hb - ha >= 500: head_def.append(np.maximum(0, D - cs_[sidx][ha:hb]).mean() / D)
    # first-come at the same pore time
    acc = 0; fcov = np.zeros(G, np.int32)
    for i, n in enumerate(names):
        if acc >= spent: break
        acc += NS[i]
        if n in T: a, b = T[n][1:3]; fcov[a:b] += 1
    P(f'  all mapped reads:        {stats(allc)}'); P(f'  this run (ejected = prefix only): {stats(cm)}'); P(f'  first-come, same pore time:       {stats(fcov)}')
    if mode == 'prefix':
        P(f'  ejections tested (mapped, tail >= 1 kb): {tested}; WRONG (tail not yet covered to 75% of D, same-strand oracle): {wrong} = {100*wrong/max(tested,1):.1f}%; tail bases at risk {100*lost/max(tailbases,1):.1f}% of ejected tail bases')
        P(f'  head of ejected reads: mean deficit {np.mean(head_def):.2f} (0 = fully covered); share of heads with deficit >= 0.25: {100*np.mean(np.array(head_def) >= 0.25):.1f}%')
P('EVALDONE')
