"""Strict gate: how many flagged reads are really bad (Q<10) at stricter keep values? melb2 whole run, median-anchored CalibratedGate, public hac calls as labels (called reads only)."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/sgomathi/thusumbu_repo'); from nirai.gate import CalibratedGate
W = os.path.expanduser('~/rawsamble_work/melb2/'); z = np.load(W + 'gate_eval/dryrun_features.npz', allow_pickle=True); ids, ps = z['ids'], z['ps']
q = pd.read_csv(W + 'drift/q_all.tsv', sep='\t').drop_duplicates('read_id').set_index('read_id'); Q = pd.Series(ids).map(q.meanQ).values; called = ~np.isnan(Q); bad = called & (Q < 10); good = called & (Q >= 10)
print(f'reads {len(ids)}, called {called.sum()}, bad {bad.sum()} ({100*bad.sum()/called.sum():.1f}% of called)')
print(f'{"rule":<26}{"flagged":>8}{"%reads":>8}{"bad%":>7}{"Q>=10%":>8}{"Q>=15%":>8}{"good lost%":>11}{"bad caught%":>12}')
def rep(name, f):
    fc = f & called; n = fc.sum()
    print(f'{name:<26}{f.sum():>8}{100*f.mean():>8.2f}{100*bad[f].sum()/max(n,1):>7.1f}{100*good[f].sum()/max(n,1):>8.1f}{100*(Q[fc]>=15).sum()/max(n,1):>8.1f}{100*good[f].sum()/good.sum():>11.2f}{100*bad[f].sum()/bad.sum():>12.1f}')
for keep in (0.98, 0.99, 0.995, 0.998, 0.999):
    g = CalibratedGate(keep, 300, anchor='median'); f = np.zeros(len(ps), bool)
    for k in range(len(ps)):
        for rid, sc, d in g.push(k, float(ps[k])): f[rid] = d == 'skip'
    for rid, sc, d in g.flush(): f[rid] = d == 'skip'
    rep(f'median-anchored keep {keep}', f)
