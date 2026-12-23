"""Audit of the reads the gate flags (melb2 whole run): are they really low quality?  Part A = Q-score audit (public hac calls = post-hoc basecalls; labels never seen by the gate).
Gate decisions in arrival order for two rules at keep 0.98: median-anchored (offset_warmup 3000) and the default rolling quantile.
Writes skip arrays + the read ids needed for the alignment audit (skipped reads with a call + a size-matched random sample of kept reads with a call)."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)).rsplit('/scripts', 1)[0])
from nirai.gate import CalibratedGate
W = os.path.expanduser('~/rawsamble_work/melb2/'); OUT = W + 'gate_eval/'; z = np.load(OUT + 'dryrun_features.npz', allow_pickle=True); ids, ns, ch, ps = z['ids'], z['ns'], z['ch'], z['ps']; N = len(ids)
q = pd.read_csv(W + 'drift/q_all.tsv', sep='\t').drop_duplicates('read_id').set_index('read_id'); Q = pd.Series(ids).map(q.meanQ).values; L = pd.Series(ids).map(q.len).values; have = ~np.isnan(Q); low = have & (Q < 10)
def run(**kw):
    cg = CalibratedGate(**kw); sk = np.zeros(N, bool)
    for k in range(N):
        for rid, s, d in cg.push(k, float(ps[k])): sk[rid] = d == 'skip'
    for rid, s, d in cg.flush(): sk[rid] = d == 'skip'
    return sk
S = {'median-anchored': run(keep=0.98, anchor='median', offset_warmup=3000), 'rolling quantile': run(keep=0.98)}
np.savez(OUT + 'flag_audit_skips.npz', **{k.replace(' ', '_').replace('-', '_'): v for k, v in S.items()})
print(f'{N} reads; {int(have.sum())} with a public call; base rate of low (Q<10) among called reads {100 * low[have].mean():.2f}%; median Q of called reads {np.median(Q[have]):.2f}')
print(f'\n== Q audit of flagged reads (keep 0.98) ==')
for name, sk in S.items():
    c = sk & have; kept = ~sk & have
    print(f'\n{name}: {int(sk.sum())} skipped ({100 * sk.mean():.2f}% of reads); {int(c.sum())} have a call, {int((sk & ~have).sum())} do not ({100 * (sk & ~have).sum() / sk.sum():.1f}% vs {100 * (~have).mean():.1f}% of all reads)')
    print(f'  precision: {100 * low[c].mean():.1f}% of skipped called reads are low-Q (Q<10)  -> enrichment x{low[c].mean() / low[have].mean():.1f} over the base rate;  recall {100 * low[sk].sum() / low.sum():.1f}% of all low-Q reads')
    print(f'  Q of skipped called reads: median {np.median(Q[c]):.1f} (kept {np.median(Q[kept]):.1f}); share with Q<7 {100 * (Q[c] < 7).mean():.1f}%, Q 7-10 {100 * ((Q[c] >= 7) & (Q[c] < 10)).mean():.1f}%, Q 10-15 {100 * ((Q[c] >= 10) & (Q[c] < 15)).mean():.1f}%, Q>=15 {100 * (Q[c] >= 15).mean():.1f}% (kept reads: Q>=15 {100 * (Q[kept] >= 15).mean():.1f}%)')
    print(f'  length (called, bp): skipped median {int(np.median(L[c]))} vs kept {int(np.median(L[kept]))};  signal-time share skipped {100 * ns[sk].sum() / ns.sum():.2f}%;  bases skipped {100 * L[c].sum() / np.nansum(L[have]):.2f}% of called bases')
print('\n== calibration: real low-Q share by band of the gate score (P(pass), lowest first) ==')
r = pd.Series(ps).rank(pct=True).values; edges = [0, .005, .01, .02, .05, .10, .25, .50, 1.0]
for a, b in zip(edges[:-1], edges[1:]):
    m = (r > a) & (r <= b) & have; print(f'  score percentile {100 * a:>5.1f}-{100 * b:<5.1f}: n {int(m.sum()):>7}  low-Q {100 * low[m].mean():5.1f}%  median Q {np.median(Q[m]):5.1f}  no-call {100 * (((r > a) & (r <= b)) & ~have).sum() / ((r > a) & (r <= b)).sum():.1f}%')
# ids for the alignment audit
rng = np.random.default_rng(0); want = set()
for sk in S.values():
    c = np.where(sk & have)[0]; want.update(ids[c])
    k = np.where(~sk & have)[0]; want.update(ids[rng.choice(k, size=len(c), replace=False)])
open(W + 'drift/audit_ids.txt', 'w').write('\n'.join(sorted(want)) + '\n'); print(f'\nids to fetch for the alignment audit: {len(want)}')
