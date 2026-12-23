"""Do specific channels (pores) give more low-quality reads, and does a channel's recent history help predict the next read, using only label-free information?
Uses the melb2 whole-run gate scores (dryrun_features.npz) and public-call Q labels (analysis/scoring only).  Stream = thinned subset (~11% of the flow cell's reads), so channel
history here is ~8x sparser than on the real run: benefits estimated here are conservative.
Part 1: per-channel low-Q share vs binomial noise, concentration, persistence (first vs second half of the run).
Part 2: online predictor for 'this read is low-Q' = own gate score (+ mean gate score of the previous K reads on the same channel, no labels).  Fit on first half, test on second half."""
import os, numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
W = os.path.expanduser('~/rawsamble_work/melb2/'); z = np.load(W + 'gate_eval/dryrun_features.npz', allow_pickle=True)
ids, st, ns, ch, ps = z['ids'], z['st'], z['ns'], z['ch'], z['ps']; N = len(ids)
q = pd.read_csv(W + 'drift/q_all.tsv', sep='\t').drop_duplicates('read_id').set_index('read_id').meanQ; Q = pd.Series(ids).map(q).values; have = ~np.isnan(Q); low = have & (Q < 10)
p0 = low[have].mean(); df = pd.DataFrame({'ch': ch, 'low': low, 'have': have})[have]; g = df.groupby('ch').low.agg(['mean', 'size'])
exp_sd = np.sqrt(p0 * (1 - p0) / g['size'].mean()); print(f'overall low share {100*p0:.2f}%; {len(g)} channels, {g["size"].mean():.0f} called reads each')
print(f'per-channel low share: observed sd {100*g["mean"].std():.2f} points vs {100*exp_sd:.2f} expected if every channel were identical (binomial noise)')
print('per-channel low share percentiles 5/25/50/75/95/99 (%):', (100 * g['mean'].quantile([.05, .25, .5, .75, .95, .99])).round(1).tolist())
lo = g.sort_values('mean', ascending=False); nl = int(df.low.sum())
for f in (0.05, 0.10, 0.20):
    k = int(len(lo) * f); print(f'worst {int(100*f)}% of channels ({k}): {100 * (lo["mean"].iloc[:k] * lo["size"].iloc[:k]).sum() / nl:.1f}% of all low-Q reads (uniform would be {int(100*f)}%); their low share {100 * (lo["mean"].iloc[:k] * lo["size"].iloc[:k]).sum() / lo["size"].iloc[:k].sum():.1f}%')
h = N // 2; a = pd.Series(low[:h][have[:h]]).groupby(ch[:h][have[:h]]).mean(); b = pd.Series(low[h:][have[h:]]).groupby(ch[h:][have[h:]]).mean(); ab = pd.concat([a, b], axis=1, keys=['a', 'b']).dropna()
print(f'persistence (real labels): channel low share first half vs second half Spearman {spearmanr(ab.a, ab.b)[0]:+.2f}; channels in the worst 10% in half 1 have {100 * ab.b[ab.a >= ab.a.quantile(.9)].mean():.1f}% low in half 2 vs {100 * ab.b.mean():.1f}% for all')
# ---- Part 2: online features, no labels
sp = np.nan_to_num(1 - ps, nan=0.0); K = 20; hist = np.full(N, np.nan); hist_bin = np.full(N, np.nan); last = {}; thr = np.nanquantile(ps[:300], 0.02)
for k in range(N):
    d = last.setdefault(int(ch[k]), [])
    if len(d) >= 5: hist[k] = np.mean([x[0] for x in d[-K:]]); hist_bin[k] = np.mean([x[1] for x in d[-K:]])
    d.append((sp[k], float(ps[k] < thr)))
lg = lambda x: np.log(np.clip(x, 1e-4, 1 - 1e-4) / (1 - np.clip(x, 1e-4, 1 - 1e-4)))
ok = have & ~np.isnan(hist) & ~np.isnan(ps); idx = np.where(ok)[0]; tr = idx[idx < h]; te = idx[idx >= h]
feats = lambda ii: np.c_[lg(sp[ii]), lg(hist[ii]), hist_bin[ii]]
def at(score, y, pcs=(98, 99)):
    g_ = score[y == 0]; l_ = score[y == 1]; return ' | '.join(f'good kept {pc}%: low caught {100 * (l_ > np.percentile(g_, pc)).mean():.1f}%' for pc in pcs)
y_te = low[te].astype(int); print(f'\nonline test (second half, {len(te)} reads with >=5 earlier reads on the channel, low {int(y_te.sum())}):')
print(f'  own gate score only            AUC {roc_auc_score(y_te, sp[te]):.3f} | {at(sp[te], y_te)}')
print(f'  channel history only (K={K})    AUC {roc_auc_score(y_te, hist[te]):.3f} | {at(hist[te], y_te)}')
lr = LogisticRegression(C=1.0, max_iter=500).fit(feats(tr), low[tr].astype(int)); s = lr.decision_function(feats(te))
print(f'  own score + channel history    AUC {roc_auc_score(y_te, s):.3f} | {at(s, y_te)}   (logistic fit on first half; coefficients {np.round(lr.coef_[0], 2).tolist()})')
