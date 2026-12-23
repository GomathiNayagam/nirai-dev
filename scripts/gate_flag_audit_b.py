"""Audit part B: do the reads the gate flags align worse to the reference than comparable kept reads?  Alignment (minimap2 map-ont vs the ATCC 17802 reference) of the flagged reads that have a public call
plus a size-matched random sample of kept reads with a call.  usage: gate_flag_audit_b.py  (needs drift/audit.fastq, gate_eval/flag_audit_skips.npz)"""
import os, subprocess, numpy as np, pandas as pd
W = os.path.expanduser('~/rawsamble_work/melb2/'); REF = W + 'truth/ATCC_17802__202309/reference.fna'
z = np.load(W + 'gate_eval/dryrun_features.npz', allow_pickle=True); ids = z['ids']; sk = np.load(W + 'gate_eval/flag_audit_skips.npz')
q = pd.read_csv(W + 'drift/q_all.tsv', sep='\t').drop_duplicates('read_id').set_index('read_id'); Q = pd.Series(ids).map(q.meanQ).values; have = ~np.isnan(Q)
subprocess.run(f'minimap2 -x map-ont -t 8 --secondary=no {REF} {W}drift/audit.fastq > {W}gate_eval/audit.paf 2> {W}gate_eval/audit_mm2.err', shell=True, check=True)
best = {}
for l in open(W + 'gate_eval/audit.paf'):
    c = l.split('\t'); r = c[0]; m = int(c[9]);
    if r not in best or m > best[r][0]: best[r] = (m, int(c[10]), (int(c[3]) - int(c[2])) / int(c[1]), int(c[1]), int(c[11]))
def stats(sel, label):
    n = len(sel); mp = [best[ids[i]] for i in sel if ids[i] in best]
    if not n: return
    ident = np.array([m / b for m, b, _, _, _ in mp]); qc = np.array([c for _, _, c, _, _ in mp]); mq = np.array([x[4] for x in mp]); usable = sum(1 for (m, b, c, _, mq_) in mp if c >= 0.8 and m / b >= 0.8 and mq_ >= 20)
    print(f'  {label:<44} n {n:>6} | mapped {100 * len(mp) / n:5.1f}% | usable (qcov>=0.8, identity>=0.8, mapq>=20) {100 * usable / n:5.1f}% | median identity {100 * np.median(ident):5.1f}% | median query coverage {100 * np.median(qc):5.1f}% | mean Q {np.nanmean(Q[sel]):5.1f}')
rng = np.random.default_rng(0)
for name, key in (('median-anchored', 'median_anchored'), ('rolling quantile', 'rolling_quantile')):
    s = sk[key]; c = np.where(s & have)[0]; print(f'\n{name} (keep 0.98): {len(c)} flagged reads with a call vs size-matched random kept reads (control drawn with the same seed as the fetch)')
    kept = np.where(~s & have)[0]; ctrl = np.array([i for i in kept if ids[i] in best or True])
    # the control sample is whichever kept reads were fetched; use those present in audit.fastq
    fetched = set(open(W + 'drift/audit_ids.txt').read().split()); ctrl = np.array([i for i in kept if ids[i] in fetched]); ctrl = ctrl[:len(c)] if len(ctrl) >= len(c) else ctrl
    stats(c, 'FLAGGED (all)'); stats(c[Q[c] < 10], 'FLAGGED, Q<10'); stats(c[(Q[c] >= 10) & (Q[c] < 15)], 'FLAGGED, Q 10-15'); stats(c[Q[c] >= 15], 'FLAGGED, Q>=15 (good by Q)')
    stats(ctrl, 'KEPT control (random)'); stats(ctrl[Q[ctrl] < 10], 'KEPT control, Q<10')
