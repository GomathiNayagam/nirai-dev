"""Audit part C: does dropping the reads the gate flags hurt (or help) variant calling?  melb2 first 50,000 reads (10.7x), public hac calls, NanoVarBench truth.
Variants (all use only reads that have a public call): all reads | drop gate-skipped (median-anchored) | drop gate-skipped (rolling quantile) | the same number of RANDOM reads dropped (3 draws each)
| oracle: drop every read with Q<10.   Gate decisions come from the whole-run replay (causal, so the first 50k are what a live run would have decided)."""
import os, sys, numpy as np, pandas as pd
W = os.path.expanduser('~/rawsamble_work/melb2/'); os.environ['TRUTH'] = W + 'truth/ATCC_17802__202309/'
sys.path.insert(0, '/home/sgomathi/thusumbu/experiments/experiment_038_rawsamble_replication/scripts'); import var_eval_lib as V
z = np.load(W + 'gate_eval/dryrun_features.npz', allow_pickle=True); ids = z['ids'][:50000]; sk = np.load(W + 'gate_eval/flag_audit_skips.npz')
first = [l.strip() for l in open(W + 'fc50k/stream/ids_first50000.txt')]; print(f'stream overlap with the dry-run first 50k: {len(set(first) & set(ids))} of 50000')
fq = {}
with open(W + 'fc50k/stream/first50000_hac.fastq') as f:
    while True:
        h = f.readline()
        if not h: break
        s, p, q = f.readline(), f.readline(), f.readline(); fq[h[1:].split()[0]] = h + s + p + q
qm = {}
for rid, rec in fq.items():
    ql = rec.split('\n')[3]; a = np.frombuffer(ql.encode(), np.uint8).astype(float) - 33; qm[rid] = -10 * np.log10(np.mean(10 ** (-a / 10)))
called = np.array([i in fq for i in ids]); Q = np.array([qm.get(i, np.nan) for i in ids]); rng = np.random.default_rng(0); OUT = W + 'gate_eval/audit_c/'; os.makedirs(OUT, exist_ok=True)
def ev(tag, drop):
    keep = called & ~drop; d = OUT + tag; os.makedirs(d, exist_ok=True); p = d + '/reads.fastq'
    with open(p, 'w') as o: o.writelines(fq[ids[i]] for i in np.where(keep)[0])
    r = V.score(p, d, threads=8); b = sum(len(fq[ids[i]].split('\n')[1]) for i in np.where(keep)[0]) / 1e6
    print(f'{tag:<34} dropped {int((drop & called).sum()):>5} reads  kept {int(keep.sum()):>6}  {b:6.1f} Mb  depth {r["mean_depth"]:5.1f}x | SNP P {r["SNP"]["P"]:6.2f} R {r["SNP"]["R"]:6.2f} F1 {r["SNP"]["F1"]:6.2f} | indel P {r["indel"]["P"]:6.2f} R {r["indel"]["R"]:6.2f} F1 {r["indel"]["F1"]:6.2f}', flush=True); return r
print('variant calling on the first 50,000 reads (reads with a public call only)')
ev('all', np.zeros(len(ids), bool))
for name, key in (('median', 'median_anchored'), ('rolling', 'rolling_quantile')):
    drop = sk[key][:50000]; print(f'-- gate {name}: {int((drop & called).sum())} called reads flagged in the first 50k ({100 * (drop & called).sum() / called.sum():.2f}%), {100 * (Q[drop & called] < 10).mean():.1f}% of them Q<10')
    ev(f'gate_{name}', drop)
    for k in range(3):
        d = np.zeros(len(ids), bool); d[rng.choice(np.where(called)[0], size=int((drop & called).sum()), replace=False)] = True; ev(f'random_same_count_{name}_{k}', d)
print('-- oracle: drop every read with Q<10'); ev('oracle_dropQ_lt10', called & (Q < 10))
