"""What are the melb2 reads that have no public hac call (10.3% of reads)?  Reproduces the analysis in results/nirai_gate_nocall_reads_melb2.txt.
Inputs (all under ~/rawsamble_work/melb2): gate_eval/nocall_meta.tsv (POD5 metadata + hac Q, from gate_nocall_meta.py), drift/other/q_{fast,sup}.tsv and headers_duplex*.txt (other public basecall
sets of the same flow cell, SRR28370661 / SRR27638400 / SRR28370652 / SRR28370643), gate_eval/dryrun_features.npz + flag_audit_skips.npz (gate scores / decisions),
nocall_test/split_{on,off}.fastq (200 reads missing from all three simplex sets + 200 control reads, Dorado fast v5.2.0 CPU, read splitting on vs off)."""
import os, numpy as np, pandas as pd
W = os.path.expanduser('~/rawsamble_work/melb2/'); d = pd.read_csv(W + 'gate_eval/nocall_meta.tsv', sep='\t'); d['s'] = d.n_samples / 5000
z = np.load(W + 'gate_eval/dryrun_features.npz', allow_pickle=True); sk = np.load(W + 'gate_eval/flag_audit_skips.npz'); g = pd.DataFrame({'read_id': z['ids'], 'ps': z['ps'], 'med': sk['median_anchored'], 'roll': sk['rolling_quantile']}); d = d.merge(g, on='read_id')
c, n = d[d.called], d[~d.called]; print(f'reads {len(d)}; called {len(c)}; NO public hac call {len(n)} ({100 * len(n) / len(d):.1f}%)')
print('\n== 1. metadata: called vs no-call ==\nduration (s) percentiles 5/25/50/75/95/99:  called', np.percentile(c.s, [5, 25, 50, 75, 95, 99]).round(2), ' no-call', np.percentile(n.s, [5, 25, 50, 75, 95, 99]).round(2))
print('no-call share by duration bin:'); [print(f'  {a:>5}-{b if b < 1e8 else "inf":<5}s n {int(((d.s >= a) & (d.s < b)).sum()):>7} no-call {100 * (~d.called[(d.s >= a) & (d.s < b)]).mean():5.1f}%') for a, b in [(0.4, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 1e9)]]
print('end_reason share (called % / no-call %):', {k: (round(100 * (c.end_reason == k).mean(), 1), round(100 * (n.end_reason == k).mean(), 1)) for k in d.end_reason.unique()})
print('median open-pore level before read: called %.1f no-call %.1f; reads since mux change: %.0f / %.0f' % (c.median_before.median(), n.median_before.median(), c.reads_since_mux.median(), n.reads_since_mux.median()))
d['h'] = (d.start_sample - d.start_sample.min()) / 5000 / 3600; print('no-call share by hours into the run:', {f'{a}-{b}h': round(100 * (~d.called[(d.h >= a) & (d.h < b)]).mean(), 1) for a, b in [(0, 5), (5, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 60), (60, 70)]})
print('\n== 2. gate score of no-call vs called reads within duration bins (low-2% = below the global 2nd percentile of P(pass)) ==')
thr = d.ps.quantile(0.02)
for a, b in [(0.4, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 1e9)]:
    m = (d.s >= a) & (d.s < b); cc, nn = d[m & d.called], d[m & ~d.called]
    print(f'  {a:>5}-{b if b < 1e8 else "inf":<5}s  n called {len(cc):>6} no-call {len(nn):>6} | median P(pass) called {cc.ps.median():.3f} no-call {nn.ps.median():.3f} | below 2nd pct: called {100 * (cc.ps < thr).mean():4.1f}% no-call {100 * (nn.ps < thr).mean():4.1f}%')
print('\n== 3. presence in the other public simplex / duplex basecall sets of the same flow cell ==')
for nm in ('fast', 'sup'): t = pd.read_csv(W + f'drift/other/q_{nm}.tsv', sep='\t').drop_duplicates('read_id').set_index('read_id'); d['q_' + nm] = d.read_id.map(t.meanQ)
dup = set()
for nm in ('duplexhac', 'duplexsup'):
    for l in open(W + f'drift/other/headers_{nm}.txt'): dup.update(l.strip().lstrip('@').replace(';', ' ').split())
d['in_dup'] = d.read_id.isin(dup); d['hac'] = d.meanQ.notna(); d['fast'] = d.q_fast.notna(); d['sup'] = d.q_sup.notna(); d['nsets'] = d.hac.astype(int) + d.fast.astype(int) + d.sup.astype(int)
print('reads present in hac / fast / sup:', int(d.hac.sum()), int(d.fast.sum()), int(d.sup.sum()), '| in none of the three:', int((d.nsets == 0).sum()), f'({100 * (d.nsets == 0).mean():.1f}% of all reads) | median duration {d[d.nsets == 0].s.median():.2f} s vs {d.s.median():.2f} s overall; appear in a duplex read id: {100 * d[d.nsets == 0].in_dup.mean():.1f}%')
print('share of reads missing from each set, by duration:'); [print(f'  {a:>5}-{b if b < 1e8 else "inf":<5}s hac {100 * (~d.hac[(d.s >= a) & (d.s < b)]).mean():5.1f}%  fast {100 * (~d.fast[(d.s >= a) & (d.s < b)]).mean():5.1f}%  sup {100 * (~d.sup[(d.s >= a) & (d.s < b)]).mean():5.1f}%  none {100 * (d.nsets[(d.s >= a) & (d.s < b)] == 0).mean():5.1f}%') for a, b in [(0.4, 2), (2, 4), (4, 8), (8, 16), (16, 1e9)]]
for a, b, lab in [(0.4, 2, 'short (<2 s)'), (2, 1e9, 'long (>=2 s)')]:
    m = d[(~d.hac) & (d.s >= a) & (d.s < b)]; print(f'  hac no-call {lab}: n {len(m)} | present in fast {100 * m.fast.mean():.0f}% sup {100 * m.sup.mean():.0f}% none {100 * (m.nsets == 0).mean():.0f}% | median Q when present: sup {m.q_sup.median():.1f}, fast {m.q_fast.median():.1f}')
print('\n== 4. direct test: Dorado fast v5.2.0 (CPU) on 200 reads missing from all three sets + 200 controls, read splitting on vs off ==')
def load(fn):
    out = []
    with open(fn) as f:
        while True:
            h = f.readline()
            if not h: break
            s = f.readline().strip(); f.readline(); q = f.readline().strip(); a = np.frombuffer(q.encode(), np.uint8).astype(float) - 33; out.append((h[1:].split()[0], len(s), -10 * np.log10(np.mean(10 ** (-a / 10)))))
    return out
none = set(open(W + 'nocall_test/ids_none.txt').read().split()); ctrl = set(open(W + 'nocall_test/ids_ctrl.txt').read().split())
for fn in ('split_on', 'split_off'):
    R = load(W + f'nocall_test/{fn}.fastq'); S = {r[0] for r in R}; kids = [r for r in R if r[0] not in none | ctrl]
    print(f'  {fn}: {len(R)} output reads from 400 input reads | original id still present: missing-from-all-sets {len(none & S)}/200, controls {len(ctrl & S)}/200 | new child ids {len(kids)} | total {sum(r[1] for r in R) / 1e6:.2f} Mb')
off = {r[0]: r for r in load(W + 'nocall_test/split_off.fastq')}
for nm, grp in (('missing-from-all-sets', none), ('control', ctrl)): q = np.array([off[i][2] for i in grp]); L = np.array([off[i][1] for i in grp]); print(f'  whole reads (splitting off): {nm:<22} median Q {np.median(q):.1f}, share Q<8 {100 * (q < 8).mean():.1f}%, median length {int(np.median(L))} bp')
print('\n== 5. what the gate flags, by category (keep 0.98) ==')
for rule, col in (('median-anchored', 'med'), ('rolling quantile', 'roll')):
    f = d[d[col]]; called = f[f.hac]; nc = f[~f.hac]; short = nc[nc.s < 2]; longn = nc[nc.s >= 2]
    print(f'{rule}: flagged {len(f)}\n  called, Q<10                   {int((called.meanQ < 10).sum()):>6} ({100 * (called.meanQ < 10).sum() / len(f):4.1f}%)\n  called, Q>=10                  {int((called.meanQ >= 10).sum()):>6} ({100 * (called.meanQ >= 10).sum() / len(f):4.1f}%)  [Q>=15: {int((called.meanQ >= 15).sum())}]')
    print(f'  no hac call, short (<2 s)      {len(short):>6} ({100 * len(short) / len(f):4.1f}%)  [{100 * short.sup.mean():.0f}% in sup, median sup Q {short.q_sup.median():.1f}: fail-like]\n  no hac call, long (>=2 s)      {len(longn):>6} ({100 * len(longn) / len(f):4.1f}%)  [{100 * (longn.nsets == 0).mean():.0f}% in none of the 3 sets: probably split reads]')
    sl = (d.nsets == 0) & (d.s >= 2); print(f'  flag rate: split-like reads {100 * d[sl][col].mean():.1f}% vs all other reads {100 * d[~sl][col].mean():.1f}%')
