"""What are the reads that have NO public hac call (melb2)?  Part 1: POD5 metadata of every read (end reason, mux state, open-pore level, length, channel) for called vs no-call reads.
Writes gate_eval/nocall_meta.parquet-like TSV.   usage: gate_nocall_meta.py"""
import os, glob, numpy as np, pandas as pd, pod5
from multiprocessing import get_context
W = os.path.expanduser('~/rawsamble_work/melb2/')
def work(f):
    rows = []
    with pod5.Reader(f) as r:
        for rec in r.reads():
            er = rec.end_reason; rows.append((str(rec.read_id), er.reason.name, bool(er.forced), float(rec.median_before), int(rec.sample_count), int(rec.num_reads_since_mux_change), float(rec.time_since_mux_change),
                                              int(rec.num_minknow_events), int(rec.pore.channel), int(rec.pore.well), int(rec.start_sample)))
    return rows
if __name__ == '__main__':
    files = sorted(glob.glob(W + 'raw/**/*.pod5', recursive=True))
    with get_context('fork').Pool(8) as p: rows = [r for part in p.imap(work, files) for r in part]
    d = pd.DataFrame(rows, columns=['read_id', 'end_reason', 'forced', 'median_before', 'n_samples', 'reads_since_mux', 'time_since_mux', 'n_events', 'channel', 'well', 'start_sample'])
    q = pd.read_csv(W + 'drift/q_all.tsv', sep='\t').drop_duplicates('read_id').set_index('read_id'); d['meanQ'] = d.read_id.map(q.meanQ); d['called'] = d.meanQ.notna()
    d.to_csv(W + 'gate_eval/nocall_meta.tsv', sep='\t', index=False); print(len(d), 'reads;', int((~d.called).sum()), 'no-call')
