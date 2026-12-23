import os, sys, time, pickle, numpy as np
R = os.path.expanduser('~/rawsamble_work/'); sys.path.insert(0, R + 'pylibs'); sys.path.insert(0, os.path.expanduser('~/nirai'))
import faiss, pysam, nirai.seeder as SD
from nirai.triage import read_paf, StreamTriage
from nirai.merge import write_overlaps, merge_file
faiss.omp_set_num_threads(16); PD = R + 'kpc2_pool/'; D = 5; names, _, _ = read_paf(PD + 'online.paf'); EM, NS = pickle.load(open(PD + 'moves/emb_run_once_31422.pkl', 'rb')); t = time.time()
class Fk:
    def __init__(s, n, e): s.n = n; s.e = e
    def __len__(s): return s.n
sd = SD.Seeder(threads=8); sd._embed = lambda f: f.e; st = StreamTriage(D); dec = {}; ch = {}
for b in range(0, len(names), 100):
    nm = names[b:b + 100]; c = sd.add_reads_chains(nm, [Fk(NS[n], (EM[n].astype(np.float32), np.arange(len(EM[n]), dtype=np.int64) * 480 + 1000)) for n in nm], min_score=1.0); ch.update(c); dec.update(st.push(nm, sd.qlen, SD.recs_from_chains(c, sd.nsamples)))
write_overlaps('p.tsv', names, sd.nsamples, ch); keep = {n for n in names if dec[n]}; print(f'overlaps {time.time()-t:.0f} s; kept {len(keep)} of {len(names)} reads', flush=True)
def fq(src, dst):
    k = 0
    with open(src) as f, open(dst, 'w') as o, open(dst.replace('.fastq', '_q20.fastq'), 'w') as o2:
        while True:
            r = [f.readline() for _ in range(4)]
            if not r[0]: break
            n = r[0][1:].split()[0]
            if n in keep and n in both: o.write(f'@{n}\n{r[1]}+\n{r[3]}'); o2.write(f'@{n}\n{r[1]}+\n' + '5' * (len(r[1]) - 1) + '\n'); k += 1
    return k
ids = lambda p: {l[1:].split()[0] for i, l in enumerate(open(p)) if i % 4 == 0}
both = ids(PD + 'moves/kpc2.fastq') & ids(PD + 'pooled.fastq'); print('kept reads with both call sets', fq(PD + 'moves/kpc2.fastq', 'fast.fastq'), fq(PD + 'pooled.fastq', 'hac.fastq'), flush=True)
with pysam.AlignmentFile(PD + 'moves/kpc2.bam', check_sq=False) as f, pysam.AlignmentFile('fast.bam', 'wb', template=f) as o:
    for r in f:
        if r.query_name in keep and r.query_name in both: o.write(r)
for tag, src in (('fast', 'fast.bam'), ('hac', 'hac.fastq')):
    t = time.time(); print(tag, merge_file('p.tsv', src, tag + '_merge.fa', threads=16), f'{time.time()-t:.0f} s', flush=True)
    with open(tag + '_merge.fa') as f, open(tag + '_merge_q20.fastq', 'w') as o:
        for h in f: s = f.readline().strip(); o.write(f'@{h[1:].split()[0]}\n{s}\n+\n' + '5' * len(s) + '\n')
