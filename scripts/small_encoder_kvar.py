"""First 20,000 K. variicola AJ292 reads (organism never used in training or for any decision): overlaps of v4 vs student, release Seeder settings; truth = minimap2 of the public hac calls to CP149491.1"""
import os, sys, time, subprocess, numpy as np, pod5, torch
R = os.path.expanduser('~/rawsamble_work/'); sys.path.insert(0, R + 'pylibs'); sys.path.insert(0, os.path.expanduser('~/nirai')); import faiss, nirai.seeder as SD; from nirai.triage import StreamTriage; from student import Student
faiss.omp_set_num_threads(12); import glob; sig = {}; o = []; fs = glob.glob(R + 'varied/AJ292_KVAR/raw/**/*.pod5', recursive=True); seen = set(); called = {l[1:].split()[0] for i, l in enumerate(open(R + 'varied/AJ292_KVAR/hac.fastq')) if i % 4 == 0}
for f in fs:
    with pod5.Reader(f) as rd: o += [(r.start_sample, str(r.read_id)) for r in rd.reads() if str(r.read_id) in called]
names = [n for _, n in sorted(o)[:20000]]; want = set(names); assert len(want) == len(names)
for f in fs:
    with pod5.Reader(f) as rd:
        for r in rd.reads(selection=names, missing_ok=True): sig[str(r.read_id)] = r.signal
subprocess.run(f'minimap2 -x map-ont --secondary=no -t 14 {R}pairs_ref/ajvar.fa {R}varied/AJ292_KVAR/hac.fastq > s.paf 2>/dev/null', shell=True); T = {}
for l in open('s.paf'):
    c = l.split('\t')
    if int(c[11]) >= 20 and c[0] not in T: T[c[0]] = (c[5], c[4], int(c[7]), int(c[8]))
idx = {n: i for i, n in enumerate(names)}; C = np.array([hash(T[n][:2]) if n in T else 0 for n in names]); a = np.array([T[n][2] if n in T else -1 for n in names]); b = np.array([T[n][3] if n in T else -1 for n in names]); m = a >= 0; print(f'{len(names)} reads, {m.sum()} placed', flush=True)
true = {}
for i in np.flatnonzero(m): e = i // 100 * 100; ov = np.minimum(b[:e], b[i]) - np.maximum(a[:e], a[i]); true[i] = set(np.flatnonzero(m[:e] & (C[:e] == C[i]) & (ov >= 500)))
bins = ((0, 1000), (1000, 2000), (2000, 5000), (5000, 10**9)); base = None
for k in ('v4', 'student'):
    sd = SD.Seeder(threads=12)
    if k == 'student': s = Student(); s.load_state_dict(torch.load('student_half.pt')); sd.net = s.eval()
    recs = {}; ch = []; st = StreamTriage(5); t = time.time()
    for q in range(0, len(names), 100): nm = names[q:q+100]; r = sd.add_reads(nm, [sig[n] for n in nm]); recs.update(r); ch += [c for _, c in st.push(nm, sd.qlen, r)]
    hit = np.zeros(4); tl = np.zeros(4); rep = ok = 0
    for i, tr in true.items():
        g = {idx[x[0]] for x in recs[names[i]]}; g = {j for j in g if m[j]}; z = next(q for q, (lo, hi) in enumerate(bins) if lo <= b[i] - a[i] < hi); hit[z] += len(g & tr); tl[z] += len(tr); rep += len(g); ok += sum(1 for j in g if C[j] == C[i] and min(b[i], b[j]) > max(a[i], a[j]))
    ch = np.array(ch); base = ch if base is None else base; NS = np.array([len(sig[n]) for n in names])
    print(f'{k:<8} reported {rep}, true {100*ok/max(rep,1):.1f}%; found {100*hit.sum()/tl.sum():.1f}% (<1/1-2/2-5/5+ kb: ' + '/'.join(f'{100*x/max(y,1):.1f}' for x, y in zip(hit, tl)) + f'); samples saved {100*(1-NS[ch].sum()/NS.sum()):.1f}%; same decision as v4 {100*(ch==base).mean():.1f}%; {time.time()-t:.0f} s', flush=True)
