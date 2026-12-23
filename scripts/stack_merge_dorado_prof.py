import os, sys, pickle, hashlib, numpy as np
sys.path.insert(0, os.path.expanduser('~/rawsamble_work/pylibs')); import pod5, pysam
K = os.path.expanduser('~/rawsamble_work/kpc2_pool/'); TG = pickle.load(open(os.path.expanduser('~/rawsamble_work/livetest/targets40.pkl'), 'rb')); hh = lambda s: hashlib.md5(np.asarray(s).tobytes()).hexdigest()
need = {hh(p[0]) for _, _, pt in TG for p in pt}; name = {}
with pod5.Reader(K + 'pooled.pod5') as rd:
    for r in rd.reads():
        h = hh(r.signal)
        if h in need: name[h] = str(r.read_id)
print('partner signals', len(need), 'named', len(name)); want = set(name.values()) | {n for n, _, _ in TG}; C = {}
for r in pysam.AlignmentFile(K + 'moves/kpc2.bam', check_sq=False):
    if r.query_name not in want or r.query_sequence is None: continue
    mv = np.array(r.get_tag('mv')); st = mv[0]; pos = r.get_tag('ts') + (np.flatnonzero(mv[1:]) + .5) * st; s = np.frombuffer(r.query_sequence.encode(), np.uint8); q = 1 - 10 ** (-np.array(r.query_qualities, float) / 10.); q = np.clip(q, .3, .999)
    b = np.searchsorted(np.frombuffer(b'ACGT', np.uint8), s); P = np.repeat(((1 - q) / 3)[:, None], 4, 1); P[np.arange(len(b)), b] = q; assert len(pos) == len(b); C[r.query_name] = (pos, P.astype(np.float32))
E = (np.zeros(0), np.zeros((0, 4), np.float32)); print('calls found', len(C), 'of', len(want))
pickle.dump(([C.get(n, E) for n, _, _ in TG], [[(*C.get(name.get(hh(p[0])), E), *p[1:]) for p in pt] for _, _, pt in TG]), open('dorado_prof.pkl', 'wb'))
