"""hac + merge on the 40 KPC2 reads. hac calls (pooled.fastq) have no move table: base positions are spread evenly over the read's signal, the exact-match step corrects the drift. Fast is run the same way as a check of that shortcut."""
import os, sys, pickle, hashlib, numpy as np, merge, cmerge
sys.path.insert(0, os.path.expanduser('~/rawsamble_work/pylibs')); import pod5
K = os.path.expanduser('~/rawsamble_work/kpc2_pool/'); TG = merge.TG; hh = lambda s: hashlib.md5(np.asarray(s).tobytes()).hexdigest(); need = {hh(p[0]) for _, _, pt in TG for p in pt}; name = {}
with pod5.Reader(K + 'pooled.pod5') as rd:
    for r in rd.reads():
        h = hh(r.signal)
        if h in need: name[h] = str(r.read_id)
want = set(name.values()) | {n for n, _, _ in TG}; ns = {n: len(s) for n, s, _ in TG}; ns.update({name[hh(p[0])]: len(p[0]) for _, _, pt in TG for p in pt}); E = (np.zeros(0), np.zeros((0, 4), np.float32))
def load(f):
    C = {}
    with open(f) as fh:
        while True:
            r = [fh.readline().rstrip('\n') for _ in range(4)]
            if not r[0]: break
            n = r[0][1:].split()[0]
            if n not in want: continue
            b = np.searchsorted(np.frombuffer(b'ACGT', np.uint8), np.frombuffer(r[1].encode(), np.uint8)); q = np.clip(1 - 10 ** (-(np.frombuffer(r[3].encode(), np.uint8).astype(float) - 33) / 10), .3, .999); P = np.repeat(((1 - q) / 3)[:, None], 4, 1); P[np.arange(len(b)), b] = q; C[n] = ((np.arange(len(b)) + .5) * ns[n] / len(b), P.astype(np.float32))
    return C
for tag, f in (('fast', K + 'moves/kpc2.fastq'), ('hac', K + 'pooled.fastq')):
    C = load(f); ids = [n for n, _, _ in TG if n in C]; a = merge.ident({n: ''.join('ACGT'[k] for k in C[n][1].argmax(1)) for n in ids}, 'x'); print(f'{tag}: calls for {len(C)} of {len(want)} reads; alone {a[0]:.2f}% ({a[1]} reads)')
    for mc in (3, 8):
        o = {}; u = []
        for n, _, pt in TG:
            if n in C: o[n], k = cmerge.merge(*C[n], [(*C.get(name[hh(p[0])], E), *p[1:]) for p in pt], mc); u.append(k)
        a = merge.ident(o, f'{tag}_even_m{mc}'); print(f'   + merge up to {mc}: {a[0]:.2f}% ({a[1]} reads, {a[2]:.0f}% aligned), partners used {np.mean(u):.2f}'); pickle.dump(o, open(f'{tag}_even_m{mc}.pkl', 'wb'))
