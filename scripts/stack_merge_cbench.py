import merge, cmerge, pickle, time, numpy as np
from concurrent.futures import ThreadPoolExecutor
B, PR = pickle.load(open('dorado_prof.pkl', 'rb')); ids = [n for n, _, _ in merge.TG]; J = list(zip(ids, B, PR)); print('bases', sum(len(b[0]) for b in B), 'samples', sum(len(x[1]) for x in merge.TG))
for mc in (3, 8):
    ref = {n: cmerge.merge(p, q, r, mc, 400, 0)[0] for n, (p, q), r in J}; print(f'max {mc}: wide band identity {merge.ident(ref,"x")[0]:.2f}')
    for bd in (96, 48, 24):
        t = time.time(); c = {n: cmerge.merge(p, q, r, mc, bd)[0] for n, (p, q), r in J}; tc = time.time() - t
        with ThreadPoolExecutor(4) as ex: t = time.time(); list(ex.map(lambda j: cmerge.merge(*j[1], j[2], mc, bd), J)); t4 = time.time() - t
        a = merge.ident(c, "x"); print(f'   exact-match anchors + band {bd}: identity {a[0]:.2f} ({a[1]}/40, {a[2]:.0f}% aligned), {tc:.2f} s 1 thread, {t4:.2f} s 4 threads', flush=True)
