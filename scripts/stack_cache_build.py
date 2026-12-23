"""Stack accuracy with partners taken from the triage overlap pass (no separate search), at pair-score cutoffs 0.5 and 1.0. Same 60 pathogen reads as pairmix_stack.py (kleb_r6)."""
import os, sys, subprocess, time
os.environ['NR'] = '100000'
src = open(os.path.expanduser('~/thusumbu_repo/scripts/stack_reuse_test.py')).read().split("sd = SeederStack")[0]; exec(src)
import nirai.stack as NSK
RARREF = R0 + 'pairs_ref/kpc2.fa'; OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_stackmix_reuse.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
bb = [l[1:].strip() for l in open(MD + 'stackcalls_kleb_r6.fa') if l.startswith('>')]; print('backbone reads', len(bb), flush=True)
sd = SeederStack(threads=16, run_once=True); ch = {}; t0 = time.time()
for b in range(0, len(names), 400):
    ch.update(sd.add_reads_chains(names[b:b + 400], [sig[n] for n in names[b:b + 400]]))
    if (b // 400) % 8 == 0: print(f'  bank {b}/{len(names)} {time.time()-t0:.0f}s', flush=True)
rev = collections.defaultdict(list)
for q, lst in ch.items():
    for (t, sc, lo, hi, sl, ic) in lst: rev[t].append((q, sc, sl * lo + ic, sl * hi + ic, 1 / sl, -ic / sl))
cache = {}
for n in bb: cache[n] = dict(sig=sig[n], seq_hac=M['fq'][n].split('\n')[1], partners=[(sig[p[0]], p[2], p[3], p[4], p[5], p[1]) for p in ch[n] + rev[n] if p[0] in sig])
pickle.dump(cache, open(MD + 'stackcache_kleb_r6.pkl', 'wb')); print('CACHEDONE', len(cache), 'reads, partners per read', np.mean([len(v['partners']) for v in cache.values()]), flush=True)
