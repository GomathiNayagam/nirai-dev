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
caller = NSK.StackCaller(threads=16); ARMS = {'triage-pass pairs S>=0.5': (0.5, 99), 'triage-pass pairs S>=1.0': (1.0, 99), 'only weak pairs 0.5<=S<1.0': (0.5, 1.0)}
calls = {a: {} for a in ARMS}; info = {a: [] for a in ARMS}; npart = {a: [] for a in ARMS}
for k, n in enumerate(bb):
    allp = ch[n] + rev[n]
    for arm, (lo_, hi_) in ARMS.items():
        pt = [p for p in allp if lo_ <= p[1] < hi_ and p[0] in sig]; npart[arm].append(len(pt))
        seq, inf = caller.call_read(sig[n], [(sig[p[0]], p[2], p[3], p[4], p[5]) for p in pt]); calls[arm][n] = seq; info[arm].append(inf['mean_partners'])
    if k % 10 == 0: print(f'  read {k}/{len(bb)} {time.time()-t0:.0f}s', flush=True)
fq = M['fq']; calls['hac (public calls)'] = {n: fq[n].split('\n')[1] for n in bb}
def score(c):
    fa = MD + 'stackcalls_reuse_kleb_r6.fa'
    with open(fa, 'w') as o:
        for n, s in c.items():
            if s: o.write(f'>{n}\n{s}\n')
    paf = subprocess.run(['minimap2', '-cx', 'map-ont', '-t', '16', '--secondary=no', RARREF, fa], capture_output=True, text=True).stdout; best = {}
    for l in paf.splitlines():
        f = l.split('\t'); nmv = int([x for x in f[12:] if x.startswith('NM:i:')][0][5:])
        if f[0] not in best or int(f[10]) > best[f[0]][1]: best[f[0]] = (nmv, int(f[10]))
    return 100 * (1 - sum(v[0] for v in best.values()) / max(1, sum(v[1] for v in best.values()))), len(best)
P('\n=== Stack with partners from the triage overlap pass, kleb_r6, 60 reads ===')
for arm, c in calls.items():
    idn, nmap = score(c); P(f'{arm:<30} identity {idn:.2f}%, reads mapped {nmap}' + (f', partners per read {np.mean(npart[arm]):.1f}, per window {np.mean(info[arm]):.2f}' if arm in info else ''))
P('(earlier, separate search at S>=0.5: single 79.21, all partners 84.91, hac 96.72)'); P('REUSEACCDONE')
