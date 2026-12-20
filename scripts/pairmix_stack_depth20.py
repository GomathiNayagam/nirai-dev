"""Nirai Stack on a close-pair mix: call whole pathogen reads with partners from different sets, score against the pathogen reference.
usage: PAIR=kleb DOMD=20 NB=60 python3 pairmix_stack.py r6   (uses cached mix_kleb_r6.pkl and pairs_kleb_r6.pkl; released nirai from ~/nirai)
Arms: single read (no partners), all seeder partners, same-species partners only, other-species partners only, partners among triage-kept reads (D=5, all pairs), partners among triage-skipped reads. Hac (public calls) shown for scale."""
import os, sys, glob, pickle, subprocess, importlib.util, collections, time
import numpy as np, pod5
sys.path.insert(0, os.path.expanduser('~/nirai')); sys.path.append(os.path.expanduser('~/rawsamble_work/pylibs'))
import nirai.stack as NSK, nirai.seeder as NS
PAIR = os.environ.get('PAIR', 'kleb'); R0 = os.path.expanduser('~/rawsamble_work/'); MD = R0 + 'strepmix/'; TAGI = sys.argv[1]; PRE = '' if PAIR == 'strep' else PAIR + '_'; TAG = PRE + TAGI
CFG = {'kleb': (R0 + 'varied/AJ292_KVAR/raw/**/*.pod5', R0 + 'kpc2_pool/pooled.pod5', R0 + 'pairs_ref/kpc2.fa', 'K. pneumoniae'),
       'strep': (R0 + 'varied/MMC234_DYSG/raw/**/*.pod5', R0 + 'rdh275/raw/**/*.pod5', R0 + 'strepmix/CP149486.fa', 'S. pyogenes')}[PAIR]
DOMPOD, RARPOD, RARREF, RARNAME = CFG; NB = int(os.environ.get('NB', 60))
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_stackmix_depth20.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
spec = importlib.util.spec_from_file_location('triage_dev', os.path.expanduser('~/thusumbu_repo/nirai/triage.py')); TD = importlib.util.module_from_spec(spec); spec.loader.exec_module(TD)
M = pickle.load(open(MD + f'mix_{TAG}.pkl', 'rb')); names, org, fq = M['names'], M['org'], M['fq']; N = len(names); qlen = {n: len(fq[n].split('\n')[1]) for n in names}
D = pickle.load(open(MD + f'pairs_{TAG}.pkl', 'rb')); F = np.array(D['PAIRS']); siglen = D['siglen']; CH = 2000
sc = F[:, 3] >= 1.0; recs = {r: [] for r in names}
for k in np.flatnonzero(sc):
    i, j, n, S, lo, hi, n85 = F[k]; i, j = int(i), int(j); f = qlen[names[i]] / siglen[i]; recs[names[i]].append((names[j], int(max(0, lo - CH // 2) * f), int(min(siglen[i], hi + CH // 2) * f)))
kept = set(np.array(names)[TD.triage(names, qlen, recs, 5, length_correct=False)]); P(f'\n=== STACK on {TAG}: triage D=5 (all pairs) keeps {len(kept)} of {N} reads ===')
sig = {}
for pat, tg in ((DOMPOD, 'D'), (RARPOD, 'R')):
    sel = {n for n in names if org[n] == tg}
    for f in sorted(glob.glob(pat, recursive=True)):
        with pod5.Reader(f) as rd:
            have = [i for i in map(str, rd.read_ids) if i in sel]
            if not have: continue
            for rec in rd.reads(selection=have): sig[str(rec.read_id)] = rec.signal.astype(np.float32)
P(f'signals {len(sig)} of {N}'); t0 = time.time()
sd = NS.Seeder(threads=16, run_once=True); nm = [n for n in names if n in sig]
for b in range(0, len(nm), 400):
    sd.add_reads(nm[b:b + 400], [sig[n] for n in nm[b:b + 400]])
    if (b // 400) % 10 == 0: P(f'  bank {b}/{len(nm)} {time.time()-t0:.0f}s')
rng = np.random.default_rng(5); cand = [n for n in nm if org[n] == 'R' and 4000 <= qlen[n] <= 15000]; bb = [cand[i] for i in rng.permutation(len(cand))[:NB]]
caller = NSK.StackCaller(threads=16); ARMS = ['m=0','m=2','m=4','m=8','m=16','m=32','m=all']; MM = {'m=0':0,'m=2':2,'m=4':4,'m=8':8,'m=16':16,'m=32':32,'m=all':10**6}; TT = {a: 0.0 for a in ARMS}; TP = 0.0
def keep(arm, p): return True
calls = {a: {} for a in ARMS}; info = {a: [] for a in ARMS}; comp = []
for k, n in enumerate(bb):
    tq = time.time(); pt = sd.partners(n, sig[n], 0.5); TP += time.time() - tq; comp.append((len(pt), sum(org[p[0]] == 'D' for p in pt)))
    for arm in ARMS:
        ps = [(sig[p[0]], p[2], p[3], p[4], p[5]) for p in pt if keep(arm, p[0])][:MM[arm]]
        tq = time.time(); seq, inf = caller.call_read(sig[n], ps); TT[arm] += time.time() - tq; calls[arm][n] = seq; info[arm].append(inf['mean_partners'])
    if k % 5 == 0: P(f'  read {k}/{len(bb)} {time.time()-t0:.0f}s partners {comp[-1]}')
P('seconds per read: partner search %.2f; ' % (TP/len(bb)) + '; '.join(f'{a} {TT[a]/len(bb):.2f}' for a in ARMS)); P('bases per read %.0f' % (sum(qlen[n] for n in bb)/len(bb)))
calls['hac (public calls)'] = {n: fq[n].split('\n')[1] for n in bb}
def score(c):
    fa = MD + f'stackcalls_depth20_{TAG}.fa'
    with open(fa, 'w') as o:
        for n, s in c.items():
            if s: o.write(f'>{n}\n{s}\n')
    paf = subprocess.run(['minimap2', '-cx', 'map-ont', '-t', '16', '--secondary=no', RARREF, fa], capture_output=True, text=True).stdout
    best = {}
    for l in paf.splitlines():
        f = l.split('\t'); nmv = int([x for x in f[12:] if x.startswith('NM:i:')][0][5:])
        if f[0] not in best or int(f[10]) > best[f[0]][1]: best[f[0]] = (nmv, int(f[10]), int(f[9]))
    nm_ = sum(v[0] for v in best.values()); bl = sum(v[1] for v in best.values()); ql = sum(len(s) for s in c.values())
    return 100 * (1 - nm_ / max(1, bl)), 100 * sum(v[1] for v in best.values()) / max(1, ql), len(best)
P(f'{len(bb)} backbone pathogen reads ({sum(qlen[n] for n in bb)/1e6:.2f} Mb); partners per read: mean {np.mean([c[0] for c in comp]):.1f}, of which other species {100*sum(c[1] for c in comp)/max(1,sum(c[0] for c in comp)):.0f}%')
for arm, c in calls.items():
    idn, cov, nmap = score(c); P(f'{arm:<34} identity of aligned part {idn:.2f}%, aligned share of called bases {cov:.1f}%, reads mapped {nmap}' + (f', mean partners used per window {np.mean(info[arm]):.2f}' if arm in info else ''))
P('STACKMIX_DONE ' + TAG)
