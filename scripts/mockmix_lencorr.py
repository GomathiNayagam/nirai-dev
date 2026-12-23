"""Length correction for the SEEDER's depth estimate (stage 1: tables + closed-loop effect), on the mock mixes (KPC2 + rare S. aureus), score>=1.0 crowd ON.
The triage divides each read's estimated window depth by the overlap recall of its length bin (nirai.triage.RECALL_BY_LEN, measured for Rawsamble).  Here the table is measured for the seeder:
  recall(bin) = sum(estimated depth) / sum(true same-strand depth) over reads in the bin, from a replay of the UNCORRECTED seeder decisions (true overlaps from alignments to the genomes).
Tables are fitted per genome (K = KPC2, S = S. aureus) and per mix; the cross test applies the KPC2 table to S. aureus and the S. aureus table to KPC2.
Closed-loop effect of each table (none / K / S) at D=5,10: bases kept per genome, rare-genome share kept, corrected-estimate / true depth, decisions vs oracle (wasted = chose, oracle skipped; lost = skipped, oracle chose).
usage: mockmix_lencorr.py -> results/nirai_mockmix_lencorr.txt, tables mockmix/lentab_{K,S}.json"""
import os, sys, json, pickle, subprocess, numpy as np
sys.path.insert(0, os.path.expanduser('~/thusumbu_repo'))
import nirai.triage as T
from nirai.triage import triage, window_depth
R0 = os.path.expanduser('~/rawsamble_work/'); MD = R0 + 'mockmix/'; CH = 2000; EDGES = [1000, 2000, 4000, 8000, float('inf')]; EPB = T.EVENTS_PER_BASE
OUT = open(os.path.expanduser('~/thusumbu_repo/results/nirai_mockmix_lencorr.txt'), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); OUT.write(s + '\n'); OUT.flush()
def load(TAG):
    M = pickle.load(open(MD + f'mix_{TAG}.pkl', 'rb')); names, org, fq = M['names'], M['org'], M['fq']; qlen = {n: len(fq[n].split('\n')[1]) for n in names}; isS = np.array([org[n] == 'S' for n in names])
    Dd = pickle.load(open(MD + f'pairs_{TAG}.pkl', 'rb')); F = np.array(Dd['PAIRS']); siglen = Dd['siglen']; rec_s = {r: [] for r in names}
    for k in np.flatnonzero(F[:, 3] >= 1.0):
        i, j, n, S, lo, hi, n85 = F[k]; i, j = int(i), int(j); f = qlen[names[i]] / siglen[i]; rec_s[names[i]].append((names[j], int(max(0, lo - CH // 2) * f), int(min(siglen[i], hi + CH // 2) * f)))
    oc = MD + f'oracle_{TAG}.pkl'
    if os.path.exists(oc): rec_o, mapped = pickle.load(open(oc, 'rb'))
        
    else:
        p = subprocess.Popen(['minimap2', '-x', 'map-ont', '-t', '8', '--secondary=no', MD + 'both.fa', MD + f'mapme_{TAG}.fastq'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True); best = {}
        for l in p.stdout:
            f = l.split('\t'); n = f[0]; al = int(f[3]) - int(f[2])
            if int(f[11]) >= 10 and (n not in best or al > best[n][0]): best[n] = (al, f[5], f[4], int(f[2]), int(f[3]), int(f[7]), int(f[8]))
        p.wait(); mapped = np.array([n in best for n in names]); by = {}
        for i, n in enumerate(names):
            if n in best: by.setdefault((best[n][1], best[n][2]), []).append(i)
        rec_o = {r: [] for r in names}
        for (ctg, st), ids in by.items():
            ids = np.array(ids); A = np.array([best[names[i]][5] for i in ids]); B = np.array([best[names[i]][6] for i in ids])
            for a_, i in enumerate(ids):
                m = (ids < i) & (A < B[a_] - 100) & (B > A[a_] + 100); _, _, _, qs, qe, ts, te = best[names[i]]
                for jj in np.flatnonzero(m):
                    lo = max(A[a_], A[jj]); hi = min(B[a_], B[jj]); q0, q1 = (qs + lo - ts, qs + hi - ts) if st == '+' else (qe - (hi - ts), qe - (lo - ts))
                    if q1 - q0 >= 100: rec_o[names[i]].append((names[ids[jj]], int(max(0, q0)), int(min(qlen[names[i]], q1))))
        pickle.dump((rec_o, mapped), open(oc, 'wb'))
    return names, qlen, isS, rec_s, rec_o, mapped
def set_table(tab):
    T.RECALL_BY_LEN = tuple((hi, r) for hi, r in zip(EDGES, tab)) if tab is not None else T.RECALL_BY_LEN
def run(names, qlen, rec_s, D, tab):
    keep = T.RECALL_BY_LEN; T.RECALL_BY_LEN = tuple((hi, r) for hi, r in zip(EDGES, tab)) if tab is not None else keep
    try: return triage(names, qlen, rec_s, D, length_correct=tab is not None)
    finally: T.RECALL_BY_LEN = keep
def fit(names, qlen, isS, rec_s, rec_o, mapped, D):
    idx = {n: i for i, n in enumerate(names)}; ch = triage(names, qlen, rec_s, D, length_correct=False); est = {False: np.zeros(4), True: np.zeros(4)}; tru = {False: np.zeros(4), True: np.zeros(4)}
    for i, n in enumerate(names):
        nb = qlen[n] / EPB
        if not mapped[i] or nb < 1000: continue
        b = next(k for k in range(4) if nb < EDGES[k + 1]); est[bool(isS[i])][b] += window_depth(qlen[n], rec_s[n], ch, idx, 1000).mean(); tru[bool(isS[i])][b] += window_depth(qlen[n], rec_o[n], ch, idx, 1000).mean()
    return {g: est[g] / np.maximum(tru[g], 1e-9) for g in (False, True)}
data = {t: load(t) for t in ('r6', 'r20')}; tabs = {'K': [], 'S': []}
P('\n=== length correction (seeder, score>=1.0 crowd ON): recall table = sum(est)/sum(true same-strand depth) by read-length bin of nb = bases/1.1: 1-2 kb, 2-4, 4-8, 8+ ===')
for t, d in data.items():
    for D in (5, 10):
        r = fit(*d, D); P(f'fit {t} D={D}: KPC2 ' + ' '.join(f'{x:.2f}' for x in r[False]) + ' | S. aureus ' + ' '.join(f'{x:.2f}' for x in r[True]) + f'   (old Rawsamble table: 0.21 0.50 0.63 0.76)'); tabs['K'].append(r[False]); tabs['S'].append(r[True])
TK = np.mean(tabs['K'], 0); TS = np.mean(tabs['S'], 0); P('frozen tables (mean over mixes and D): KPC2 ' + ' '.join(f'{x:.2f}' for x in TK) + ' | S. aureus ' + ' '.join(f'{x:.2f}' for x in TS))
for nm, tb in (('K', TK), ('S', TS)): json.dump({'edges': EDGES[:-1] + [1e18], 'recall': [float(x) for x in np.r_[0.2, tb]][:5]}, open(MD + f'lentab_{nm}.json', 'w'))
TABLES = {'none': None, 'KPC2-table': np.r_[0.2, TK], 'S.aureus-table': np.r_[0.2, TS]}
for t, (names, qlen, isS, rec_s, rec_o, mapped) in data.items():
    idx = {n: i for i, n in enumerate(names)}; real = np.array([qlen[n] for n in names])
    for D in (5, 10):
        orc = triage(names, qlen, rec_o, D, length_correct=False); P(f'-- mix {t}, D={D}: oracle (true overlaps) chose {100*orc.mean():.1f}% of reads; oracle keeps KPC2 {100*real[orc&~isS].sum()/real[~isS].sum():.1f}% / S. aureus {100*real[orc&isS].sum()/real[isS].sum():.1f}% of bases')
        for nm, tb in TABLES.items():
            ch = run(names, qlen, rec_s, D, tb); ec = []; tt = []; gg = []
            for i, n in enumerate(names):
                nb = qlen[n] / EPB
                if not mapped[i] or nb < 1000: continue
                rc = 1.0 if tb is None else next(r for hi, r in zip(EDGES, tb) if nb < hi); e = window_depth(qlen[n], rec_s[n], ch, idx, 1000).mean() / rc; tr = window_depth(qlen[n], rec_o[n], ch, idx, 1000).mean(); ec.append(e); tt.append(tr); gg.append(isS[i])
            ec, tt, gg = map(np.array, (ec, tt, gg)); m = mapped & (real >= 1100)
            ag = {g: (np.mean((ch == orc)[m & (isS == g)]), (m & (isS == g) & ch & ~orc).sum() / (m & (isS == g)).sum(), (m & (isS == g) & ~ch & orc).sum() / (m & (isS == g)).sum()) for g in (False, True)}
            P(f'  table {nm:<14} chose {100*ch.mean():.1f}% | total saved {100*(1-real[ch].sum()/real.sum()):.1f}% | KPC2 kept {100*real[ch&~isS].sum()/real[~isS].sum():.1f}% (est/true {ec[~gg].sum()/max(1e-9,tt[~gg].sum()):.2f}; agree {100*ag[False][0]:.0f}% wasted {100*ag[False][1]:.0f}% lost {100*ag[False][2]:.0f}%) | S. aureus kept {100*real[ch&isS].sum()/real[isS].sum():.1f}% (est/true {ec[gg].sum()/max(1e-9,tt[gg].sum()):.2f}; agree {100*ag[True][0]:.0f}% wasted {100*ag[True][1]:.0f}% lost {100*ag[True][2]:.0f}%)')
P('LENCORR_DONE')
