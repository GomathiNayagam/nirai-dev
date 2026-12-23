"""Are the cross-species overlaps real? For a close-pair mix, map ALL reads to the PATHOGEN reference (minimap2 map-ont) and, for every reported pair (score>=1.0), check whether the two reads land on the same stretch of that reference (same strand, >=OVL bp of reference overlap).
Same-species pairs are the control. usage: pairmix_overlap_check.py TAG PATHOGEN_REF OUTNAME   (TAG = cache tag in strepmix/, e.g. kleb_r6 or r6)"""
import sys, os, pickle, subprocess, collections, numpy as np
TAG, REF, OUTN = sys.argv[1], sys.argv[2], sys.argv[3]; OVL = int(os.environ.get('OVL', 300)); MD = os.path.expanduser('~/rawsamble_work/strepmix/')
M = pickle.load(open(MD + f'mix_{TAG}.pkl', 'rb')); names, org, fq = M['names'], M['org'], M['fq']; D = pickle.load(open(MD + f'pairs_{TAG}.pkl', 'rb')); F = np.array(D['PAIRS'])
fa = MD + f'ovcheck_{TAG}.fastq'
with open(fa, 'w') as o: o.writelines(fq[n] for n in names)
paf = subprocess.run(['minimap2', '-x', 'map-ont', '-t', '4', '--secondary=no', REF, fa], capture_output=True, text=True).stdout
aln = {}
for l in paf.splitlines():
    f = l.split('\t'); q = f[0]; mq = int(f[11])
    if mq < 5: continue
    if q not in aln or int(f[9]) > aln[q][5]: aln[q] = (f[5], int(f[7]), int(f[8]), f[4], mq, int(f[9]), int(f[10]))
isR = np.array([org[n] == 'R' for n in names]); out = open(os.path.expanduser('~/thusumbu_repo/results/' + OUTN), 'a')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n')
P(f'\n=== overlap check {TAG}: reads mapped to the pathogen reference (mapq>=5): rare {sum(1 for i,n in enumerate(names) if isR[i] and n in aln)} of {int(isR.sum())}, dominant {sum(1 for i,n in enumerate(names) if not isR[i] and n in aln)} of {int((~isR).sum())}; real-overlap rule = same contig, same strand, >={OVL} bp of reference overlap ===')
ii = F[:, 0].astype(int); jj = F[:, 1].astype(int); sc = F[:, 3] >= 1.0
for lab, mask in (('same-species pairs (control)', sc & (isR[ii] == isR[jj])), ('cross-species pairs', sc & (isR[ii] != isR[jj]))):
    idx = np.flatnonzero(mask); both = 0; real = 0; samestrand_no = 0; far = 0; ident = []
    for k in idx:
        a = aln.get(names[ii[k]]); b = aln.get(names[jj[k]])
        if a is None or b is None: continue
        both += 1
        if a[0] != b[0] or a[3] != b[3]: samestrand_no += 1; continue
        ov = min(a[2], b[2]) - max(a[1], b[1])
        if ov >= OVL: real += 1
        else: far += 1
    P(f'  {lab}: {len(idx)} pairs; both reads mapped {both} ({100*both/max(1,len(idx)):.1f}%); of those: real overlap {real} ({100*real/max(1,both):.1f}%), different contig or strand {samestrand_no} ({100*samestrand_no/max(1,both):.1f}%), same strand but <{OVL} bp overlap {far} ({100*far/max(1,both):.1f}%)')
for lab, sel in (('rare reads', isR), ('dominant reads', ~isR)):
    ids = [aln[n] for i, n in enumerate(names) if sel[i] and n in aln]
    if ids: P(f'  {lab} mapped to the pathogen reference: median identity {np.median([a[6] and a[5]/a[6] for a in ids]):.3f} (matches/aligned length), median mapq {np.median([a[4] for a in ids]):.0f}')
P('OVCHECK_DONE ' + TAG)
