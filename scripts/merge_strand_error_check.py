"""Error check on KPC2 fast calls (reads kept at D=10). Every read is placed on the true chromosome, so 'partners' here are TRUE overlaps lined up perfectly: an upper estimate of what voting can do.
Column vote (letter/deletion, and inserted letters) with the read itself + partners from the same strand, the opposite strand, or both."""
import os, re, subprocess, collections, numpy as np, pickle
W = os.path.expanduser('~/rawsamble_work/'); REF = W + 'kpc2_truth/KPC2__202310/reference.fna'; ref = {}
for l in open(REF):
    if l[0] == '>': n = l[1:].split()[0]; ref[n] = []
    else: ref[n].append(l.strip().upper())
G = ''.join(ref['chromosome']); N = len(G); code = np.full(256, 4, np.int8); code[[65, 67, 71, 84]] = range(4); g = code[np.frombuffer(G.encode(), np.uint8)]
b = np.flatnonzero(np.r_[True, g[1:] != g[:-1], True]); hp = np.repeat(np.diff(b), np.diff(b))      # homopolymer run length at each position
def load(fq):
    out = subprocess.run(f'minimap2 -cx map-ont --cs --secondary=no -t 10 {REF} {fq}', shell=True, capture_output=True, text=True).stdout; R = {}
    for l in out.splitlines():
        c = l.split('\t')
        if c[5] != 'chromosome' or int(c[11]) < 20 or c[0] in R or int(c[3]) - int(c[2]) < .8 * int(c[1]): continue
        a, e = int(c[7]), int(c[8]); B = g[a:e].copy(); I = np.zeros(e - a, np.int32); p = 0
        for op, v in re.findall(r'([:*+-])([0-9a-z]+)', next(x[5:] for x in c if x.startswith('cs:Z:'))):
            if op == ':': p += int(v)
            elif op == '*': B[p] = code[ord(v[1].upper())]; p += 1
            elif op == '-': B[p:p+len(v)] = 4; p += len(v)
            else:                                    # inserted letters: stored on the letter before; code = length and letters
                k = 1
                for ch in v[:12]: k = k * 4 + int(code[ord(ch.upper())])
                if p: I[p-1] = k
        R[c[0]] = (c[4], a, e, B, I)
    return R
inslen = lambda x: np.where(x > 0, np.floor(np.log2(np.maximum(x, 1)) / 2 + 1e-9), 0).astype(int)
def tally(B, I, t): sub = (B != t) & (B < 4); de = B == 4; return sub, de, inslen(I)
if __name__ == '__main__':
    F = load(W + 'mergevar10/fast_D10.fastq'); M = load(W + 'mergevar10/fast_merge8_D10.fa'); H = load(W + 'mergevar10/hac_D10.fastq'); pickle.dump(F, open('F.pkl', 'wb')); print(len(F), 'fast reads placed on the chromosome', flush=True)
    com = [n for n in F if n in M and n in H and F[n][2] - F[n][1] >= 2000]; rg = np.random.default_rng(3); Q = [com[i] for i in rg.permutation(len(com))[:1500]]
    print('\nA. Errors per 1000 letters by kind and by run length of the true letter (same 1,500 reads)')
    for k, X in (('fast', F), ('fast+merge', M), ('hac', H)):
        S = collections.Counter(); L = collections.Counter()
        for n in Q:
            s, a, e, B, I = X[n]; sub, de, ins = tally(B, I, g[a:e]); h = np.minimum(hp[a:e], 6); err = sub + de + ins; S.update(sub=sub.sum(), dele=de.sum(), ins=ins.sum(), n=e - a)
            for q in range(1, 7): z = h == q; L[q] += err[z].sum(); L['n', q] += z.sum()
        t = sum(S[x] for x in ('sub', 'dele', 'ins')); print(f"{k:<11} wrong {1e3*S['sub']/S['n']:5.1f} missing {1e3*S['dele']/S['n']:5.1f} extra {1e3*S['ins']/S['n']:5.1f} | share of errors in runs of 1/2/3/4/5/6+: " + '/'.join(f'{100*L[q]/t:.0f}' for q in range(1, 7)) + ' % | error rate there: ' + '/'.join(f"{100*L[q]/L['n',q]:.1f}" for q in range(1, 7)) + ' %', flush=True)
    st = np.array([F[n][1] for n in F]); en = np.array([F[n][2] for n in F]); sd = np.array([F[n][0] == '+' for n in F]); nm = list(F); ix = {n: i for i, n in enumerate(nm)}
    def mode(Mx, w, nc):
        V = np.zeros((nc, Mx.shape[1]), np.float32)
        for r, x in zip(Mx, w): ok = r >= 0; V[r[ok], np.flatnonzero(ok)] += x
        return V.argmax(0)
    arms = {'read alone': (0, 0), 'same 4': (4, 0), 'same 8': (8, 0), 'opposite 4': (0, 4), 'opposite 8': (0, 8), 'same 4 + opposite 4': (4, 4), 'same 8 + opposite 8': (8, 8), 'same 7 + self vs opp 8': (7, 8)}
    T = {k: collections.Counter() for k in arms}; fix = collections.Counter(); kept = {}
    for n in Q:
        s, a, e, B, I = F[n]; i = ix[n]; ov = np.minimum(en, e) - np.maximum(st, a); c = np.flatnonzero(ov >= .7 * (e - a)); c = c[c != i]; c = c[rg.permutation(len(c))]; same = [j for j in c if sd[j] == sd[i]]; opp = [j for j in c if sd[j] != sd[i]]
        if len(same) < 8 or len(opp) < 8: continue
        def rows(js):
            X = np.full((len(js) + 1, e - a), -1, np.int32); Y = X.copy(); X[0] = B; Y[0] = I
            for r, j in enumerate(js, 1): _, u, v, b2, i2 = F[nm[j]]; lo, hi = max(a, u), min(e, v); X[r, lo-a:hi-a] = b2[lo-u:hi-u]; Y[r, lo-a:hi-a] = i2[lo-u:hi-u]
            return X, Y
        res = {}
        for k, (x, y) in arms.items():
            X, Y = rows(same[:x] + opp[:y]); w = np.ones(len(X)); w[0] = 1.01; U, inv = np.unique(Y, return_inverse=True); inv = inv.reshape(Y.shape); 
            if U[0] == -1: inv = inv - 1; U = U[1:]
            cb = mode(X, w, 5); ci = U[mode(inv, w, len(U))]; res[k] = (cb, ci); sub, de, ins = tally(cb, ci, g[a:e]); T[k].update(e_=(sub.sum() + de.sum() + ins.sum()), sub=sub.sum(), ind=de.sum() + ins.sum(), n=e - a + ins.sum())
        bad = lambda k: (res[k][0] != g[a:e]) | (res[k][1] > 0); s8, o8 = bad('same 8'), bad('opposite 8'); fix.update(same_wrong=s8.sum(), opp_right=(s8 & ~o8).sum(), opp_wrong=o8.sum(), n=e - a, reads=1)
    print(f"\nB. Voting with true partners, {fix['reads']} reads with 8+ partners on each strand")
    for k, t in T.items(): print(f"{k:<24} accuracy {100*(1-t['e_']/t['n']):6.2f}% | wrong letters {1e3*t['sub']/t['n']:5.2f}, missing/extra {1e3*t['ind']/t['n']:5.2f} per 1000", flush=True)
    print(f"where the same-strand vote is wrong ({1e3*fix['same_wrong']/fix['n']:.1f} per 1000 letters), the opposite-strand vote is right in {100*fix['opp_right']/fix['same_wrong']:.0f}%")
    # C. whole-depth consensus per strand: shared (systematic) mistakes and what surrounds them
    VB = {q: np.zeros((5, N), np.uint16) for q in '+-'}; VI = {q: np.zeros((2, N), np.uint16) for q in '+-'}
    for s, a, e, B, I in F.values(): VB[s][B, np.arange(a, e)] += 1; VI[s][(I > 0).astype(int), np.arange(a, e)] += 1
    wr = {q: (VB[q].argmax(0) != g) | (VI[q][1] > VI[q][0]) for q in '+-'}; both = ((VB['+'].astype(int) + VB['-']).argmax(0) != g) | ((VI['+'][1].astype(int) + VI['-'][1]) > (VI['+'][0].astype(int) + VI['-'][0])); d = (VB['+'].sum(0) >= 8) & (VB['-'].sum(0) >= 8); f = lambda m: 1e5 * (m & d).sum() / d.sum()
    print(f"\nC. Mistakes most reads share (vote of ALL reads at each position; {d.sum()/1e6:.2f} Mb with 8+ reads per strand), per 100,000 letters: + strand reads {f(wr['+']):.0f}, - strand reads {f(wr['-']):.0f}, wrong on both strands {f(wr['+'] & wr['-']):.0f}, vote of both strands together {f(both):.0f}")
    mot = np.zeros(N, bool)
    for m in re.finditer('(?=CC[AT]GG)', G): mot[max(0, m.start()-3):m.start()+8] = True
    dam = np.zeros(N, bool)
    for m in re.finditer('(?=GATC)', G): dam[max(0, m.start()-3):m.start()+7] = True
    one = (wr['+'] ^ wr['-']) & d; two = wr['+'] & wr['-'] & d; bt = both & d
    for k, z in (('one strand only', one), ('both strands', two), ('left after joint vote', bt)): print(f"  {k:<22} {z.sum():6d} places | near CCWGG (methylated by Dcm) {100*mot[z].mean():.0f}% (genome {100*mot[d].mean():.1f}%), near GATC (Dam) {100*dam[z].mean():.0f}% (genome {100*dam[d].mean():.1f}%), in runs of 4+ {100*(hp[z]>=4).mean():.0f}% (genome {100*(hp[d]>=4).mean():.1f}%)")
