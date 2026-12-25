import os, sys, re
s = open('merge_both_strands_strep.py').read(); a = s.index("for t, x in (("); b = s.index("L = open(R + 'strepmix/bench"); T = [0, .8, .7, .65, .6]
s = s[:a] + '''import nirai.merge as M
for v in %r:
    M.MAX_DIV = v; f0 = M.letter_partners; M.letter_partners = lambda *x, _f=f0, _v=v, **k: _f(*x, **{**k, 'max_div': _v}); q = f'sw_{v}.fa'; r = M.merge_file(None, 'strep.bam', q, threads=12); M.letter_partners = f0; print(v, r, flush=True); A[f'cut {v}'] = fa(q)
''' % (T,) + s[b:]
exec(s)
