import os, sys; sys.path.insert(0, os.path.expanduser('~/thusumbu_repo/scripts')); import var_eval_lib as V
t = sys.argv[1]; d = os.path.abspath('v_' + t); r = V.score(t + '.fastq', d, threads=6)
for f in ('pu.bcf', 'a.bam', 'a.bam.bai'): os.path.exists(d + '/' + f) and os.remove(d + '/' + f)
print(f"{t:<16} {r['mean_depth']:5.1f}x | SNP P {r['SNP']['P']:6.2f} R {r['SNP']['R']:6.2f} F1 {r['SNP']['F1']:6.2f} | indel P {r['indel']['P']:6.2f} R {r['indel']['R']:6.2f} F1 {r['indel']['F1']:6.2f}", flush=True)
