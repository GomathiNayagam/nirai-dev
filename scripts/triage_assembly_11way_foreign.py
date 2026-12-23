import subprocess,collections,glob
sh=lambda c: subprocess.run(c,shell=True,capture_output=True,text=True).stdout
REF='../kpc2_truth/KPC2__202310/reference.fna'
S=[f for f in glob.glob('../mockmix/saur_asm/**/*',recursive=True) if f.endswith(('.fna','.fa','.fasta'))][0]; print('S. aureus genome',S)
def aln(ref,q):
    a=collections.Counter();m=b=0
    for l in sh(f'minimap2 -cx asm20 --secondary=no -t 8 {ref} {q}').splitlines():
        c=l.split('\t');a[c[0]]+=int(c[3])-int(c[2]);m+=int(c[9]);b+=int(c[10])
    return a,(100*m/b if b else 0)
for p in ('','meta_'):
  for t in ('all','triage_D5','random1_D5','random2_D5','random3_D5','first-come_D5','triage_D3','random1_D3','random2_D3','random3_D3','first-come_D3'):
    d=p+t
    try: s=open(d+'/assembly.fasta').read()
    except FileNotFoundError: continue
    s={x.split('\n')[0].split()[0]:''.join(x.split('\n')[1:]) for x in s.split('>')[1:]}
    a,_=aln(REF,d+'/assembly.fasta'); ex={k:v for k,v in s.items() if a[k]<.5*len(v)}
    if not ex: print(f'{d:<22} foreign   0 contigs'); continue
    open('tmp_ex.fa','w').write(''.join(f'>{k}\n{v}\n' for k,v in ex.items())); b,i=aln(S,'tmp_ex.fa')
    sa=[k for k in ex if b[k]>=.5*len(ex[k])]
    print(f'{d:<22} foreign {len(ex):3d} contigs {sum(map(len,ex.values()))/1e6:5.2f} Mb | S. aureus {len(sa):3d} contigs {sum(len(ex[k]) for k in sa)/1e6:5.2f} Mb, identity {i:.2f}% | other lengths {sorted((len(v) for k,v in ex.items() if k not in sa),reverse=True)[:6]}')
