"""Genes of the true genome (prodigal, complete, >= 150 bases) looked up in each assembly: found = >= 90% identity over >= 90% of the length; reading frame intact = whole gene aligned, translates to one open protein of the same length +-5% with no early stop."""
import subprocess,re,collections
sh=lambda c: subprocess.run(c,shell=True,capture_output=True,text=True).stdout
sh('prodigal -c -i truth.fa -d truth_genes.fna -a truth_prot.faa -f gff -o truth.gff')
B='TCAG'; AA='FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG'; C={a+b+c:AA[16*i+4*j+k] for i,a in enumerate(B) for j,b in enumerate(B) for k,c in enumerate(B)}
rc=lambda s: s[::-1].translate(str.maketrans('ACGT','TGCA'))
def fa(p):
    d={};n=None
    for l in open(p):
        if l[0]=='>': n=l[1:].split()[0]; d[n]=[]
        else: d[n].append(l.strip().upper())
    return {k:''.join(v) for k,v in d.items()}
G={k:v for k,v in fa('truth_genes.fna').items() if len(v)>=150}; print(len(G),'genes in the true genome')
for t in ('truth','fast','fast_polished','fast_merge','fast_merge_polished','hac','hac_merge'):
    S=fa(t+'.fa'); best={}
    for l in sh(f'taskset -c 24-27 minimap2 -c --eqx -x asm20 --secondary=yes -N 5 -k13 -w5 -t 4 {t}.fa truth_genes.fna').splitlines():
        c=l.split('\t')
        if c[0] not in G: continue
        cov=(int(c[3])-int(c[2]))/int(c[1]); idn=int(c[9])/int(c[10])
        if c[0] not in best or cov*idn>best[c[0]][0]: best[c[0]]=(cov*idn,cov,idn,c)
    found=intact=exact=0
    for g,(_,cov,idn,c) in best.items():
        if cov>=.9 and idn>=.9: found+=1
        if cov<.9: continue
        q0,q1,L=int(c[2]),int(c[3]),int(c[1]); a,b=int(c[7]),int(c[8]); s=S[c[5]]
        if c[4]=='+': x=s[max(0,a-q0):b+(L-q1)]
        else: x=rc(s[max(0,a-(L-q1)):b+q0])
        p=''.join(C.get(x[i:i+3],'X') for i in range(0,len(x)-2,3)); r=''.join(C.get(G[g][i:i+3],'X') for i in range(0,L-2,3)); st=p.find('*'); n=st if st>=0 else len(p)
        if len(x)%3==0 and st>=0 and abs(n-(len(r)-1))<=.05*len(r): intact+=1
        exact+= x==G[g]
    print(f'{t:<22} found {found} ({100*found/len(G):.1f}%) | reading frame intact {intact} ({100*intact/len(G):.1f}%) | letter-perfect {exact} ({100*exact/len(G):.1f}%)',flush=True)
