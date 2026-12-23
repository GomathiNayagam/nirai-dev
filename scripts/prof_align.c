/* banded semi-global alignment of partner profile b (m bases) to backbone profile a (n bases): free ends in both. S[i][j] = 2*sum_k pa[i][k]*pb[j][k]... match score = 3*dot - 2 ; gap = -1.5 linear.
   centre[i] = expected j for row i, band +-B. out[i] = partner index aligned to i, -1 = gap (deletion in partner), -2 = outside the alignment. insertions = partner bases between consecutive out values. */
#include <stdlib.h>
#include <string.h>
int prof_align(const float *pa,int n,const float *pb,int m,const int *centre,int B,float gap,int *out){
  int W=2*B+1; unsigned char *mv=calloc((size_t)n*W,1); float *pr=malloc(sizeof(float)*W),*cu=malloc(sizeof(float)*W); const float N=-1e30f;
  float best=N; int bi=-1,bk=-1;
  for(int i=0;i<n;i++){ int c=centre[i], pc=i?centre[i-1]:0;
    for(int k=0;k<W;k++){ int j=c-B+k; float v=N; unsigned char d=0;
      if(j>=0&&j<m){ const float*x=pa+4*i,*y=pb+4*j; float s=3.f*(x[0]*y[0]+x[1]*y[1]+x[2]*y[2]+x[3]*y[3])-2.f;
        float dg=0.f; unsigned char dd=4; if(i>0&&j>0){int q=j-1-(pc-B); if(q>=0&&q<W&&pr[q]>0.f){dg=pr[q];dd=1;}} 
        v=dg+s; d=dd;
        if(i>0){int q=j-(pc-B); if(q>=0&&q<W&&pr[q]>N/2&&pr[q]-gap>v){v=pr[q]-gap;d=2;}}
        if(k>0&&cu[k-1]>N/2&&cu[k-1]-gap>v){v=cu[k-1]-gap;d=3;}
        if(v<0.f){v=0.f;d=0;}
        if(v>best){best=v;bi=i;bk=k;} }
      cu[k]=v; mv[(size_t)i*W+k]=d; }
    float*t=pr;pr=cu;cu=t; }
  for(int i=0;i<n;i++) out[i]=-2;
  int i=bi,k=bk,cnt=0; while(i>=0&&k>=0&&k<W){ int j=centre[i]-B+k; unsigned char d=mv[(size_t)i*W+k]; if(d==0)break;
    if(d==1||d==4){out[i]=j;cnt++; if(d==4)break; int pj=j-1; i--; k=pj-(centre[i]-B);}
    else if(d==2){out[i]=-1; i--; if(i<0)break; k=j-(centre[i]-B);} else k--; }
  free(mv);free(pr);free(cu); return cnt; }
