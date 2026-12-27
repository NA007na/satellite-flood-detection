// rate-1/2 IRA LDPC, n=1152,k=576; normalised min-sum; AWGN PER vs Es/N0, QPSK & Gray 16QAM, real encoding
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdint.h>
#define K 576
#define M 576
#define N (K+M)
static uint64_t s[2]={1234567,987654321};
static uint64_t nx(){uint64_t a=s[0],b=s[1];s[0]=b;a^=a<<23;s[1]=a^b^(a>>17)^(b>>26);return s[1]+b;}
static double U(){return ((nx()>>11)+0.5)/9007199254740992.0;}
static float G(){return sqrt(-2*log(U()))*cos(6.283185307179586*U());}
#define DC 16
int cdeg[M],cv[M][DC];
static int shares(int c1,int c2){int n=0;for(int i=0;i<cdeg[c1];i++)for(int j=0;j<cdeg[c2];j++)n+=cv[c1][i]==cv[c2][j];return n;}
static void build(){ // info: 1/8 of columns degree 8, rest degree 3; parity: accumulator
  for(int i=0;i<M;i++){cdeg[i]=0;cv[i][cdeg[i]++]=K+i;if(i)cv[i][cdeg[i]++]=K+i-1;}
  for(int v=0;v<K;v++){int d=v<K/8?8:3,ch[8];
    for(int j=0;j<d;j++){int best=-1,bd=99,tries=0;
      for(int t=0;t<4000&&tries<60;t++){int c=nx()%M,ok=1;if(cdeg[c]>=DC)continue;
        for(int q=0;q<j&&ok;q++)if(ch[q]==c||shares(ch[q],c)>0)ok=0; // ch already contains v only after insertion
        if(!ok)continue;tries++;if(cdeg[c]<bd){bd=cdeg[c];best=c;}}
      if(best<0){do best=nx()%M;while(cdeg[best]>=DC);}
      ch[j]=best;}
    for(int j=0;j<d;j++)cv[ch[j]][cdeg[ch[j]]++]=v;}
}
static int decode(float*L,uint8_t*x){static float R[M][DC],Q[N];memset(R,0,sizeof R);memcpy(Q,L,sizeof Q);
  for(int it=0;it<50;it++){
    for(int c=0;c<M;c++){float t[DC],m1=1e9,m2=1e9;int a=0,sg=0,d=cdeg[c];
      for(int i=0;i<d;i++){t[i]=Q[cv[c][i]]-R[c][i];float z=fabsf(t[i]);if(z<m1){m2=m1;m1=z;a=i;}else if(z<m2)m2=z;sg^=t[i]<0;}
      for(int i=0;i<d;i++){float r=.8f*(i==a?m2:m1);if(sg^(t[i]<0))r=-r;R[c][i]=r;Q[cv[c][i]]=t[i]+r;}}
    int bad=0;for(int c=0;c<M&&!bad;c++){int p=0;for(int i=0;i<cdeg[c];i++)p^=Q[cv[c][i]]<0;bad=p;}
    if(!bad)break;}
  for(int i=0;i<N;i++)x[i]=Q[i]<0;return 0;}
int main(){build();
  static uint8_t u[N],x[N];static float L[N];int perm[N];for(int i=0;i<N;i++)perm[i]=i;for(int i=N-1;i;i--){int j=nx()%(i+1),t=perm[i];perm[i]=perm[j];perm[j]=t;}
  float a=1/sqrt(10.),lv[4]={a,3*a,-a,-3*a}; // b0 sign,b1 outer
  for(int q=0;q<2;q++){for(double e=q?4:-1;e<(q?13:8);e+=.25){double n0=pow(10,-e/10),sd=sqrt(n0/2);int F=0,T=0;
     while(T<20000&&F<100){
       for(int i=0;i<K;i++)u[i]=nx()>>63;int p=0;
       for(int c=0;c<M;c++){int z=p;for(int i=0;i<cdeg[c];i++)if(cv[c][i]<K)z^=u[cv[c][i]];u[K+c]=p=z;}
       if(!q)for(int i=0;i<N;i++){float s_=u[i]?-M_SQRT1_2:M_SQRT1_2;L[i]=4*M_SQRT1_2*(s_+sd*G())/n0;}
       else for(int i=0;i<N;i+=2){int A=perm[i],B=perm[i+1];float y=lv[u[A]*2+u[B]]+sd*G();float d[4];for(int k=0;k<4;k++)d[k]=-(y-lv[k])*(y-lv[k])/n0;
          #define LS(p,q) (fmaxf(p,q)+log1pf(expf(-fabsf((p)-(q)))))
          L[A]=LS(d[0],d[1])-LS(d[2],d[3]);L[B]=LS(d[0],d[2])-LS(d[1],d[3]);}
       decode(L,x);F+=memcmp(x,u,K)!=0;T++;}
     printf("%s,%.2f,%d,%d,%.6f\n",q?"16QAM":"QPSK",e,F,T,(double)F/T);fflush(stdout);if(F==0)break;}}
}
