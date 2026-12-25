#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdint.h>
static uint64_t s;static double U(){s^=s<<13;s^=s>>7;s^=s<<17;return (s>>11)*(1.0/9007199254740992.0);}
static double G(){double u=U()+1e-300;return sqrt(-2*log(u))*cos(6.283185307179586*U());}
static void seed(uint64_t k){s=88172645463325252ULL^(k*0x9E3779B97F4A7C15ULL);if(!s)s=1;for(int i=0;i<30;i++)U();}
#define M 130
#define NM 4000
static int n,ea[M],eb[M],kind;static double tb[M][2][2];
static double E(const char*x){double r=0;for(int e=0;e<n-1;e++)r+=tb[e][(int)x[ea[e]]][(int)x[eb[e]]];return r;}
// hidden shuffled tree. kind0: random table; loss shifted so optimum = 0 by DP
static void inst(){int p[M];for(int i=0;i<n;i++)p[i]=i;for(int i=n-1;i>0;i--){int j=U()*(i+1),t=p[i];p[i]=p[j];p[j]=t;}
 for(int i=1;i<n;i++){int par=kind==1?i-1:(int)(U()*i);ea[i-1]=p[par];eb[i-1]=p[i];
  if(kind==1){double J=.2+.8*U();int a=U()<.5;for(int u=0;u<2;u++)for(int v=0;v<2;v++)tb[i-1][u][v]=((u^v)==a)?0:J;}
  else for(int u=0;u<2;u++)for(int v=0;v<2;v++)tb[i-1][u][v]=G();}
 double m[M][2];memset(m,0,sizeof m);for(int e=n-2;e>=0;e--)for(int u=0;u<2;u++){double a=tb[e][u][0]+m[eb[e]][0],b=tb[e][u][1]+m[eb[e]][1];m[ea[e]][u]+=a<b?a:b;}
 int r=ea[0];double o=m[r][0]<m[r][1]?m[r][0]:m[r][1];for(int u=0;u<2;u++)for(int v=0;v<2;v++)tb[0][u][v]-=o;}
// RA; tree=1 Chow-Liu, 0 product. returns evals to optimum or -1
static char X[NM][M];
static long ra(int N,double rho,double c,int tree,long B){static double P[M][M],m[M];static double L[NM],w[NM];int ord[M],par[M];double ct[M][2],root=.5;long ev=0;double b=0;
 for(int i=0;i<n;i++){ord[i]=i;par[i]=-1;ct[i][0]=ct[i][1]=.5;}
 while(ev+N<=B){double mn=1e300;for(int k=0;k<N;k++){for(int q=0;q<n;q++){int i=ord[q];double pr=par[i]<0?ct[i][0]:ct[i][(int)X[k][par[i]]];X[k][i]=U()<pr;}L[k]=E(X[k]);if(L[k]<1e-9)return ev+k+1;if(L[k]<mn)mn=L[k];}
  ev+=N;double lo=0,hi=1e4;for(int it=0;it<50;it++){double md=(lo+hi)/2,S=0,Q=0;for(int k=0;k<N;k++){double z=exp(-md*(L[k]-mn));S+=z;Q+=z*z;}if(S*S/Q>rho*N)lo=md;else hi=md;}
  b=lo;double S=0;for(int k=0;k<N;k++){w[k]=exp(-b*(L[k]-mn));S+=w[k];}
  memset(m,0,sizeof m);for(int i=0;i<n;i++)memset(P[i],0,sizeof(double)*n);
  for(int k=0;k<N;k++){double z=w[k]/S;int id[M],q=0;for(int i=0;i<n;i++)if(X[k][i]){id[q++]=i;m[i]+=z;}if(tree)for(int a=0;a<q;a++)for(int d=a+1;d<q;d++)P[id[a]][id[d]]+=z;}
  for(int i=0;i<n;i++)m[i]=(m[i]+c*.5)/(1+c);
  if(!tree){for(int i=0;i<n;i++)ct[i][0]=m[i];continue;}
  for(int i=0;i<n;i++)for(int j=i+1;j<n;j++)P[i][j]=P[j][i]=(P[i][j]+c*.25)/(1+c);
  double bst[M];int fr[M],in[M]={0};for(int i=0;i<n;i++)bst[i]=-1,fr[i]=-1;int cur=(int)(U()*n);
  for(int q=0;q<n;q++){in[cur]=1;ord[q]=cur;par[cur]=fr[cur];if(fr[cur]<0)ct[cur][0]=m[cur];else{int p=fr[cur];ct[cur][1]=P[p][cur]/m[p];ct[cur][0]=(m[cur]-P[p][cur])/(1-m[p]);}
   for(int j=0;j<n;j++)if(!in[j]){double a=P[cur][j],b1=m[cur]-a,c1=m[j]-a,d=1-m[cur]-m[j]+a,I=0;
    if(a>1e-15)I+=a*log(a/(m[cur]*m[j]));if(b1>1e-15)I+=b1*log(b1/(m[cur]*(1-m[j])));if(c1>1e-15)I+=c1*log(c1/((1-m[cur])*m[j]));if(d>1e-15)I+=d*log(d/((1-m[cur])*(1-m[j])));if(I>bst[j])bst[j]=I,fr[j]=cur;}
   int nx=-1;for(int j=0;j<n;j++)if(!in[j]&&(nx<0||bst[j]>bst[nx]))nx=j;cur=nx;}
 }return -1;}
static long sa(double T0,double T1,long len,long B){char x[M];int adj[M][M],dg[M];memset(dg,0,sizeof dg);for(int e=0;e<n-1;e++){adj[ea[e]][dg[ea[e]]++]=e;adj[eb[e]][dg[eb[e]]++]=e;}
 long ev=0;while(ev<B){for(int i=0;i<n;i++)x[i]=U()<.5;double L=E(x);ev++;double g=pow(T1/T0,1./len),T=T0;for(long t=0;t<len&&ev<B;t++,T*=g){int i=U()*n;double d=0;for(int q=0;q<dg[i];q++){int e=adj[i][q],u=x[ea[e]],v=x[eb[e]];d-=tb[e][u][v];if(ea[e]==i)u^=1;else v^=1;d+=tb[e][u][v];}ev++;if(d<=0||U()<exp(-d/T)){x[i]^=1;L+=d;if(L<1e-9&&E(x)<1e-9)return ev;}}}return -1;}
static int cmp(const void*a,const void*b){long x=*(long*)a,y=*(long*)b;return (x>y)-(x<y);}
int main(){long B=400000;int I=30;int ns[]={16,32,64,128};
 for(kind=0;kind<2;kind++)for(int a=0;a<4;a++){n=ns[a];
  // tune on 10 tuning instances: each 12 configs, by success then mean evals
  int Ns[]={250,500,1000,2000};double rs[]={.1,.25,.5};double cs=1e-3;
  for(int alg=0;alg<3;alg++){double best=1e300;int bc=0;for(int cf=0;cf<12;cf++){double sc=0;for(int k=0;k<10;k++){seed(1000+k+100*a+10000*kind);inst();seed(77+k*13+cf);long r;
     if(alg<2)r=ra(Ns[cf%4],rs[cf/4],cs,alg==0,B);else{long ls[]={30L*n,300L*n,3000L*n,B};double t0[]={.5,1,3};r=sa(t0[cf/4],.03,ls[cf%4],B);}
     sc+=r<0?10.*B:r;}if(sc<best)best=sc,bc=cf;}
   long v[100];int ok=0;for(int k=0;k<I;k++){seed(500000+k+100*a+10000*kind);inst();seed(9+k*17);long r;if(alg<2)r=ra(Ns[bc%4],rs[bc/4],cs,alg==0,B);else{long ls[]={30L*n,300L*n,3000L*n,B};double t0[]={.5,1,3};r=sa(t0[bc/4],.03,ls[bc%4],B);}v[k]=r<0?10*B:r;ok+=r>0;}
   qsort(v,I,sizeof(long),cmp);printf("%s n=%d %s success %d/%d median evals %ld (IQR %ld-%ld) cfg %d\n",kind?"chain":"randtree",n,alg==0?"RA-tree":alg==1?"RA-product":"SA",ok,I,v[I/2],v[I/4],v[3*I/4],bc);fflush(stdout);}}}
