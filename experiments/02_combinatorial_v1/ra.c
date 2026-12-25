// Replicator Annealing on binary problems + baselines. gcc -O3 -march=native -ffast-math ra.c -lm
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#define MX 1024
#define MT 200   /* max n for tree */
typedef uint8_t u8;
static uint64_t S[4];
static inline uint64_t rotl(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static inline uint64_t rnd(){uint64_t r=rotl(S[1]*5,7)*9,t=S[1]<<17;S[2]^=S[0];S[3]^=S[1];S[1]^=S[2];S[0]^=S[3];S[2]^=t;S[3]=rotl(S[3],45);return r;}
static inline double U(){return (rnd()>>11)*0x1.0p-53;}
static inline int RI(int n){return (int)(((unsigned __int128)rnd()*n)>>64);}
static void seed(uint64_t s){for(int i=0;i<4;i++){s+=0x9e3779b97f4a7c15ULL;uint64_t z=s;z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;S[i]=z^(z>>31);}}
static double gauss(){double u=1-U(),v=U();return sqrt(-2*log(u))*cos(2*M_PI*v);}
static double now(){struct timespec t;clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t);return t.tv_sec+1e-9*t.tv_nsec;}

/* ---------- problems (all: loss L>=0, minimise) ---------- */
enum{OM,LO,TRAP,QUAD,SK,NK};
typedef struct{int type,n,K;u8 mask[MX];int perm[MX],inv[MX];
  int m,*ei,*ej;double *ew;u8 *neg;int *st,*nb;double *nw;double *J;double wabs;
  int (*nk)[8];double (*tab)[64];int nAff[MX];int (*aff)[MX];double ref;}Prob;
static void quad_finish(Prob*p){int n=p->n;p->neg=malloc(p->m);for(int e=0;e<p->m;e++)p->neg[e]=p->ew[e]<0;p->st=calloc(n+1,sizeof(int));p->nb=malloc(2*p->m*sizeof(int));p->nw=malloc(2*p->m*sizeof(double));
  int*c=calloc(n+1,sizeof(int));p->wabs=0;for(int e=0;e<p->m;e++){c[p->ei[e]]++;c[p->ej[e]]++;p->wabs+=fabs(p->ew[e]);}
  for(int i=0;i<n;i++)p->st[i+1]=p->st[i]+c[i];memset(c,0,sizeof(int)*n);
  for(int e=0;e<p->m;e++){int a=p->ei[e],b=p->ej[e];p->nb[p->st[a]+c[a]]=b;p->nw[p->st[a]+c[a]++]=p->ew[e];p->nb[p->st[b]+c[b]]=a;p->nw[p->st[b]+c[b]++]=p->ew[e];}free(c);}
static void mk(Prob*p,const char*nm,int n,uint64_t sd){memset(p,0,sizeof *p);seed(sd*7919+13);p->n=n;p->ref=0;
  for(int i=0;i<n;i++)p->mask[i]=rnd()&1;
  for(int i=0;i<n;i++)p->perm[i]=i;for(int i=n-1;i>0;i--){int j=RI(i+1),t=p->perm[i];p->perm[i]=p->perm[j];p->perm[j]=t;}
  for(int i=0;i<n;i++)p->inv[p->perm[i]]=i;
  if(!strcmp(nm,"onemax"))p->type=OM; else if(!strcmp(nm,"leadingones"))p->type=LO; else if(!strcmp(nm,"trap5"))p->type=TRAP;
  else if(!strcmp(nm,"spin2d")){p->type=QUAD;int L=(int)(sqrt(n)+.5);p->m=2*n;p->ei=malloc(p->m*4);p->ej=malloc(p->m*4);p->ew=malloc(p->m*8);int e=0;
    for(int r=0;r<L;r++)for(int c=0;c<L;c++){int i=r*L+c;p->ei[e]=i;p->ej[e]=r*L+(c+1)%L;p->ew[e++]=(rnd()&1)?1:-1;p->ei[e]=i;p->ej[e]=((r+1)%L)*L+c;p->ew[e++]=(rnd()&1)?1:-1;}quad_finish(p);}
  else if(!strcmp(nm,"maxcut")){p->type=QUAD;double pr=n<=30?0.5:10.0/(n-1);int cap=n*n;p->ei=malloc(cap*4);p->ej=malloc(cap*4);p->ew=malloc(cap*8);p->m=0;
    for(int i=0;i<n;i++)for(int j=i+1;j<n;j++)if(U()<pr){p->ei[p->m]=i;p->ej[p->m]=j;p->ew[p->m++]=-1;}quad_finish(p);}
  else if(!strcmp(nm,"sk")){p->type=SK;p->m=n*(n-1)/2;p->ei=malloc(p->m*4);p->ej=malloc(p->m*4);p->ew=malloc(p->m*8);p->J=calloc(n*n,8);int e=0;
    for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){double w=gauss()/sqrt(n);p->ei[e]=i;p->ej[e]=j;p->ew[e++]=w;p->J[i*n+j]=p->J[j*n+i]=w;}quad_finish(p);}
  else if(!strcmp(nm,"nk")){p->type=NK;p->K=4;p->nk=malloc(n*sizeof*p->nk);p->tab=malloc(n*sizeof*p->tab);p->aff=malloc(n*sizeof*p->aff);
    for(int i=0;i<n;i++){p->nk[i][0]=i;for(int k=1;k<=4;k++){int j,ok;do{j=RI(n);ok=1;for(int q=0;q<k;q++)if(p->nk[i][q]==j)ok=0;}while(!ok);p->nk[i][k]=j;}
      for(int t=0;t<32;t++)p->tab[i][t]=U();for(int k=0;k<=4;k++){int j=p->nk[i][k];p->aff[j][p->nAff[j]++]=i;}}}
  else{fprintf(stderr,"bad problem %s\n",nm);exit(1);}
}
static inline double nkloc(const Prob*p,const u8*x,int i){int t=0;for(int k=0;k<5;k++)t|=x[p->nk[i][k]]<<k;return p->tab[i][t];}
static inline double trapv(int u){return u==5?0:1+u;} /* 5-f: f(5)=5,f(u)=4-u */
static double feval(const Prob*p,const u8*x){int n=p->n;double L=0;switch(p->type){
  case OM:{int c=0;for(int i=0;i<n;i++)c+=x[i]^p->mask[i];return c;}
  case LO:{int i=0;while(i<n&&x[p->perm[i]]==p->mask[i])i++;return n-i;}
  case TRAP:for(int b=0;b<n;b+=5){int u=0;for(int k=0;k<5;k++){int l=p->perm[b+k];u+=x[l]^p->mask[l];}L+=trapv(u);}return L;
  case QUAD:{int u=0;for(int e=0;e<p->m;e++)u+=x[p->ei[e]]^x[p->ej[e]]^p->neg[e];return u;} /* +-1 couplings: number of unsatisfied edges */
  case SK:{double s[MX];for(int i=0;i<n;i++)s[i]=2.0*x[i]-1;for(int i=0;i<n;i++){double h=0;const double*J=p->J+i*n;for(int j=0;j<n;j++)h+=J[j]*s[j];L+=h*s[i];}return .5*(p->wabs-.5*L);}
  case NK:for(int i=0;i<n;i++)L+=1-nkloc(p,x,i);return L;}return 0;}

/* ---------- bookkeeping ---------- */
typedef struct{int N;double alpha,c0;int cdec,sched;double rho,b1,tau;int R;int tour,elit;double pc,chi,t0,t1;}Cfg;
typedef struct{double best;long at,ev;int hit;double cpu;}Res;
static const Prob*P;static long EV,BUD,AT;static double BEST;static int HIT;
static inline int upd(double L){EV++;if(L<BEST-1e-9){BEST=L;AT=EV;if(L<=P->ref+1e-6)HIT=1;}return HIT||EV>=BUD;}
static inline int ev(const u8*x,double*L){*L=feval(P,x);return upd(*L);}

/* ---------- RA ---------- */
typedef struct{int n;double mu[MX];/*product*/ int tree;int ord[MT],pa[MT];double pr1[MT][2];/*P(x=1|pa)*/ double pw[MT][MT];/*P(xi=1,xj=1)*/}Mod;
static void mod_uniform(Mod*m,int n,int tree){m->n=n;m->tree=tree;for(int i=0;i<n;i++)m->mu[i]=.5;
  if(tree)for(int i=0;i<n;i++){m->ord[i]=i;m->pa[i]=i?0:-1;m->pr1[i][0]=m->pr1[i][1]=.5;for(int j=0;j<n;j++)m->pw[i][j]=i==j?.5:.25;}}
static inline void sample(const Mod*m,u8*x){int n=m->n;if(!m->tree){for(int i=0;i<n;i++)x[i]=U()<m->mu[i];return;}
  for(int k=0;k<n;k++){int i=m->ord[k];x[i]=U()<(m->pa[i]<0?m->mu[i]:m->pr1[i][x[m->pa[i]]]);}}
static inline double xl(double p,double q){return p>1e-300?p*log(p/q):0;}
/* tree projection of pool with pairwise P11 in m->pw (diag = marginals); then make pw exact pairwise of the new tree */
static void tree_project(Mod*m){int n=m->n;static double mi[MT][MT];
  for(int i=0;i<n;i++)m->mu[i]=m->pw[i][i];
  for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){double a=m->mu[i],b=m->mu[j],p11=m->pw[i][j],p10=a-p11,p01=b-p11,p00=1-a-b+p11;
    double v=0;if(a>1e-12&&a<1-1e-12&&b>1e-12&&b<1-1e-12)v=xl(p11,a*b)+xl(p10,a*(1-b))+xl(p01,(1-a)*b)+xl(p00,(1-a)*(1-b));mi[i][j]=mi[j][i]=v;}
  double key[MT];int par[MT];char in[MT]={0};for(int i=0;i<n;i++)key[i]=-1,par[i]=-1;int cur=0;in[0]=1;m->ord[0]=0;m->pa[0]=-1;
  for(int k=1;k<n;k++){for(int j=0;j<n;j++)if(!in[j]&&mi[cur][j]>key[j]){key[j]=mi[cur][j];par[j]=cur;}
    int b=-1;for(int j=0;j<n;j++)if(!in[j]&&(b<0||key[j]>key[b]))b=j;in[b]=1;m->ord[k]=b;m->pa[b]=par[b];cur=b;}
  static double nw[MT][MT];
  nw[0][0]=m->mu[0];
  for(int k=1;k<n;k++){int i=m->ord[k],q=m->pa[i];double a=m->mu[q],p11=m->pw[i][q];
    double r1=a>1e-12?p11/a:.5,r0=a<1-1e-12?(m->mu[i]-p11)/(1-a):.5;r1=r1<0?0:r1>1?1:r1;r0=r0<0?0:r0>1?1:r0;m->pr1[i][0]=r0;m->pr1[i][1]=r1;
    for(int l=0;l<k;l++){int j=m->ord[l];double pj1q1=nw[j][q],pj1q0=m->mu[j]-pj1q1;if(j==q){pj1q1=m->mu[q];pj1q0=0;}nw[i][j]=nw[j][i]=pj1q1*r1+pj1q0*r0;}
    nw[i][i]=m->mu[i];}
  for(int i=0;i<n;i++)memcpy(m->pw[i],nw[i],n*8);}
/* one inheritance step from weighted sample */
static void inherit(Mod*m,u8*X,const double*w,int N,double alpha,double c){int n=m->n;double A=alpha/(1+c);
  if(!m->tree){static double q[MX];memset(q,0,n*8);for(int k=0;k<N;k++)if(w[k]>1e-14){double wk=w[k];const u8*x=X+k*n;for(int i=0;i<n;i++)q[i]+=wk*x[i];}
    for(int i=0;i<n;i++){m->mu[i]=(1-alpha)*m->mu[i]+A*(q[i]+c*.5);if(m->mu[i]>1)m->mu[i]=1;}return;}
  static double q[MT][MT];for(int i=0;i<n;i++)memset(q[i],0,n*8);double fx[MT];
  for(int k=0;k<N;k++)if(w[k]>1e-14){const u8*x=X+k*n;for(int i=0;i<n;i++)fx[i]=w[k]*x[i];for(int i=0;i<n;i++)if(x[i]){double*r=q[i];for(int j=0;j<n;j++)r[j]+=fx[j];}}
  for(int i=0;i<n;i++)for(int j=0;j<n;j++)m->pw[i][j]=(1-alpha)*m->pw[i][j]+A*(q[i][j]+c*(i==j?.5:.25));
  tree_project(m);}
static double essfrac(const double*L,int N,double lm,double b){double s=0,s2=0;for(int k=0;k<N;k++){double w=exp(-b*(L[k]-lm));s+=w;s2+=w*w;}return s*s/s2/N;}
static double ess_b(const double*L,int N,double lm,double b,double bmax,double rho){ /* largest b>=current with ESS>=rho N, never decrease */
  if(b>=bmax||essfrac(L,N,lm,b)<rho)return b;if(essfrac(L,N,lm,bmax)>=rho)return bmax;double lo=b,hi=bmax;for(int i=0;i<30;i++){double md=.5*(lo+hi);if(essfrac(L,N,lm,md)>=rho)lo=md;else hi=md;}return lo;}
static int cmpd(const void*a,const void*b){double x=*(double*)a,y=*(double*)b;return x<y?-1:x>y;}
static void weights(const double*L,int N,double*w,double b,double lm){double s=0;for(int k=0;k<N;k++)s+=w[k]=exp(-b*(L[k]-lm));for(int k=0;k<N;k++)w[k]/=s;}
static void trunc_w(const double*L,int N,double*w,double tau){static double t[8192];memcpy(t,L,N*8);qsort(t,N,8,cmpd);int mu=(int)(tau*N+.5);if(mu<1)mu=1;double th=t[mu-1];int nl=0,ne=0;for(int k=0;k<N;k++){nl+=L[k]<th;ne+=L[k]==th;}
  for(int k=0;k<N;k++)w[k]=L[k]<th?1.0/mu:L[k]==th?(double)(mu-nl)/ne/mu:0;}
/* mode: 0 replicator, 1 no selection, 2 truncation */
static void run_ra(const Cfg*g,int tree,int mode,double cmul){int n=P->n,N=g->N;static Mod m;u8*X=malloc((size_t)N*n);double*L=malloc(N*8),*w=malloc(N*8);
  for(int r=0;r<g->R;r++){long st=EV,bd=(BUD-EV)/(g->R-r);mod_uniform(&m,n,tree);double b=0,s0=0;
    while(EV-st<bd){for(int k=0;k<N;k++){sample(&m,X+k*n);if(ev(X+k*n,L+k))goto done;}
      double lm=1e300,lM=-1e300,mean=0;for(int k=0;k<N;k++){lm=fmin(lm,L[k]);lM=fmax(lM,L[k]);mean+=L[k]/N;}
      if(s0==0){for(int k=0;k<N;k++)s0+=(L[k]-mean)*(L[k]-mean)/N;s0=sqrt(s0)+1e-9;}
      double pg=(double)(EV-st)/bd;if(pg>1)pg=1;
      double c=cmul*g->c0*(g->cdec?pow(.01,pg):1);
      if(mode==1)for(int k=0;k<N;k++)w[k]=1.0/N;
      else if(mode==2)trunc_w(L,N,w,g->tau);
      else{if(g->sched==0){if(lM>lm+1e-9)b=ess_b(L,N,lm,b,200/s0,g->rho);}else b=.1/s0*pow(g->b1/.1,pg);weights(L,N,w,b,lm);}
      if(mode!=1)inherit(&m,X,w,N,g->alpha,c);
      if(c==0&&lM<=lm+1e-9){int fx=1;for(int i=0;i<n;i++)if(m.mu[i]>1e-3&&m.mu[i]<1-1e-3){fx=0;break;}if(fx)break;} /* population fixed */
    }}
  done:free(X);free(L);free(w);}
/* PBIL/UMDA with 1/n margins */
static void run_pbil(const Cfg*g){int n=P->n,N=g->N;static Mod m;u8*X=malloc((size_t)N*n);double*L=malloc(N*8),*w=malloc(N*8);
  for(int r=0;r<g->R;r++){long st=EV,bd=(BUD-EV)/(g->R-r);mod_uniform(&m,n,0);
    while(EV-st<bd){for(int k=0;k<N;k++){sample(&m,X+k*n);if(ev(X+k*n,L+k))goto done;}
      trunc_w(L,N,w,g->tau);inherit(&m,X,w,N,g->alpha,0);for(int i=0;i<n;i++)m.mu[i]=fmin(1-1.0/n,fmax(1.0/n,m.mu[i]));}}
  done:free(X);free(L);free(w);}
static void run_rs(){u8 x[MX];double L;do for(int i=0;i<P->n;i++)x[i]=rnd()&1;while(!ev(x,&L));}
static void run_ga(const Cfg*g){int n=P->n,N=g->N;u8*X=malloc((size_t)N*n),*Y=malloc((size_t)N*n);double*L=malloc(N*8),*M=malloc(N*8);double lq=log(1-g->chi/n);
  for(int r=0;r<g->R;r++){long st=EV,bd=(BUD-EV)/(g->R-r);for(int k=0;k<N;k++){for(int i=0;i<n;i++)X[k*n+i]=rnd()&1;if(ev(X+k*n,L+k))goto done;}
    while(EV-st<bd){int E=g->elit;/* elites */char used[8192];memset(used,0,N);
      for(int e=0;e<E;e++){int b=-1;for(int k=0;k<N;k++)if(!used[k]&&(b<0||L[k]<L[b]))b=k;used[b]=1;memcpy(Y+e*n,X+b*n,n);M[e]=L[b];}
      for(int k=E;k<N;k++){int a=RI(N),b=RI(N);for(int t=1;t<g->tour;t++){int q=RI(N);if(L[q]<L[a])a=q;q=RI(N);if(L[q]<L[b])b=q;}
        u8*y=Y+k*n,*xa=X+a*n,*xb=X+b*n;if(U()<g->pc){uint64_t z=0;for(int i=0;i<n;i++){if(!(i&63))z=rnd();y[i]=(z&1)?xa[i]:xb[i];z>>=1;}}else memcpy(y,xa,n);
        for(double i=floor(log(1-U())/lq);i<n;i+=1+floor(log(1-U())/lq))y[(int)i]^=1;
        if(ev(y,M+k))goto done;}
      u8*t=X;X=Y;Y=t;double*u=L;L=M;M=u;}}
  done:free(X);free(Y);free(L);free(M);}
static void run_ea(const Cfg*g){int n=P->n;u8 x[MX],y[MX];double Lx,Ly,lq=log(1-g->chi/n);
  for(int r=0;r<g->R;r++){long st=EV,bd=(BUD-EV)/(g->R-r);for(int i=0;i<n;i++)x[i]=rnd()&1;if(ev(x,&Lx))return;
    while(EV-st<bd){memcpy(y,x,n);double i;do i=floor(log(1-U())/lq);while(i>=n);for(;i<n;i+=1+floor(log(1-U())/lq))y[(int)i]^=1;if(ev(y,&Ly))return;if(Ly<=Lx){Lx=Ly;memcpy(x,y,n);}}}}
/* SA with incremental deltas */
typedef struct{u8 x[MX];double h[MX];int u[MX/5+1];double L;}SAst;
static void sa_init(SAst*s){int n=P->n;for(int i=0;i<n;i++)s->x[i]=rnd()&1;s->L=feval(P,s->x);
  if(P->type==QUAD||P->type==SK)for(int i=0;i<n;i++){double h=0;for(int e=P->st[i];e<P->st[i+1];e++)h+=P->nw[e]*(2.0*s->x[P->nb[e]]-1);s->h[i]=h;}
  if(P->type==TRAP)for(int b=0;b<n/5;b++){s->u[b]=0;for(int k=0;k<5;k++){int l=P->perm[5*b+k];s->u[b]+=s->x[l]^P->mask[l];}}}
static inline double sa_delta(SAst*s,int i){switch(P->type){case OM:return (s->x[i]^P->mask[i])?-1:1;
  case LO:{int pos=P->inv[i],lead=P->n-(int)s->L;if(pos>lead)return 0;if(pos<lead)return lead-pos;int k=lead+1;while(k<P->n&&s->x[P->perm[k]]==P->mask[k])k++;return lead-k;}
  case TRAP:{int b=P->inv[i]/5,u=s->u[b];return trapv(u+((s->x[i]^P->mask[i])?-1:1))-trapv(u);}
  case QUAD:case SK:return (2.0*s->x[i]-1)*s->h[i];
  case NK:{double a=0,b=0;for(int k=0;k<P->nAff[i];k++)a+=nkloc(P,s->x,P->aff[i][k]);s->x[i]^=1;for(int k=0;k<P->nAff[i];k++)b+=nkloc(P,s->x,P->aff[i][k]);s->x[i]^=1;return a-b;}}return 0;}
static inline void sa_flip(SAst*s,int i,double d){if(P->type==TRAP)s->u[P->inv[i]/5]+=(s->x[i]^P->mask[i])?-1:1;s->x[i]^=1;s->L+=d;
  if(P->type==QUAD||P->type==SK){double v=2*(2.0*s->x[i]-1);for(int e=P->st[i];e<P->st[i+1];e++)s->h[P->nb[e]]+=v*P->nw[e];}}
static void run_sa(const Cfg*g){int n=P->n;static SAst s;
  for(int r=0;r<g->R;r++){long st=EV,bd=(BUD-EV)/(g->R-r);sa_init(&s);if(upd(s.L))return;
    /* scale: mean nonzero |delta| of initial state; charged as n evaluations */
    double sc=0;int k=0;for(int i=0;i<n;i++){double d=fabs(sa_delta(&s,i));if(d>1e-12)sc+=d,k++;if(upd(1e300))return;}sc=k?sc/k:1;if(P->type==LO)sc=1;
    double T=g->t0*sc,rt=g->t1/g->t0;long nst=EV;double tot=bd-(nst-st);int blk=n;double f=pow(rt,blk/tot);
    for(long q=0;EV-st<bd;q++){if(q%blk==0&&q)T*=f;int i=RI(n);double d=sa_delta(&s,i);double Ln=s.L+d;int ac=d<=0||U()<exp(-d/T);if(ac)sa_flip(&s,i,d);if(upd(Ln))return;}}}

/* ---------- algorithm table ---------- */
static const char*AN[]={"RA-product","RA-tree","RA-prod-noSel","RA-prod-noMut","RA-prod-trunc","RA-tree-noMut","RA-tree-trunc","SA","(1+1)-EA","GA","PBIL/UMDA","Random"};
#define NA 12
static Res run(const Prob*p,int a,const Cfg*g,long bud,uint64_t sd){P=p;EV=0;AT=0;BUD=bud;BEST=1e300;HIT=0;seed(sd*1000003ULL+a*17+5);double t=now();
  switch(a){case 0:run_ra(g,0,0,1);break;case 1:run_ra(g,1,0,1);break;case 2:run_ra(g,0,1,1);break;case 3:run_ra(g,0,0,0);break;case 4:run_ra(g,0,2,1);break;case 5:run_ra(g,1,0,0);break;case 6:run_ra(g,1,2,1);break;
    case 7:run_sa(g);break;case 8:run_ea(g);break;case 9:run_ga(g);break;case 10:run_pbil(g);break;case 11:run_rs();}
  Res r={BEST,AT,EV,HIT,now()-t};return r;}
#define PICK(a) a[RI(sizeof a/sizeof*a)]
static Cfg rcfg(int a,int k,int n){Cfg g;memset(&g,0,sizeof g);int Ns[]={50,100,200,400,800,1600};double al[]={.1,.2,.4,.7,1},cs[]={.001,.003,.01,.03,.1},rh[]={.1,.2,.3,.5,.7},b1[]={5,10,20,50,100},ta[]={.05,.1,.2,.3,.5};int Rs[]={1,1,3};
  g.N=PICK(Ns);g.alpha=PICK(al);g.c0=PICK(cs);g.cdec=RI(2);g.sched=RI(2);g.rho=PICK(rh);g.b1=PICK(b1);g.tau=PICK(ta);g.R=PICK(Rs);
  int tn[]={2,3,5,8},el[]={1,2,5};double pc[]={.5,.7,.9,1};g.tour=PICK(tn);g.elit=PICK(el);g.pc=PICK(pc);g.chi=1;
  if(a==7){double t0[]={.1,.25,.5,1,2},t1[]={.02,.05,.1,.2,.3};int R[]={1,3,10};g.t0=PICK(t0);g.t1=fmin(PICK(t1),g.t0);g.R=PICK(R);}
  if(a==8){double ch[]={.5,1,1.5,2,3};int R[]={1,3,10};g.chi=ch[k%5];g.R=R[(k/5)%3];}
  return g;}
static void pcfg(FILE*f,int a,const Cfg*g){if(a==11||a==2)fprintf(f,"-");else if(a==7)fprintf(f,"t0=%g t1=%g R=%d",g->t0,g->t1,g->R);else if(a==8)fprintf(f,"chi=%g R=%d",g->chi,g->R);else if(a==9)fprintf(f,"N=%d tour=%d pc=%g elit=%d R=%d",g->N,g->tour,g->pc,g->elit,g->R);
  else if(a==10||a==4||a==6){fprintf(f,"N=%d alpha=%g tau=%g R=%d",g->N,g->alpha,g->tau,g->R);if(a!=10)fprintf(f," c0=%g cdec=%d",g->c0,g->cdec);}
  else{fprintf(f,"N=%d alpha=%g ",g->N,g->alpha);if(a==0||a==1)fprintf(f,"c0=%g cdec=%d ",g->c0,g->cdec);if(g->sched)fprintf(f,"geo b1=%g",g->b1);else fprintf(f,"ess rho=%g",g->rho);fprintf(f," R=%d",g->R);}}
/* long-SA reference; returns best, and reports agreement of two independent halves */
static double refine(Prob*p,uint64_t sd,int*agree){Cfg g;memset(&g,0,sizeof g);g.t0=1;g.t1=.08;g.R=8;double b[2];for(int h=0;h<2;h++){double old=p->ref;p->ref=-1e300;b[h]=run(p,7,&g,3000000,sd+h*77777).best;p->ref=old;}*agree=fabs(b[0]-b[1])<1e-6;return fmin(b[0],b[1]);}
static double brute(Prob*p){int n=p->n;u8 x[MX];double b=1e300;for(uint32_t z=0;z<(1u<<(n-1));z++){for(int i=0;i<n;i++)x[i]=z>>i&1;b=fmin(b,feval(p,x));}return b;}
static int SHARED=0; /* 1: RA variants and PBIL get the identical list of (N,alpha,c,R,..) draws, and new test instances */
static int needref(const char*nm){return !strcmp(nm,"spin2d")||!strcmp(nm,"maxcut")||!strcmp(nm,"sk")||!strcmp(nm,"nk");}

/* bench: prob n budget nTuneCfg nTuneInst nInst nSeed algmask */
static void bench(int c,char**v){const char*nm=v[2];int n=atoi(v[3]);long bud=atol(v[4]);int K=atoi(v[5]),TI=atoi(v[6]),NI=atoi(v[7]),NS=atoi(v[8]);unsigned mask=c>9?strtoul(v[9],0,0):0xfff;
  Prob*T=calloc(TI,sizeof*T),*E=calloc(NI,sizeof*E);int ag,agn=0;
  for(int i=0;i<TI;i++){mk(T+i,nm,n,900000+i);if(needref(nm)){T[i].ref=n<=24?brute(T+i):refine(T+i,31+i,&ag);}}
  for(int i=0;i<NI;i++){mk(E+i,nm,n,(SHARED?5000:1000)+i);if(needref(nm)){double r=refine(E+i,57+i,&ag);if(n<=24){double b=brute(E+i);ag=fabs(b-r)<1e-6;r=b;}E[i].ref=r;agn+=ag;}}
  fprintf(stderr,"%s n=%d: reference agreement %d/%d\n",nm,n,needref(nm)?agn:NI,NI);
  for(int a=0;a<NA;a++){if(!(mask>>a&1))continue;Cfg best;memset(&best,0,sizeof best);best.N=1000;best.R=1;double bs=1e300,be=1e300;double t=now();
    if(a!=11&&a!=2)for(int k=0;k<K;k++){seed(4242+k*31+(SHARED?(a<=6||a==10?0:a)*1009+555555:a*1009));Cfg g=rcfg(a,k,n);if(a==8&&k>=15)break;double s=0,e=0;int nt=0;for(int i=0;i<TI;i++)for(int q=0;q<2;q++){Res r=run(T+i,a,&g,bud,500+i*10+q);s+=r.best-T[i].ref;e+=r.hit?r.ev:3*bud;nt++;}
      if(s<bs-1e-9||(s<bs+1e-9&&e<be)){bs=s;be=e;best=g;}}
    double tt=now()-t;t=now();
    for(int i=0;i<NI;i++)for(int q=0;q<NS;q++){Res r=run(E+i,a,&best,bud,70000+i*100+q);printf("%s,%d,%ld,%s,%d,%d,%.6f,%.6f,%d,%ld,%ld,%.6f,",nm,n,bud,AN[a],i,q,r.best,r.best-E[i].ref,r.hit,r.at,r.ev,r.cpu);pcfg(stdout,a,&best);printf("\n");}
    fflush(stdout);fprintf(stderr,"  %-14s tune %.1fs eval %.1fs\n",AN[a],tt,now()-t);}
}

/* ---------- free energy ---------- */
static double lp_mod(const Mod*m,const u8*x){double s=0;for(int k=0;k<m->n;k++){int i=k;double p=(!m->tree||m->pa[i]<0)?m->mu[i]:m->pr1[i][x[m->pa[i]]];s+=log(x[i]?p:1-p);}return s;}
static void fe(){int n=12,Z=1<<n;Prob p;static double L[4096],lp[4096],w[4096],Ls[4096];static u8 X[4096*12],Xs[4096*12];FILE*f=fopen("free_energy.csv","w");fprintf(f,"problem,family,sched,alpha,N,rep,t,b,c,F,dF\n");
  const char*pn[]={"nk","sk"};int Ns[]={0,100,1000};int TT=80;
  printf("problem,family,sched,alpha,N,steps,frac_up,max_up,median_final_F_minus_Lmin,rep_frac_with_any_up\n");
  for(int pi=0;pi<2;pi++){mk(&p,pn[pi],n,77);double lm=1e300;for(int z=0;z<Z;z++){for(int i=0;i<n;i++)X[z*n+i]=z>>i&1;L[z]=feval(&p,X+z*n);lm=fmin(lm,L[z]);}
   double mean=0,sd=0;for(int z=0;z<Z;z++)mean+=L[z]/Z;for(int z=0;z<Z;z++)sd+=(L[z]-mean)*(L[z]-mean)/Z;sd=sqrt(sd);
   for(int tr=0;tr<2;tr++)for(int sc=0;sc<2;sc++)for(int ai=0;ai<2;ai++)for(int ni=0;ni<3;ni++){double alpha=ai?1:.3;int N=Ns[ni],reps=N?50:1;int up=0,stp=0,rup=0;double mxu=-1e300;double fin[50];
    for(int rp=0;rp<reps;rp++){seed(99+rp);static Mod m;mod_uniform(&m,n,tr);double b=.1/sd,Fo=0;int any=0;
     for(int t=0;t<=TT;t++){double pg=(double)t/TT,c=.03*pow(.1,pg);
       for(int z=0;z<Z;z++)lp[z]=lp_mod(&m,X+z*n);
       /* schedule: b_t chosen from current population, then F_{b_t,c_t}(p_t) recorded */
       if(sc)b=.1/sd*pow(300,pg);else if(!N){double lo=b,hi=200/sd;
           #define EF(B) ({double s1=0,s2=0;for(int z=0;z<Z;z++){double pz=exp(lp[z]),e=exp(-(B)*(L[z]-lm));s1+=pz*e;s2+=pz*e*e;}s1*s1/s2;})
           if(EF(lo)>=.5){if(EF(hi)>=.5)b=hi;else{for(int i=0;i<40;i++){double md=.5*(lo+hi);if(EF(md)>=.5)lo=md;else hi=md;}b=lo;}}}
       if(N){double l2=1e300;for(int k=0;k<N;k++){sample(&m,Xs+k*n);int z=0;for(int i=0;i<n;i++)z|=Xs[k*n+i]<<i;Ls[k]=L[z];l2=fmin(l2,Ls[k]);}
         if(!sc){double l3=-1e300;for(int k=0;k<N;k++)l3=fmax(l3,Ls[k]);if(l3>l2+1e-9)b=ess_b(Ls,N,l2,b,200/sd,.5);}weights(Ls,N,w,b,l2);}
       double Zb=0,kl=0;for(int z=0;z<Z;z++){Zb+=exp(lp[z]-b*(L[z]-lm));kl+=(-n*M_LN2-lp[z])/Z;}
       double F=lm-log(Zb)/b+c/b*kl;double d=t?F-Fo:0;
       if(t){stp++;if(d>1e-10){up++;any=1;}if(d>mxu)mxu=d;}Fo=F;
       if(rp<5)fprintf(f,"%s,%s,%s,%g,%d,%d,%d,%.6g,%.6g,%.12g,%.6g\n",pn[pi],tr?"tree":"product",sc?"geo":"ess",alpha,N,rp,t,b,c,F,d);
       if(!N){double s=0;for(int z=0;z<Z;z++)s+=w[z]=exp(lp[z]-b*(L[z]-lm));for(int z=0;z<Z;z++)w[z]/=s;}
       inherit(&m,N?Xs:X,w,N?N:Z,alpha,c);}
     fin[rp]=Fo-lm;rup+=any;}
    qsort(fin,reps,8,cmpd);printf("%s,%s,%s,%g,%s,%d,%.4f,%.3e,%.4f,%.2f\n",pn[pi],tr?"tree":"product",sc?"geo":"ess",alpha,N?(N==100?"100":"1000"):"inf",stp,(double)up/stp,mxu,fin[reps/2],(double)rup/reps);}}
  fclose(f);}
/* self-test: SA incremental loss vs full evaluation, loss>=0, masks give optimum */
static void selftest(){const char*nm[]={"onemax","leadingones","trap5","spin2d","maxcut","sk","nk"};int ns[]={50,50,50,100,60,64,50};for(int q=0;q<7;q++){Prob p;mk(&p,nm[q],ns[q],5);P=&p;SAst s;seed(3);sa_init(&s);double e=0,mn=1e300;for(int t=0;t<20000;t++){int i=RI(p.n);double d=sa_delta(&s,i);sa_flip(&s,i,d);double L=feval(&p,s.x);e=fmax(e,fabs(L-s.L));mn=fmin(mn,L);}
    u8 o[MX];for(int i=0;i<p.n;i++)o[i]=p.type==LO?0:!p.mask[i];if(p.type==LO)for(int i=0;i<p.n;i++)o[p.perm[i]]=p.mask[i];if(p.type==OM)for(int i=0;i<p.n;i++)o[i]=p.mask[i];
    printf("%s: max|incremental-full|=%.2e minL=%.3f planted-opt loss=%.3f\n",nm[q],e,mn,feval(&p,o));}
  /* tree: exact pairwise vs sampled */
  static Mod m;seed(8);int n=12;mod_uniform(&m,n,1);static u8 X[2000*12];double w[2000];for(int k=0;k<2000;k++){w[k]=1/2000.;X[k*n]=rnd()&1;for(int i=1;i<n;i++)X[k*n+i]=X[k*n+RI(i>2?2:i)]^(U()<.15);}inherit(&m,X,w,2000,1,.01);
  double tot=0,ep=0;static double pw[12][12];for(int z=0;z<4096;z++){u8 x[12];for(int i=0;i<n;i++)x[i]=z>>i&1;double pr=exp(lp_mod(&m,x));tot+=pr;for(int i=0;i<n;i++)for(int j=0;j<n;j++)pw[i][j]+=pr*x[i]*x[j];}for(int i=0;i<n;i++)for(int j=0;j<n;j++)ep=fmax(ep,fabs(pw[i][j]-m.pw[i][j]));printf("tree: total prob %.12f, max pairwise error %.2e\n",tot,ep);}
int main(int c,char**v){SHARED=getenv("SHARED")!=NULL;if(c>1&&!strcmp(v[1],"bench"))bench(c,v);else if(c>1&&!strcmp(v[1],"fe"))fe();else selftest();return 0;}
