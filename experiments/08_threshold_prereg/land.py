import numpy as np,pandas as pd
def nk(n,K,seed):
    r=np.random.default_rng(seed);S=((np.arange(2**n)[:,None]>>np.arange(n))&1).astype(np.int8);L=np.zeros(2**n)
    for i in range(n):
        nb=np.r_[i,r.choice(np.delete(np.arange(n),i),K,False)];L+=r.random(2**(K+1))[(S[:,nb]@(2**np.arange(K+1)))]
    L=L.max()-L;return (L-L.min())/n
def real(name,n=15):
    d='data/'  # directory holding the Moulana et al. landscape files
    if name=='ACE2':df=pd.read_csv(d+'cleaned_Kds_RBD_ACE2_low_filter.tsv',sep='\t',usecols=['geno','log10Kd_a'],dtype={'geno':str}).rename(columns={'log10Kd_a':'v'})
    else:df=pd.read_csv(d+'cleaned_Kds_RBD_%s_proper.csv'%name,usecols=['geno','log10Kd'],dtype={'geno':str}).rename(columns={'log10Kd':'v'})
    g=df['geno'].str.zfill(n);idx=np.array([int(x[::-1],2) for x in g]);L=np.full(2**n,np.nan);L[idx]=df['v'].to_numpy(float)
    ok=np.isfinite(L);L[~ok]=np.nanmedian(L);L=L.max()-L;return L-L.min(),int(ok.sum())
