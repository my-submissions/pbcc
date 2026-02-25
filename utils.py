import numpy as np
from scipy.special import logsumexp, loggamma, digamma, softmax

def argmax_with_ties(counts):
    return np.random.permutation(np.where(counts==counts.max())[0])[0]

def onehot(a,k):
    b = np.zeros((a.size, k))
    b[np.arange(a.size), a] = 1
    return b

def ECE(est,t,nbins):
    
    conf = np.max(est,-1)
    
    bin_edges = np.linspace(0,1,nbins+1)
    bin_centers = .5*(bin_edges[:-1]+bin_edges[1:])
    acc = np.zeros(nbins)
    npts = np.zeros(nbins)
    for i in np.arange(nbins):
        if i==0:
            idx = np.logical_and(conf>=bin_edges[i],conf <= bin_edges[i+1])
        else:
            idx = np.logical_and(conf>bin_edges[i],conf <= bin_edges[i+1])
        if idx.sum()>0:
            acc[i] = (est[idx].argmax(-1)==t[idx]).mean()
        npts[i] = idx.sum()
    return (npts/npts.sum()*np.abs(bin_centers-acc)).sum()

def brier(est,t,L):
    return ((est-onehot(t,L))**2).mean()

def acc(est,t):
    return (np.argmax(est,-1)==t).mean()

def pi_logp(x,counts,logA,Mk,ll,alpha):
    
    logA_ = logA.copy()
    logA_[ll] = x
    
    return -counts.sum(-1)*logsumexp(1/Mk*logA_,-1) +\
        counts[ll]/Mk*logA_[ll] + (alpha-1)*logA_[ll] - np.exp(logA_[ll])

def remap_clusters(z):
    
    clusters = np.unique(z)
    Knew = np.unique(z).size
    znew = np.zeros(z.size).astype(int)
    
    for k in np.arange(Knew):
        znew[z==clusters[k]] = k
    return znew,Knew

def mh(f,x0=0,var0=1,nsamps=1000,lr=.01):
    
    x = x0
    var = var0
    prop = x+np.random.randn()*np.sqrt(var)
    logpacc = f(prop)-f(x)
    if np.log(np.random.rand())<logpacc:
        x = prop
        acc_prob = 1
    else:
        acc_prob = 0
    
    for i in np.arange(2,nsamps+1):
        
        prop = x+np.random.randn()*np.sqrt(var)
        logpacc = f(prop)-f(x)
        if np.log(np.random.rand())<logpacc:
            x = prop
            acc_prob = 1/i*((i-1)*acc_prob+1)
        else:
            acc_prob = (i-1)/i*acc_prob
            
        if acc_prob>.5:
            var *=(1+lr)
        else:
            var /=(1+lr)
            
    return x,var,acc_prob