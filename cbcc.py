import argparse

import numpy as np
from scipy.special import softmax, logsumexp
from utils import *

def maxone(arr):
    p = arr.size
    return np.concatenate([arr[None,:],np.ones((1,p))]).max(0)

def cbcc(argparser):
    
    args = argparser.parse_args()
    dataset = args.dataset
    seed = args.seed
    niters = args.niters
    
    data_ = np.loadtxt('datasets/' + dataset + '/label.csv',skiprows=1,delimiter=',').astype(int)
    n_idx = np.loadtxt('datasets/' + dataset + '/truth.csv',skiprows=1,delimiter=',').astype(int)[:,0]
    truth = np.loadtxt('datasets/' + dataset + '/truth.csv',skiprows=1,delimiter=',').astype(int)[:,1]

    data = np.zeros((0,3)).astype(int)
    for n in np.arange(n_idx.size):
        foo = data_[data_[:,0]==n_idx[n]]
        foo[:,0] = n
        data = np.concatenate([data,foo])

    M = data[:,1].max()+1
    N = data[:,0].max()+1
    L = data[:,-1].max()+1

    rated_idx = [np.array(data[data[:,1]==m][:,0]) for m in np.arange(M)]
    labels = [np.array(data[data[:,1]==m][:,-1]) for m in np.arange(M)]

    rater_idx = [np.array(data[data[:,0]==n][:,1]) for n in np.arange(N)]
    item_labels = [np.array(data[data[:,0]==n][:,-1]) for n in np.arange(N)]
    
    np.random.seed(seed)

    ts = np.zeros((niters,N,L))

    t = np.array([argmax_with_ties(np.bincount(data[data[:,0]==i][:,-1],minlength=L)) for i in np.arange(N)])
    print('MV acc {}'.format((t==truth).mean()))


    beta = 3.*np.ones(L)
    eta = .7*np.eye(L)+.3*(1-np.eye(L))
    alpha = 1
    epsilon = 1
    mu = 1*np.ones(L)

    
    c = np.zeros(M).astype(int)
    K = 1
    
    for it in np.arange(1,niters):
    
        counts_nmklll = np.zeros((N,M,K,L,L))
        for m in np.arange(M):
            k=c[m]
            for i in np.arange(rated_idx[m].size):
                n = rated_idx[m][i]
                l = t[n]
                counts_nmklll[n,m,k,l,labels[m][i]] += 1
    
        counts_mlll = counts_nmklll.sum((0,2))
        counts_ml = counts_nmklll.sum((0,2,-1))
        
        counts_mklll = counts_nmklll.sum(0)
        counts_klll = counts_mklll.sum(0)
        counts_mkl = counts_mklll.sum(-1)
        counts_kl = counts_mkl.sum(0)
        counts_l = counts_kl.sum(0)
        counts_k = counts_kl.sum(-1)
        counts_mk = counts_mkl.sum(-1)
        
        for m in np.arange(M):
            if np.bincount(c)[c[m]]==1:
                c[c>c[m]] -= 1

                counts_nmklll = np.concatenate([counts_nmklll[:,:,:c[m]],counts_nmklll[:,:,c[m]+1:]],2)
                K -= 1
                

                counts_mlll = counts_nmklll.sum((0,2))
                counts_ml = counts_nmklll.sum((0,2,-1))
                counts_mklll = counts_nmklll.sum(0)
                counts_klll = counts_mklll.sum(0)
                counts_mkl = counts_mklll.sum(-1)
                counts_kl = counts_mkl.sum(0)
                counts_l = counts_kl.sum(0)
                counts_k = counts_kl.sum(-1)
                counts_mk = counts_mkl.sum(-1)

            #they've already been deleted
            counts_kl_minusm = counts_kl# - counts_mkl[m]
            counts_k_minusm = counts_k# - counts_mk[m]
            counts_klll_minusm = counts_klll# - counts_mklll[m]
            
            logp_qm_k = np.log(maxone(counts_k_minusm))+(loggamma(counts_kl_minusm+beta[None,:])-(loggamma(counts_kl_minusm+counts_ml[m][None,:]+beta[None,:]))).sum(-1)+\
            (loggamma(counts_klll_minusm+counts_mlll[m][None,:,:]+beta[None,:,None]*eta[None,:,:])-\
             loggamma(counts_klll_minusm+beta[None,:,None]*eta[None,:,:])).sum((1,2))

            logp_qm_new = np.log(alpha)+(loggamma(beta)-loggamma(counts_ml[m]+beta)).sum()+\
            (loggamma(counts_mlll[m]+beta[:,None]*eta)-loggamma(beta[:,None]*eta)).sum()

            idx = np.where(np.random.multinomial(1,
                                softmax(np.concatenate([logp_qm_k,np.array([logp_qm_new])]))))[0][0]

            if idx==logp_qm_k.size:
                K += 1
                
                counts_nmklll[n,m,c[m],l,labels[m]]=0
                counts_nmklll = np.concatenate([counts_nmklll,np.zeros((N,M,1,L,L))],2)

                k=idx
                for i in np.arange(rated_idx[m].size):
                    n = rated_idx[m][i]
                    l = t[n]
                    counts_nmklll[n,m,k,l,labels[m][i]] += 1
            c[m]=idx
            
            counts_mlll = counts_nmklll.sum((0,2))
            counts_ml = counts_nmklll.sum((0,2,-1))
            counts_mklll = counts_nmklll.sum(0)
            counts_klll = counts_mklll.sum(0)
            counts_mkl = counts_mklll.sum(-1)
            counts_kl = counts_mkl.sum(0)
            counts_l = counts_kl.sum(0)
            counts_mk = counts_mkl.sum(-1)
            counts_k = counts_mk.sum(0)
        
        counts_nklll = counts_nmklll.sum(1)
        counts_nkll = counts_nklll.sum(-2)
        counts_nk = counts_nkll.sum(-1)
        counts_nl = counts_nklll.sum((1,3))
        counts_nkl = counts_nklll.sum(-1)
        counts_klll = counts_nklll.sum(0)
            
    
        for n in np.arange(N):
    
            counts_l_minusn = counts_l-counts_nl[n]
            counts_kl_minusn = counts_kl - counts_nkl[n]
            counts_klll_minusn = counts_klll - counts_nklll[n]
    
            logp_zn_l = np.log(counts_l_minusn + epsilon*mu) +\
            (loggamma(counts_kl_minusn+beta[None,:])-loggamma(counts_kl_minusn+counts_nk[n][:,None]+beta[None,:]) +\
            (loggamma(counts_klll_minusn+counts_nkll[n][:,None,:]+beta[None,None,:]*eta[None,:,:])-\
                loggamma(counts_klll_minusn+beta[None,None,:]*eta[None,:,:])).sum(-1)).sum(0)
    
            idx = np.where(np.random.multinomial(1,softmax(logp_zn_l)))[0][0]
    
            if idx != t[n]:
                t[n] = idx
                counts_nmklll = np.zeros((N,M,K,L,L))
                for m in np.arange(M):
                    k=c[m]
                    for i in np.arange(rated_idx[m].size):
                        n = rated_idx[m][i]
                        l = t[n]
                        counts_nmklll[n,m,k,l,labels[m][i]] += 1
        
                counts_mlll = counts_nmklll.sum((0,2))
                counts_ml = counts_nmklll.sum((0,2,-1))
    
                #speed up
                counts_mklll = counts_nmklll.sum(0)
                counts_nklll = counts_nmklll.sum(1)
                counts_nkl = counts_nklll.sum(-1)
                counts_klll = counts_mklll.sum(0)
                counts_mkl = counts_mklll.sum(-1)
                counts_kl = counts_mkl.sum(0)
                counts_l = counts_kl.sum(0)
                counts_k = counts_kl.sum(-1)
                counts_mk = counts_mkl.sum(-1)
            
        ts[it]=onehot(t,L)
        if it>50 and it%1==0:
            est = ts[50:it].mean(0)
            
            print('it: {}, acc: {:.4f}, running acc: {:.4f}, ECE: {:.4f}, Brier score {:.4f}'.format(it,
                 (t==truth).mean(),acc(est,truth),ECE(est,truth,5),brier(est,truth,L)))

if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dataset',choices=['face','dog','ms','bird','sp','web','cf','rte','trec','senti'])
    p.add_argument('-seed', dest='seed', action='store',type=int, default=1)
    p.add_argument('-niters', dest='niters', action='store',type=int, default=1000)
    cbcc(p)