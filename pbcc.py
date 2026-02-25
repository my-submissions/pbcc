import argparse

import numpy as np
from scipy.special import softmax, logsumexp
from utils import *


def pbcc(argparser):
    
    args = argparser.parse_args()
    dataset = args.dataset
    seed = args.seed
    niters = args.niters
    gamma = args.gamma
    indep = args.indep
    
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

    counts = np.zeros((M,L,L))
    for m in np.arange(M):
        for l in np.arange(L):
            counts[m,l] = np.bincount(labels[m][t[rated_idx[m]]==l],minlength=L)
            if counts[m,l].sum() == 0:
                counts[m,l] = 1

    pi = counts+ 1e-3
    pi = pi/pi.sum(-1)[:,:,None]
    logA = np.log(pi)

    alpha = np.ones((M,L,L))
    lamba = np.ones((L,L)) + 7*np.eye(L)

    eps = 1e-5

    z = np.arange(M)
    Mk = np.ones(M)
    gamma = 1000
    logA_vars = np.ones((M,L,L))
    K = M
    
    if not indep:
        sample_z = True #False for iBCC
    else:
        sample_z = False

    for m in np.arange(M):
        for l in np.arange(L):
            for ll in np.arange(L):
                alpha[m,l,ll] = lamba[l,ll]

    for m in np.arange(M):
        for l in np.arange(L):
            counts[m,l] = np.bincount(labels[m][t[rated_idx[m]]==l],minlength=L)

    if sample_z:
        for m in np.arange(M):
            for l in np.arange(L):
                pi[m,l] = np.random.dirichlet(alpha[m,l] + counts[m,l])
                pi[m,l] += 1e-3
                pi[m,l] = pi[m,l]/pi[m,l].sum()

    for it in np.arange(niters):

        #update counts
        for m in np.arange(M):
            for l in np.arange(L):
                counts[m,l] = np.bincount(labels[m][t[rated_idx[m]]==l],minlength=L)

        #pi|rest
        for m in np.arange(M):
            for l in np.arange(L):
                for ll in np.arange(L):
                    func = lambda x: pi_logp(x,counts[m,l],logA[m,l],Mk[z[m]],ll,alpha[m,l,ll])
                    logA[m,l,ll],logA_vars[m,l,ll] = mh(func,x0 = logA[m,l,ll],var0 = logA_vars[m,l,ll],nsamps=100)[:2]
        pi = softmax(logA,-1)
        pi += 1e-3
        pi = pi/pi.sum(-1)[:,:,None]


        if sample_z:
            for m in np.arange(M):
                if Mk[z[m]] > 1:
                    Mk_minus_m = Mk - onehot(z[m],K)[0]
                else:
                    z_minusm = np.concatenate([z[:m],z[m+1:]])
                    if z_minusm.size != M-1:
                        asdf
                    z_minusm,K = remap_clusters(z_minusm)
                    if z_minusm.size != M-1:
                        asdf
                    Mk_minus_m = np.bincount(z_minusm,minlength=K)
                    z = np.concatenate([z_minusm[:m],np.array([-1]),z_minusm[m:]])

                zprobs = np.zeros(K+1)
                for k in np.arange(K):
                    idx = z==k
                    idx[m] = True
                    zprobs[k] = (counts[m]/idx.sum()*np.log(pi[m])).sum() -\
                        (counts[m].sum(-1)*logsumexp(1/idx.sum()*np.log(pi[m]),-1)).sum()

                zprobs[-1] = (counts[m]*np.log(pi[m])).sum() #no need to normalize because Mk=1

                zprior = Mk_minus_m/(M-1+gamma)
                zprior = np.concatenate([zprior,np.array([gamma/(M-1+gamma)])])

                z[m] = np.where(np.random.multinomial(1,softmax(zprobs+np.log(zprior))))[0][0]

                if z[m] == K:
                    K += 1
                    Mk = np.concatenate([Mk_minus_m,np.ones(1)])
                else:
                    Mk = Mk_minus_m + onehot(z[m],K)[0]

        for m in np.arange(M):
            for l in np.arange(L):
                for ll in np.arange(L):
                    f = lambda xx: loggamma(alpha[m,l].sum()-alpha[m,l,ll]+xx)-loggamma(xx)\
                        +xx*np.log(pi[m,l,ll]) - xx/lamba[l,ll]

                    df = lambda xx: digamma(alpha[m,l].sum()-alpha[m,l,ll]+xx)-digamma(xx)\
                        +np.log(pi[m,l,ll]) - 1/lamba[l,ll]

                    alpha[m,l,ll] = ars_nonneg(f,df,alpha[m,l,ll])

        #t|rest
        tprobs = np.zeros((N,L,K))
        t = np.zeros(N).astype(int)
        for n in np.arange(N):
            for l in np.arange(L):
                for k in np.arange(K):
                    idx = np.intersect1d(np.where(z==k)[0],rater_idx[n])
                    idxx = np.array([np.where(idx[mm]==rater_idx[n])[0][0] for mm in np.arange(idx.size)])
                    if idxx.size>0:
                        tprobs[n,l,k] = 1/Mk[k]*np.log((pi[idx,l]*onehot(item_labels[n][idxx],L)).sum(-1)).sum() - \
                            logsumexp(1/Mk[k]*np.log(pi[idx,l]),-1).sum()

            t[n] = np.where(np.random.multinomial(1,softmax(tprobs[n].sum(-1),-1)))[0][0]
        ts[it] = onehot(t,L)


        if it>50 and it%1==0:
            est = ts[50:it].mean(0)

            print('iteration: {}, ACC: {:.4f}, ECE: {:.4f}, Brier score {:.4f}'.format(it,
                 acc(est,truth), ECE(est,truth,5),brier(est,truth,L)))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dataset',choices=['face','dog','ms','bird','sp','web','cf','rte','trec','senti'])
    p.add_argument('-seed', dest='seed', action='store',type=int, default=1)
    p.add_argument('-niters', dest='niters', action='store',type=int, default=1000)
    p.add_argument('-gamma', dest='gamma', action='store',type=float, default=1e3)
    p.add_argument('-indep', dest='indep', action='store',type=bool,default=False)
    pbcc(p)
    
