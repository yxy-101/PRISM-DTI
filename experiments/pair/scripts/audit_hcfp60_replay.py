"""Replay the archived HCFP bootstrap without fitting any models."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

base = Path("outputs/ismb_audit_1216")
dest = Path("final_seven")
dest.mkdir(exist_ok=True)
archive = pd.read_csv(base/"effects.csv")
rng = np.random.default_rng(1216)
rows = []
seeds = []
ids = ["drug_id","target_id","label"]

def read(path):
    return pd.read_csv(path,dtype={"target_id":str,"drug_id":str})

def scale(v,p,y):
    z = logit(np.clip(v,1e-7,1-1e-7))
    def loss(a):
        q = z / np.exp(a)
        return (np.logaddexp(0,q)-y*q).mean()
    fit = minimize_scalar(loss,bounds=(-3,3),method="bounded")
    return expit(logit(np.clip(p,1e-7,1-1e-7))/np.exp(fit.x if fit.fun < loss(0) else 0))

for d in ["bindingdb","biosnap","davis","kiba"]:
    train,val,test = [read(f"data/processed/{d}_{part}.csv")[ids] for part in ("train","valid","test")]
    prior = test.target_id.map(train.groupby("target_id").label.mean()).values
    neg = test.label.values==0
    masks = {"all":neg,"high":neg&(prior>=.7),"other":neg&(prior<.7)}
    errors = {}
    for seed in [7,42,2024]:
        def arm(name):
            a = read(base/f"chemical_support_{d}_{name}_seed{seed}_test.csv")
            assert a[ids].equals(test)
            return a
        a = arm("chemical_support")
        scores = dict(pair=a.p_pair.values,raw=a.p_raw.values,independent=arm("base").p_raw.values,shuffled=arm("permuted_support").p_pair.values)
        v = read(base/f"{d}_seed{seed}_teacher.csv")
        assert v[ids].equals(val)
        for name,col in [("pair","p_real"),("independent","p_raw"),("shuffled","p_permuted")]:
            scores[name+"_temp"] = scale(v[col].values,scores[name],val.label.values)
        for name,p in scores.items():
            assert np.isfinite(p).all()
            errors.setdefault(name,[]).append(neg & (p>=.8))
        for k,mask in dict(masks,unseen=neg&np.isnan(prior)).items():
            seeds.append([d,k,seed,test.target_id[mask].nunique(),mask.sum(),errors["raw"][-1][mask].sum(),errors["pair"][-1][mask].sum()])
    # Advance exactly the same random stream past the seven archived screening contrasts.
    skip = archive[(archive.dataset==d)&(archive.family==28)]
    assert len(skip)==7
    for n in skip.targets:
        for _ in range(100):
            rng.integers(n,size=(100,n))
    for other in ["raw","shuffled","independent","shuffled_temp","independent_temp"]:
        lhs = "pair_temp" if other.endswith("_temp") else "pair"
        diff = np.mean(errors[lhs],0)-np.mean(errors[other],0)
        for k,mask in masks.items():
            frame = pd.DataFrame(dict(t=test.target_id,d=diff*mask,n=mask.astype(int)))
            g = frame.groupby("t")[["d","n"]].sum().to_numpy()
            g = g[g[:,1]>0]
            if not len(g):
                rows.append([d,k,lhs,other,0,0]+[None]*9)
                continue
            totals=[]
            for _ in range(100):
                draw = rng.integers(len(g),size=(100,len(g)))
                values = g[draw].sum(axis=1)
                totals.extend(values[:,0]/values[:,1])
            q = .025/60
            limits = 100*np.quantile(totals,[.025,.975,q,1-q])
            delta = 100*(diff*mask).sum()/mask.sum()
            ref = archive[(archive.dataset==d)&(archive.contrast==k+" HCFP vs "+other)].iloc[0]
            assert np.allclose([delta,*limits[2:]],[ref.delta_pp,ref.lower,ref.upper],rtol=0,atol=1e-10)
            b,p = [int(np.asarray(errors[x])[:,mask].sum()) for x in [other,lhs]]
            rows.append([d,k,lhs,other,len(g),mask.sum(),b,p,b*100/(3*mask.sum()),p*100/(3*mask.sum()),delta,*limits])
    print(d,flush=True)
pd.DataFrame(rows,columns="dataset group treatment reference targets negatives reference_count treatment_count reference_pct treatment_pct delta_pp lower95 upper95 bonf_lower bonf_upper".split()).to_csv(dest/"hcfp60.csv",index=False)
pd.DataFrame(seeds,columns="dataset group seed targets negatives raw pair".split()).to_csv(dest/"hcfp_seed.csv",index=False)
