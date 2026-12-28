"""Retrospective comparisons on fixed PRISM-DTI splits. Run from project root."""
import sys
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score as ap
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path('scripts').resolve()))
from evaluate_regular_support_only import read, keys, features, load_support, quotas_for, measure

root = Path('outputs/ismb_audit_1216')
seeds = [7, 42, 2024]
check_mlp = '--check-mlp' in sys.argv
convergence = []
score_rows, effects, diagnostics = [], [], []
rng = np.random.default_rng(1216)
control_path = Path('outputs/pair_attribution_controls_20261202/results_per_seed.csv')
controls = pd.read_csv(control_path) if control_path.exists() else None


def aligned(file, split):
    frame = read(file)
    assert frame[keys].equals(split[keys]), file
    return frame


def interval(dataset, method, clusters, delta, denom, family):
    frame = pd.DataFrame(dict(t=clusters, d=delta, n=denom))
    group = frame.groupby('t')[['d','n']].sum().to_numpy()
    group = group[group[:,1] > 0]
    if not len(group):
        return
    totals = []
    for _ in range(100):
        draw = rng.integers(len(group), size=(100,len(group)))
        values = group[draw].sum(axis=1)
        totals.extend(values[:,0] / values[:,1])
    q = .025 / family
    lo, hi = np.quantile(totals,[q,1-q])
    effects.append(dict(dataset=dataset,contrast=method,targets=len(group),
                        delta_pp=100*delta.sum()/denom.sum(),lower=100*lo,upper=100*hi,family=family))


def calibrated(v, p, y):
    z = logit(np.clip(v,1e-7,1-1e-7))
    def loss(a):
        q = z / np.exp(a)
        return (np.logaddexp(0,q)-y*q).mean()
    fit = minimize_scalar(loss, bounds=(-3,3),method='bounded')
    return expit(logit(np.clip(p,1e-7,1-1e-7))/np.exp(fit.x if fit.fun < loss(0) else 0))


def selected(test, p, quotas):
    ordered = test.assign(score=p).sort_values(['score','target_id','drug_id'],ascending=[False,True,True])
    keep = ordered.groupby('target_id').cumcount() < ordered.target_id.map(quotas)
    return keep.sort_index().to_numpy()


for d in ('bindingdb','biosnap','davis','kiba'):
    train, val, test = [read(Path('data/processed') / f'{d}_{part}.csv')[keys] for part in ('train','valid','test')]
    light = aligned(Path('outputs/support_only_regular_20261214') / f'{d}_test_lightweight.csv',test)
    bank = Path('outputs/chemical_support_features_v2') / d
    x = load_support(bank/'train_support.csv',train)
    xt = load_support(bank/'test_support.csv',test)
    y = train.label
    g = train.groupby('target_id').label
    n = g.transform('size')
    x[features[0]] = (g.transform('sum')-y+20*(y.sum()-y)/(len(y)-1))/(n-1+20)
    x[features[1]] = np.log(n)
    scaler = StandardScaler().fit(x)
    quotas = quotas_for(test)
    assert test.target_id.map(quotas).equals(light.target_quota)
    prior = test.target_id.map(g.mean()).to_numpy()
    label = test.label.to_numpy()
    neg = label == 0
    hits, errors = {}, {}
    for seed in seeds:
        def arm(name):
            return aligned(root / f'chemical_support_{d}_{name}_seed{seed}_test.csv',test)
        pair = arm('chemical_support')
        base = arm('base')
        shuffled = arm('permuted_support')
        valid = aligned(root/f'{d}_seed{seed}_teacher.csv', val)
        mlp = MLPClassifier(hidden_layer_sizes=(16,),max_iter=150,random_state=seed,batch_size=256)
        mlp.fit(scaler.transform(x),y)
        if check_mlp:
            initial = mlp.n_iter_
            if initial == 150:
                mlp.set_params(max_iter=1000)
                mlp.fit(scaler.transform(x), y)
            stats = measure(test, mlp.predict_proba(scaler.transform(xt))[:,1], quotas)
            convergence.append(dict(dataset=d,seed=seed,initial=initial,final=mlp.n_iter_,**stats))
            pd.DataFrame(convergence).to_csv("review/mlp_convergence.csv",index=False)
            print(d,seed,initial,mlp.n_iter_,flush=True)
            continue
        scores = dict(pair=pair.p_pair,raw=pair.p_raw,independent=base.p_raw,shuffled=shuffled.p_pair,
                      lr=light.support_lr,positive=light.positive_similarity,difference=light.similarity_difference,
                      mlp=mlp.predict_proba(scaler.transform(xt))[:,1])
        for name, col in [('pair','p_real'),('independent','p_raw'),('shuffled','p_permuted')]:
            scores[name+'_temp'] = calibrated(valid[col].values,np.asarray(scores[name]),val.label.values)
        for name, score in scores.items():
            prob = np.asarray({'positive':light.positive_similarity_validation_probability,
                               'difference':light.similarity_difference_validation_probability}.get(name,score))
            assert np.isfinite(prob).all() and (prob>=0).all() and (prob<=1).all()
            stats = measure(test,np.asarray(score),quotas,prob)
            if name=='pair' and controls is not None:
                ref = controls.query('dataset==@d and seed==@seed and arm=="direct_concat"').iloc[0]
                assert abs(stats['aupr']-ref.full_aupr)<1e-6 and stats['hcfp']==ref.full_hcfp
            score_rows.append(dict(dataset=d,seed=seed,method=name,**stats))
            hits.setdefault(name,[]).append(selected(test,score,quotas)*label)
            errors.setdefault(name,[]).append(neg & (prob>=.8))
        original = neg & (pair.p_raw>=.8)
        remaining = pair.p_pair>=.8
        diagnostics.append(dict(dataset=d,seed=seed,original=sum(original),corrected=sum(original&(pair.p_pair<.5)),
                        downgraded=sum(original&~remaining&(pair.p_pair>=.5)),retained=sum(original&remaining),
                        new=sum(~original&neg&remaining),final=sum(remaining&neg)))
    if check_mlp:
        continue
    for name in ['lr','mlp','positive','difference','independent','raw','shuffled']:
        diff = np.mean(hits['pair'],0)-np.mean(hits[name],0)
        interval(d,'quota vs '+name,test.target_id,diff,light.target_quota.values/test.target_id.map(test.target_id.value_counts()).values,28)
    for other in ['raw','shuffled','independent','shuffled_temp','independent_temp']:
        lhs = 'pair_temp' if other.endswith('_temp') else 'pair'
        diff = np.mean(errors[lhs],0)-np.mean(errors[other],0)
        for group,mask in [('all',neg),('high',neg&(prior>=.7)),('other',neg&(prior<.7))]:
            interval(d,group+' HCFP vs '+other,test.target_id,diff*mask,mask.astype(int),60)
    print(d,flush=True)
if check_mlp:
    sys.exit(0)
for name, rows in [('metrics',score_rows),('effects',effects),('transitions',diagnostics)]:
    pd.DataFrame(rows).to_csv(root/f'{name}.csv',index=False)
print(pd.DataFrame(score_rows).groupby(['dataset','method'])[['aupr','target_quota_hits','hcfp']].mean().round(4))
