"""Evaluate existing Raw predictions by maximum global protein similarity."""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
out=Path('outputs/metrics/paired_screening_closure')
def read(f):return pd.read_csv(f,dtype={'drug_id':str,'target_id':str})
def lev(a,b):
    # Independent arbitrary-precision single-block reference.
    eq={}
    for j,c in enumerate(a):eq[c]=eq.get(c,0)|(1<<j)
    p,m,v,end=-1,0,len(a),1<<(len(a)-1)
    for c in b:
        e=eq.get(c,0)
        h=(((e&p)+p)^p)|e
        plus=m|~(h|p);minus=p&h
        v+=int(bool(plus&end))-int(bool(minus&end))
        plus=(plus<<1)|1
        p=(minus<<1)|~(e|m|plus)
        m=plus&(e|m)
    return v
rows=[];matches=[];summary=[]
for ds in ['bindingdb','biosnap','davis','kiba']:
    tag=ds+('_cold_target' if ds=='bindingdb' else '_strict_cold_target')
    train,test,valid=[read(f'data/processed/{tag}_{part}.csv') for part in ('train','test','valid')]
    refs,queries=[d.set_index('target_id').protein_sequence.groupby(level=0).first().sort_index() for d in (train,test)]
    a=np.loadtxt(out/(ds+'_distances.csv'),delimiter=',',dtype=int)
    assert len(queries)==len(a) and not (set(refs.index)&set(queries.index))
    sims={}
    for i,j,e,n in a:
        x=queries.iloc[i];y=refs.iloc[j]
        assert max(len(x),len(y))==n and lev(x,y)==e
        sim=1-e/n
        if i in (0,len(a)//2,len(a)-1):
            assert abs(sim-max(1-lev(x,z)/max(len(x),len(z)) for z in refs))<1e-12
        sims[queries.index[i]]=sim
        matches.append([ds,queries.index[i],refs.index[j],len(x),len(y),e,sim])
    sim=test.target_id.map(sims);same=test.protein_sequence.isin(refs)
    assert np.array_equal(same,sim==1)
    vs=test.protein_sequence.isin(valid.protein_sequence)
    paired=pd.MultiIndex.from_frame(test[['smiles','protein_sequence']]).isin(pd.MultiIndex.from_frame(train[['smiles','protein_sequence']]))
    summary.append([ds,len(refs),len(queries),len(refs)*len(queries),np.median(list(sims.values())),sum(v==1 for v in sims.values()),sum(v>=.9 for v in sims.values()),len(test),same.sum(),paired.sum(),vs.sum(),(~(same|vs)).sum()])
    for seed in [7,42,2024]:
        z=read(f'outputs/predictions/{tag}_residue_raw_priority_seed{seed}_test_predictions.csv')
        keys=['drug_id','target_id','label']
        f=test[keys].merge(z[keys+['p_raw']],how='left',on=keys,validate='one_to_one')
        assert len(f)==len(test)==len(z) and f.p_raw.between(0,1).all()
        for name,mask in [('all',sim>=0),('no_train_exact',~same),('no_train_valid_exact',~(same|vs)),('below_30',sim<.3),('30_to_50',(sim>=.3)&(sim<.5)),('50_to_90',(sim>=.5)&(sim<.9)),('90_to_100',(sim>=.9)&(sim<1)),('exact',same)]:
            y=f.label[mask];p=f.p_raw[mask]
            ok=y.nunique()==2
            rows.append([ds,seed,name,f.target_id[mask].nunique(),len(y),y.sum(),roc_auc_score(y,p) if ok else np.nan,average_precision_score(y,p) if ok else np.nan])
pd.DataFrame(matches,columns='dataset query_target training_target query_len ref_len edits similarity'.split()).to_csv(out/'nearest_protein.csv',index=False)
pd.DataFrame(summary,columns='dataset n_train n_test comparisons median_similarity exact_targets ge90_targets n_test_pairs exact_rows identical_smiles_seq_rows valid_exact_rows retained'.split()).to_csv(out/'protein_overlap.csv',index=False)
m=pd.DataFrame(rows,columns='dataset seed stratum targets pairs positives AUROC AP'.split())
m.to_csv(out/'protein_by_seed.csv',index=False)
avg=m.drop(columns='seed').groupby(['dataset','stratum']).mean().reset_index()
avg.to_csv(out/'protein_performance.csv',index=False)
print(avg[avg.stratum.isin(['all','no_train_exact','no_train_valid_exact'])].to_string(index=False))
