"""Post-hoc checks of the oracle_matched result (T11; defined AFTER seeing it, descriptive, read-only).

  python scripts/75_oracle_posthoc.py        (from the repository root; reads work_v1b/pilot/oracle_matched*)

1. border_dist alone (distance of the object's box to the frame border) against the learned heads, inside the strata.
2. Within-track: out-of-fold score of a violation at t* vs the same track >= 2 s away from every expert time (p_weak).
   0.5 = the score does not depend on the time, so it describes the object or the video, not the event.
Writes work_v1b/pilot/oracle_matched/posthoc/location_and_within_track.csv
"""
import numpy as np, pandas as pd, sys
sys.path.insert(0,'.')
from matter.pilot import auroc, stratum_mask, paired_scene_bootstrap, scene_bootstrap
d=pd.read_pickle('work_v1b/pilot/oracle_matched_dev.pkl'); d=d[d.ref_missing==0].reset_index(drop=True)
o=pd.read_pickle('work_v1b/pilot/oracle_matched/results/oof_scores.pkl')
assert (o['index'].row_id.values==d.row_id.values).all()
out=[]
def st(n): return lambda x,s: auroc((x.label.values=='violation')[stratum_mask(x,n)], s[stratum_mask(x,n)])
b=d.border_dist.to_numpy(float)
for m in ('supervised','mlp'):
    for n in ('T','N','Neasy'):
        r=paired_scene_bootstrap(d,o['oof'][m],b,st(n),n=300); out.append((f'{m} - border_dist alone',n,*r[:3]))
for n in ('T','N','Neasy'): out.append(('border_dist alone',n,*scene_bootstrap(d,b,st(n),n=300)))
# same video, same track: violation time vs time >= 2 s away
v=d[d.label=='violation'].assign(i=lambda x:x.index); w=d[d.neg_type=='p_weak'].assign(i=lambda x:x.index)
p=v.merge(w,on=['video_id','track'],suffixes=('_v','_w')); p=p[p.direction_v==p.direction_w].drop_duplicates('i_v')
print('within-track pairs',len(p),'scenes',p.scene_v.nunique())
sc=p.scene_v.values; S=np.unique(sc); rng=np.random.default_rng(0); idx={x:np.where(sc==x)[0] for x in S}
for m in ('supervised','mlp','supervised_vis','supervised_history','missing_only'):
    s=o['oof'][m]; a,c=s[p.i_v],s[p.i_w]; win=(a>c)+.5*(a==c)
    for nm,k in (('all',np.ones(len(p),bool)),('T',p.transition_within_0_5s_v.values==1),('N',p.transition_within_0_5s_v.values==0)):
        bs=[]
        for _ in range(500):
            ii=np.concatenate([idx[x] for x in rng.choice(S,len(S))]); ii=ii[k[ii]]
            if len(ii): bs.append(win[ii].mean())
        out.append((f'{m}: P(score at t* > same track elsewhere)',f'{nm} n={k.sum()}',win[k].mean(),*np.percentile(bs,[2.5,97.5])))
R=pd.DataFrame(out,columns=['quantity','stratum','value','lo','hi']).round(3); print(R.to_string()); R.to_csv('work_v1b/pilot/oracle_matched/posthoc/location_and_within_track.csv',index=False)
for n in ('T','N'):
    x=d[stratum_mask(d,n)]; print(n,x.groupby('label').border_dist.describe().round(3).to_string())
