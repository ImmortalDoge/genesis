import sys, importlib.util, numpy as np
sys.path.insert(0,'/data/Learning/personal/main_projects/genesis')
from scipy import stats
from research.prototypes.a0_genesis_baseline import GenesisBaselinePrototype as A0
from research.prototypes.a1_genesis_opt_numba import GenesisOptNumbaPrototype as A1
from research.prototypes.common import ScenarioSpec
def run(cls,seed):
    p=cls(); p.setup(ScenarioSpec(sim_seed=seed,width=64,height=64,initial_count=150,collect_stats=True))
    for _ in range(300): r=p.step()
    return [r.n_alive, *r.mean_genes[:3], r.mean_generation, np.mean([0])]
seeds=range(1000,1100)
d={}
for nm,c in (('A0',A0),('A1',A1)):
    d[nm]=np.array([run(c,s)[:5] for s in seeds],float)
names=['pop300','vision','storage','mobility','mean_gen']
for i,n in enumerate(names):
    a,b=d['A0'][:,i],d['A1'][:,i]
    mw=stats.mannwhitneyu(a,b); ks=stats.ks_2samp(a,b)
    print(f'{n:9s} A0 med {np.median(a):.4f} A1 med {np.median(b):.4f} mean {a.mean():.4f}/{b.mean():.4f} sd {a.std(ddof=1):.4f}/{b.std(ddof=1):.4f} MWU p={mw.pvalue:.3f} KS p={ks.pvalue:.3f}')
