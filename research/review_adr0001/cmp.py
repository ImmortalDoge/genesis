import sys, importlib.util, dataclasses, time
sys.path.insert(0,'/data/Learning/personal/main_projects/genesis')
from research.prototypes.a0_genesis_baseline import GenesisBaselinePrototype as A0
from research.prototypes.a1_genesis_opt_numba import GenesisOptNumbaPrototype as A1
spec=importlib.util.spec_from_file_location('a1_legacy_rng','a1_legacy_rng.py')
m=importlib.util.module_from_spec(spec); sys.modules['a1_legacy_rng']=m; spec.loader.exec_module(m)
A1L=m.GenesisOptNumbaPrototype
from research.prototypes.common import ScenarioSpec
def run(cls,seed,T,w=64,n=150):
    p=cls(); p.setup(ScenarioSpec(sim_seed=seed,width=w,height=w,initial_count=n,collect_stats=False))
    out=[]
    for _ in range(T):
        r=p.step(); out.append((r.n_alive,r.births,r.deaths_starvation,r.deaths_age,r.act_forage,r.act_move,r.act_reproduce,r.act_rest))
    return out
T=400
for seed in (1,2,3,42,100):
    a=run(A0,seed,T); l=run(A1L,seed,T); b=run(A1,seed,T)
    first=lambda x,y: next((i for i,(u,v) in enumerate(zip(x,y)) if u!=v),None)
    print(seed,'A0 vs A1legacy first diverge:',first(a,l),' A0 vs A1 first diverge:',first(a,b),'final pops',a[-1][0],l[-1][0],b[-1][0])
