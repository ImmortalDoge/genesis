import sys, importlib.util, time
sys.path.insert(0,'/data/Learning/personal/main_projects/genesis')
from research.prototypes.a0_genesis_baseline import GenesisBaselinePrototype as A0
from research.prototypes.a1_genesis_opt_numba import GenesisOptNumbaPrototype as A1
from research.prototypes.common import make_scaled_spec, ScenarioSpec
for nm,c in (('A0',A0),('A1',A1)):
    w=c(); w.setup(ScenarioSpec(width=32,height=32,initial_count=20)); [w.step() for _ in range(3)]
    p=c(); p.setup(make_scaled_spec(100000,42,True)); pops=[];ts=[]
    for _ in range(20):
        t=time.perf_counter(); r=p.step(); ts.append((time.perf_counter()-t)*1000); pops.append(r.n_alive)
    print(nm,'pops',pops[::3],'\n   ms/tick',[round(x) for x in ts[::3]],'mean',round(sum(ts)/20), 'us/agent', round(sum(ts)*1000/sum(pops),2))
