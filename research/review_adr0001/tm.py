import sys, importlib.util, time, statistics as st
sys.path.insert(0,'/data/Learning/personal/main_projects/genesis')
import os
from research.prototypes.a0_genesis_baseline import GenesisBaselinePrototype as A0
from research.prototypes.a1_genesis_opt_numba import GenesisOptNumbaPrototype as A1
spec=importlib.util.spec_from_file_location('a1_legacy_rng','a1_legacy_rng.py')
m=importlib.util.module_from_spec(spec); sys.modules['a1_legacy_rng']=m; spec.loader.exec_module(m)
A1L=m.GenesisOptNumbaPrototype
from research.prototypes.common import make_scaled_spec, ScenarioSpec
def bench(cls,N,T=40,seed=42):
    w=ScenarioSpec(width=32,height=32,initial_count=50)
    p=cls(); p.setup(w); [p.step() for _ in range(3)]
    p=cls(); p.setup(make_scaled_spec(N,seed,True))
    ts=[];pops=[]
    for _ in range(T):
        t=time.perf_counter_ns(); r=p.step(); ts.append((time.perf_counter_ns()-t)/1e6); pops.append(r.n_alive)
    return st.mean(ts), st.mean(pops)
N=int(sys.argv[1])
for rep in range(3):
    row=[]
    for nm,c in (('A0',A0),('A1legacy',A1L),('A1',A1)):
        t,p=bench(c,N); row.append(f'{nm}: {t:.3f}ms (avg pop {p:.0f}, {t/p*1000:.2f} us/agent)')
    print(' | '.join(row))
