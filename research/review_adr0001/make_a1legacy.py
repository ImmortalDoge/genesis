import re
src=open('/data/Learning/personal/main_projects/genesis/research/prototypes/a1_genesis_opt_numba.py').read()
legacy='''
@nb.njit(fastmath=False, parallel=False)
def _legacy_first(dx, dy, cur_dist, nb_feasible, nb_cost, rng_states):
    best_dir = -1
    best_dist = cur_dist
    best_cost = 1e300
    tie = 0
    for d in range(8):
        if not nb_feasible[d]:
            continue
        nd = _cheb(dx - int(DX_8[d]), dy - int(DY_8[d]))
        if nd >= cur_dist:
            continue
        cost = nb_cost[d]
        if nd < best_dist or (nd == best_dist and cost < best_cost - 1e-12):
            best_dir = d; best_dist = nd; best_cost = cost; tie = 1
        elif nd == best_dist and abs(cost - best_cost) <= 1e-12:
            tie += 1
            if rng_uniform(rng_states, RNG_AGENTS) < (1.0 / tie):
                best_dir = d; best_cost = cost
    return best_dir, best_cost

@nb.njit(fastmath=False, parallel=False)
def _cell_score('''
src=src.replace('\n@nb.njit(fastmath=False, parallel=False)\ndef _cell_score(',legacy,1)
src=src.replace("        best_ties = 0\n\n        for cy in range(y0","        best_ties = 0\n        best_sdir = -1\n\n        for cy in range(y0",1)
old1='''                scost = _min_first_step_cost(dx, dy, dist, nb_feasible, nb_cost)
                if scost < 0.0:
                    continue'''
new1='''                sdir, scost = _legacy_first(dx, dy, dist, nb_feasible, nb_cost, rng_states)
                if sdir < 0:
                    continue'''
assert old1 in src; src=src.replace(old1,new1)
old2='''                    best_tx = cx
                    best_ty = cy
                    best_ties = 1
                elif abs(sc - best_target_score) <= 1e-12:
                    best_ties += 1
                    if rng_uniform(rng_states, RNG_AGENTS) < (1.0 / best_ties):
                        best_tx = cx
                        best_ty = cy'''
new2='''                    best_tx = cx
                    best_ty = cy
                    best_sdir = sdir
                    best_ties = 1
                elif abs(sc - best_target_score) <= 1e-12:
                    best_ties += 1
                    if rng_uniform(rng_states, RNG_AGENTS) < (1.0 / best_ties):
                        best_tx = cx
                        best_ty = cy
                        best_sdir = sdir'''
assert old2 in src; src=src.replace(old2,new2)
old3='''                scost_m = _min_first_step_cost(dmx, dmy, dist_m, nb_feasible, nb_cost)
                if scost_m >= 0.0:'''
new3='''                sdir_m, scost_m = _legacy_first(dmx, dmy, dist_m, nb_feasible, nb_cost, rng_states)
                if sdir_m >= 0:'''
assert old3 in src; src=src.replace(old3,new3)
old4='''                        best_tx = mx
                        best_ty = my
                        best_ties = 1
                    elif abs(sc_m - best_target_score) <= 1e-12:
                        best_ties += 1
                        if rng_uniform(rng_states, RNG_AGENTS) < (1.0 / best_ties):
                            best_tx = mx
                            best_ty = my'''
new4='''                        best_tx = mx
                        best_ty = my
                        best_sdir = sdir_m
                        best_ties = 1
                    elif abs(sc_m - best_target_score) <= 1e-12:
                        best_ties += 1
                        if rng_uniform(rng_states, RNG_AGENTS) < (1.0 / best_ties):
                            best_tx = mx
                            best_ty = my
                            best_sdir = sdir_m'''
assert old4 in src; src=src.replace(old4,new4)
old5='chosen_move_dir = _pick_first_step_dir(dx, dy, _cheb(dx, dy), nb_feasible, nb_cost, rng_states)'
assert old5 in src; src=src.replace(old5,'chosen_move_dir = best_sdir')
open('a1_legacy_rng.py','w').write(src)
