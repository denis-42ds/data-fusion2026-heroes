"""
solver.py — Optimized Heroes VRPTW solver.
Three-phase: greedy → or-opt relocation → hero compression.
"""
import argparse, time
from pathlib import Path
import numpy as np
import pandas as pd
from simulator import HeroesSimulator, HERO_COST

# ── helpers ──────────────────────────────────────────────────────────────────

def _route_reward(hero_id, route, sim):
    return sum(s["reward"] for s in sim.hero_journey(hero_id, route))

def _obj_reward_in_route(hero_id, route, obj, sim):
    for s in sim.hero_journey(hero_id, route):
        if s["obj"] == obj:
            return s["reward"]
    return 0

def _total_score(hero_routes, sim):
    if not hero_routes: return 0
    total_r = sum(_route_reward(hid, r, sim) for hid, r in hero_routes.items())
    return total_r - max(hero_routes) * HERO_COST

def _score_step(step, available, sim, hero_id, beam=25):
    new_state = {"obj": step["obj"], "day": step["day"], "mp": step["mp"]}
    nearby = sorted([o for o in available if o != step["obj"]],
                    key=lambda o: sim.get_dist(step["obj"], o))[:beam]
    future = sum(1 for o in nearby
                 if sim.simulate_step(hero_id, new_state, o)["reward"] > 0)
    return -step["day_arrive"] * 1.5 + step["mp"] * 0.001 + future * 10.0

# ── phase 1: greedy route construction ───────────────────────────────────────

def build_hero_route(hero_id, available, sim, max_day=7, beam=40):
    state = {"obj": 0, "day": 1, "mp": sim.hero_mp[hero_id]}
    route = []
    while available:
        cur_day = state["day"]
        candidates = [o for o in available if cur_day <= sim.obj_day[o] <= max_day]
        if not candidates: break
        if len(candidates) > beam:
            candidates = sorted(candidates, key=lambda o: sim.get_dist(state["obj"], o))[:beam]
        reachable = [sim.simulate_step(hero_id, state, o) for o in candidates]
        reachable = [s for s in reachable if s["reward"] > 0 and s["day_arrive"] <= max_day]
        if not reachable: break
        best = max(reachable, key=lambda s: _score_step(s, available, sim, hero_id))
        route.append(best["obj"])
        available.discard(best["obj"])
        state = {"obj": best["obj"], "day": best["day"], "mp": best["mp"]}
    return route

def greedy_phase(sim, max_heroes=100, beam=40, verbose=True):
    available = set(sim.obj_day.keys())
    hero_routes = {}
    for hid in range(1, max_heroes + 1):
        if not available: break
        route = build_hero_route(hid, available, sim, beam=beam)
        if not route:
            if verbose: print(f"  Hero {hid:3d}: nothing reachable — stop.")
            break
        hero_routes[hid] = route
        if verbose:
            print(f"  Hero {hid:3d}: {len(route):3d} objs | pool: {len(available)}")
    return hero_routes

# ── phase 2: or-opt single-object relocation ─────────────────────────────────

def oropt_phase(hero_routes, sim, max_rounds=4, verbose=True):
    hero_ids = sorted(hero_routes.keys())
    for rnd in range(max_rounds):
        moves = 0
        for src_id in list(reversed(hero_ids)):
            if src_id not in hero_routes: continue
            src_route = hero_routes[src_id][:]
            idx = 0
            while idx < len(src_route):
                obj = src_route[idx]
                src_r_with    = _route_reward(src_id, src_route, sim)
                src_no_obj    = src_route[:idx] + src_route[idx+1:]
                src_r_without = _route_reward(src_id, src_no_obj, sim)
                loss = src_r_with - src_r_without   # reward we'd lose from src

                best_gain, best_hid, best_pos = -1, None, None
                for dst_id in hero_ids:
                    if dst_id >= src_id: continue
                    dst_route = hero_routes[dst_id]
                    dst_r_before = _route_reward(dst_id, dst_route, sim)
                    for pos in range(len(dst_route) + 1):
                        new_dst = dst_route[:pos] + [obj] + dst_route[pos:]
                        if _obj_reward_in_route(dst_id, new_dst, obj, sim) == 0: continue
                        dst_r_after = _route_reward(dst_id, new_dst, sim)
                        gain = (dst_r_after - dst_r_before) - loss
                        if gain > best_gain:
                            best_gain, best_hid, best_pos = gain, dst_id, pos

                if best_hid is not None and best_gain >= 0:
                    hero_routes[src_id] = src_route[:idx] + src_route[idx+1:]
                    hero_routes[best_hid].insert(best_pos, obj)
                    src_route = hero_routes[src_id]
                    moves += 1
                else:
                    idx += 1

            if not hero_routes.get(src_id):
                hero_routes.pop(src_id, None)

        if verbose:
            print(f"  Or-opt round {rnd+1}: {moves} moves | "
                  f"score {_total_score(hero_routes, sim):,}")
        if moves == 0: break
    return hero_routes

# ── phase 3: hero compression ─────────────────────────────────────────────────

def compression_phase(hero_routes, sim, verbose=True):
    changed = True
    while changed and hero_routes:
        changed = False
        max_id = max(hero_routes.keys())
        victim = hero_routes[max_id][:]
        temp = {k: v[:] for k, v in hero_routes.items()}
        absorbed_all = True

        for obj in victim:
            best_delta, best_hid, best_pos = -1, None, None
            for hid in sorted(temp.keys()):
                if hid == max_id: continue
                cur_r = _route_reward(hid, temp[hid], sim)
                for pos in range(len(temp[hid]) + 1):
                    new_route = temp[hid][:pos] + [obj] + temp[hid][pos:]
                    if _obj_reward_in_route(hid, new_route, obj, sim) == 0: continue
                    new_r = _route_reward(hid, new_route, sim)
                    delta = new_r - cur_r
                    # Need delta>=500: obj gets its reward AND no existing object becomes late
                    if delta > best_delta:
                        best_delta, best_hid, best_pos = delta, hid, pos
            if best_hid is not None and best_delta >= 0:
                temp[best_hid].insert(best_pos, obj)
            else:
                absorbed_all = False
                break

        if absorbed_all:
            old_s = _total_score(hero_routes, sim)
            del temp[max_id]
            new_s = _total_score(temp, sim)
            if new_s >= old_s - 1:
                hero_routes = temp
                changed = True
                if verbose:
                    print(f"  Eliminated hero {max_id} → max {max(hero_routes)} "
                          f"| Δ score {new_s - old_s:+,}")
    return hero_routes

def routes_to_df(hero_routes):
    rows = []
    for hid in sorted(hero_routes):
        for obj in hero_routes[hid]:
            rows.append({"hero_id": hid, "object_id": obj})
    return pd.DataFrame(rows, columns=["hero_id", "object_id"])

# ── main pipeline ─────────────────────────────────────────────────────────────

def solve(data_path="data/", out_path="solutions/submit.csv", verbose=True):
    t0 = time.time()
    print("Loading data …")
    sim = HeroesSimulator(data_path)

    print("\n[Phase 1] Greedy route construction …")
    hero_routes = greedy_phase(sim, beam=40, verbose=verbose)
    s1 = _total_score(hero_routes, sim)
    print(f"\n  Greedy : {s1:>10,}  (max hero {max(hero_routes)})")

    print("\n[Phase 2] Or-opt relocation …")
    hero_routes = oropt_phase(hero_routes, sim, max_rounds=4, verbose=verbose)
    s2 = _total_score(hero_routes, sim)
    print(f"\n  Or-opt : {s2:>10,}  (max hero {max(hero_routes)})  Δ {s2-s1:+,}")

    print("\n[Phase 3] Hero compression …")
    hero_routes = compression_phase(hero_routes, sim, verbose=verbose)
    s3 = _total_score(hero_routes, sim)
    n_h = max(hero_routes)
    total_r = sum(_route_reward(h, r, sim) for h, r in hero_routes.items())
    submit = routes_to_df(hero_routes)

    print(f"\n{'='*55}")
    print(f"  Objects   : {len(submit)} / {len(sim.obj_day)}")
    print(f"  Max hero  : {n_h}")
    print(f"  Rewards   : {total_r:,}")
    print(f"  Hero cost : {n_h * HERO_COST:,}")
    print(f"  Score     : {s3:,}")
    print(f"  Time      : {time.time()-t0:.1f}s")
    print(f"{'='*55}")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    submit.to_csv(out_path, index=False)
    print(f"\nSolution → {out_path}")
    return submit

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/")
    ap.add_argument("--out", default="solutions/submit.csv")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    solve(data_path=args.data, out_path=args.out, verbose=not args.quiet)
