"""
solver.py — Heroes VRPTW solver v11
─────────────────────────────────────────────────────────────────────────────
Root cause finally identified:

  The look-ahead score uses `-day_arrive * 1.5` which heavily penalises
  late-day objects. So hero 1 grabs only day-1/2 objects, hero 2 day-1/3,
  ... and day-6/7 objects keep getting deferred until heroes 24-30 pick up
  the scraps. These late-day objects are then impossible to absorb in
  compression because no earlier route has room for them.

v11 fix — Day-spread greedy:
  Instead of ONE greedy that defers late objects, run SEVEN parallel
  "day specialists": hero group k preferentially targets objects of day k.
  
  Implementation: sort objects by day_open before assigning heroes.
  Heroes are assigned in day_open buckets:
    - Each hero is seeded with a target_day window
    - look-ahead bonus +20 if step.day_open matches target day bucket
  
  This distributes day-7 objects to heroes 1-10 (not 24-30), so when
  compression tries to absorb last heroes, their objects are day 1-2 (easy).

  Also: try TWO greedy strategies and keep the one that compresses further:
    A) Day-spread (new)
    B) Pure distance (beam=60, no day penalty) — greedy v_orig
  
  Then: SA + compression on the winner.
─────────────────────────────────────────────────────────────────────────────
"""

import argparse
import math
import random
import time
from pathlib import Path

import pandas as pd

from simulator import HeroesSimulator, HERO_COST

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _route_reward(hid, route, sim):
    return sum(s["reward"] for s in sim.hero_journey(hid, route))

def _obj_reward_in_route(hid, route, obj, sim):
    for s in sim.hero_journey(hid, route):
        if s["obj"] == obj:
            return s["reward"]
    return 0

def _total_score(hero_routes, sim):
    if not hero_routes:
        return 0
    return sum(_route_reward(h, r, sim) for h, r in hero_routes.items()) \
           - max(hero_routes) * HERO_COST

def _copy_routes(r):
    return {k: v[:] for k, v in r.items()}

def _count_lates(hero_routes, sim):
    return sum(1 for h, r in hero_routes.items()
               for s in sim.hero_journey(h, r) if s["reward"] == 0)

def _stats(hero_routes, sim, label=""):
    s = _total_score(hero_routes, sim)
    lates = _count_lates(hero_routes, sim)
    msg = f"score={s:,}  max_hero={max(hero_routes)}  late={lates}"
    if label:
        print(f"  {label:20s}: {msg}")
    return s

# ─────────────────────────────────────────────────────────────────────────────
# Greedy A — original (penalises late day_arrive)
# ─────────────────────────────────────────────────────────────────────────────

def _score_orig(step, available, sim, hid, beam=25):
    ns = {"obj": step["obj"], "day": step["day"], "mp": step["mp"]}
    nearby = sorted([o for o in available if o != step["obj"]],
                    key=lambda o: sim.get_dist(step["obj"], o))[:beam]
    future = sum(1 for o in nearby
                 if sim.simulate_step(hid, ns, o)["reward"] > 0)
    return -step["day_arrive"] * 1.5 + step["mp"] * 0.001 + future * 10.0


def _build_route_orig(hid, available, sim, beam=40):
    state = {"obj": 0, "day": 1, "mp": sim.hero_mp[hid]}
    route = []
    while available:
        cands = [o for o in available if state["day"] <= sim.obj_day[o] <= 7]
        if not cands:
            break
        if len(cands) > beam:
            cands = sorted(cands, key=lambda o: sim.get_dist(state["obj"], o))[:beam]
        reachable = [sim.simulate_step(hid, state, o) for o in cands]
        reachable = [s for s in reachable if s["reward"] > 0 and s["day_arrive"] <= 7]
        if not reachable:
            break
        best = max(reachable, key=lambda s: _score_orig(s, available, sim, hid))
        route.append(best["obj"])
        available.discard(best["obj"])
        state = {"obj": best["obj"], "day": best["day"], "mp": best["mp"]}
    return route


def greedy_orig(sim, beam=40, verbose=False):
    available = set(sim.obj_day.keys())
    hero_routes = {}
    for hid in range(1, 101):
        if not available:
            break
        route = _build_route_orig(hid, available, sim, beam=beam)
        if not route:
            break
        hero_routes[hid] = route
        if verbose:
            print(f"  Hero {hid:3d}: {len(route):3d} objs | pool: {len(available)}")
    return hero_routes

# ─────────────────────────────────────────────────────────────────────────────
# Greedy B — Day-spread: each hero has a target day, gets bonus for matching
# ─────────────────────────────────────────────────────────────────────────────

def _score_dayspread(step, available, sim, hid, beam, target_day, day_bonus):
    ns = {"obj": step["obj"], "day": step["day"], "mp": step["mp"]}
    nearby = sorted([o for o in available if o != step["obj"]],
                    key=lambda o: sim.get_dist(step["obj"], o))[:beam]
    future = sum(1 for o in nearby
                 if sim.simulate_step(hid, ns, o)["reward"] > 0)
    # Mild day_arrive penalty (halved vs orig) + bonus if hits target day
    base = -step["day_arrive"] * 0.5 + step["mp"] * 0.001 + future * 8.0
    obj_day = sim.obj_day.get(step["obj"], 0)
    if abs(obj_day - target_day) <= 1:
        base += day_bonus
    return base


def _build_route_dayspread(hid, available, sim, target_day, day_bonus=30.0, beam=40):
    state = {"obj": 0, "day": 1, "mp": sim.hero_mp[hid]}
    route = []
    while available:
        cands = [o for o in available if state["day"] <= sim.obj_day[o] <= 7]
        if not cands:
            break
        if len(cands) > beam:
            cands = sorted(cands, key=lambda o: sim.get_dist(state["obj"], o))[:beam]
        reachable = [sim.simulate_step(hid, state, o) for o in cands]
        reachable = [s for s in reachable if s["reward"] > 0 and s["day_arrive"] <= 7]
        if not reachable:
            break
        best = max(reachable,
                   key=lambda s: _score_dayspread(s, available, sim, hid,
                                                  beam, target_day, day_bonus))
        route.append(best["obj"])
        available.discard(best["obj"])
        state = {"obj": best["obj"], "day": best["day"], "mp": best["mp"]}
    return route


def greedy_dayspread(sim, heroes_per_day=5, day_bonus=30.0, beam=40, verbose=False):
    """
    Assign heroes to day targets cycling 1→7.
    heroes_per_day=5 means heroes 1-5 target day 1, 6-10 target day 2, etc.
    After day-7, remaining heroes fall back to default (target_day=4).
    """
    available = set(sim.obj_day.keys())
    hero_routes = {}
    for hid in range(1, 101):
        if not available:
            break
        # target_day cycles: hid 1→target 1, hid heroes_per_day+1→target 2, etc.
        target_day = ((hid - 1) // heroes_per_day) % 7 + 1
        route = _build_route_dayspread(hid, available, sim,
                                       target_day=target_day,
                                       day_bonus=day_bonus, beam=beam)
        if not route:
            break
        hero_routes[hid] = route
        if verbose:
            print(f"  Hero {hid:3d} (→day{target_day}): "
                  f"{len(route):3d} objs | pool: {len(available)}")
    return hero_routes

# ─────────────────────────────────────────────────────────────────────────────
# Greedy C — Hardest-first: pre-assign day-6/7 objects to first heroes
# ─────────────────────────────────────────────────────────────────────────────

def greedy_hardest_first(sim, beam=40, verbose=False):
    """
    Objects sorted by difficulty: day DESC, then dist_from_depot DESC.
    Each hero picks greedily from this pre-ordered pool so that hard
    objects (day 7, remote) are consumed by early heroes who have full MP.
    """
    # Sort all objects: hardest first = latest day, then farthest from depot
    all_objs = sorted(
        sim.obj_day.keys(),
        key=lambda o: (-sim.obj_day[o], -sim.get_dist(0, o))
    )
    available = set(all_objs)
    hero_routes = {}

    def _score_hf(step, available, sim, hid, beam=25):
        ns = {"obj": step["obj"], "day": step["day"], "mp": step["mp"]}
        nearby = sorted([o for o in available if o != step["obj"]],
                        key=lambda o: sim.get_dist(step["obj"], o))[:beam]
        future = sum(1 for o in nearby
                     if sim.simulate_step(hid, ns, o)["reward"] > 0)
        # Slightly prefer harder (later) objects to keep clearing them
        return (sim.obj_day.get(step["obj"], 0) * 2
                - step["day_arrive"] * 0.5
                + step["mp"] * 0.001 + future * 8.0)

    for hid in range(1, 101):
        if not available:
            break
        state = {"obj": 0, "day": 1, "mp": sim.hero_mp[hid]}
        route = []
        while available:
            cands = [o for o in available if state["day"] <= sim.obj_day[o] <= 7]
            if not cands:
                break
            if len(cands) > beam:
                cands = sorted(cands, key=lambda o: sim.get_dist(state["obj"], o))[:beam]
            reachable = [sim.simulate_step(hid, state, o) for o in cands]
            reachable = [s for s in reachable if s["reward"] > 0 and s["day_arrive"] <= 7]
            if not reachable:
                break
            best = max(reachable, key=lambda s: _score_hf(s, available, sim, hid))
            route.append(best["obj"])
            available.discard(best["obj"])
            state = {"obj": best["obj"], "day": best["day"], "mp": best["mp"]}
        if not route:
            break
        hero_routes[hid] = route
        if verbose:
            days = [sim.obj_day[o] for o in route]
            print(f"  Hero {hid:3d}: {len(route):3d} objs "
                  f"days=[{min(days)}-{max(days)}] | pool: {len(available)}")

    return hero_routes

# ─────────────────────────────────────────────────────────────────────────────
# Compression — exact v1 logic
# ─────────────────────────────────────────────────────────────────────────────

def compression_phase(hero_routes, sim, verbose=False, tag="C"):
    changed = True
    while changed and hero_routes:
        changed = False
        max_id = max(hero_routes.keys())
        victim_objs = hero_routes[max_id][:]
        temp = _copy_routes(hero_routes)
        absorbed_all = True

        for obj in victim_objs:
            best_delta, best_hid, best_pos = -1, None, None
            for hid in sorted(temp.keys()):
                if hid == max_id:
                    continue
                cur_r = _route_reward(hid, temp[hid], sim)
                for pos in range(len(temp[hid]) + 1):
                    new_route = temp[hid][:pos] + [obj] + temp[hid][pos:]
                    if _obj_reward_in_route(hid, new_route, obj, sim) == 0:
                        continue
                    new_r = _route_reward(hid, new_route, sim)
                    delta = new_r - cur_r
                    if delta > best_delta:
                        best_delta = delta
                        best_hid = hid
                        best_pos = pos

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
                    lates = _count_lates(hero_routes, sim)
                    print(f"  {tag}: hero {max_id} → max {max(hero_routes)} "
                          f"| Δ {new_s-old_s:+,} | late={lates}")

    return hero_routes

# ─────────────────────────────────────────────────────────────────────────────
# SA
# ─────────────────────────────────────────────────────────────────────────────

class RewardCache:
    def __init__(self, hr, sim):
        self.sim = sim; self.hr = hr; self._c = {}
    def get(self, h):
        if h not in self._c:
            self._c[h] = _route_reward(h, self.hr.get(h, []), self.sim)
        return self._c[h]
    def inv(self, h): self._c.pop(h, None)
    def score(self):
        if not self.hr: return 0
        return sum(self.get(h) for h in self.hr) - max(self.hr) * HERO_COST
    def rr(self, h, r): return _route_reward(h, r, self.sim)


def _sa_delta(hr, cache, move, sim):
    k = move[0]; old_max = max(hr)
    if k == 'relocate':
        _, src, idx, dst, pos = move
        sr = hr.get(src, []); dr = hr.get(dst, [])
        if not sr or idx >= len(sr): return 0.0, False
        obj = sr[idx]
        ns = sr[:idx]+sr[idx+1:]; nd = dr[:pos]+[obj]+dr[pos:]
        if _obj_reward_in_route(dst, nd, obj, sim) == 0: return 0.0, False
        dr_ = (cache.rr(src,ns)-cache.get(src))+(cache.rr(dst,nd)-cache.get(dst))
        if not ns and src == old_max:
            rem = [h for h in hr if h != src]
            dh = (max(rem) if rem else 0) - old_max
            dr_ -= dh * HERO_COST
        return dr_, True
    elif k == 'swap':
        _, ha, ia, hb, ib = move
        ra = hr.get(ha,[]); rb = hr.get(hb,[])
        if ia >= len(ra) or ib >= len(rb): return 0.0, False
        nra = ra[:ia]+[rb[ib]]+ra[ia+1:]; nrb = rb[:ib]+[ra[ia]]+rb[ib+1:]
        if _obj_reward_in_route(ha,nra,rb[ib],sim)==0: return 0.0, False
        if _obj_reward_in_route(hb,nrb,ra[ia],sim)==0: return 0.0, False
        return (cache.rr(ha,nra)-cache.get(ha))+(cache.rr(hb,nrb)-cache.get(hb)), True
    elif k == '2opt':
        _, hid, i, j = move
        r = hr.get(hid,[])
        if j >= len(r) or i >= j: return 0.0, False
        nr = r[:i]+r[i:j+1][::-1]+r[j+1:]
        return cache.rr(hid,nr)-cache.get(hid), True
    return 0.0, False


def _sa_apply(hr, cache, move):
    k = move[0]
    if k == 'relocate':
        _, src, idx, dst, pos = move
        obj = hr[src].pop(idx); hr[dst].insert(pos, obj)
        cache.inv(src); cache.inv(dst)
        if not hr[src]: del hr[src]
    elif k == 'swap':
        _, ha, ia, hb, ib = move
        hr[ha][ia], hr[hb][ib] = hr[hb][ib], hr[ha][ia]
        cache.inv(ha); cache.inv(hb)
    elif k == '2opt':
        _, hid, i, j = move
        hr[hid][i:j+1] = hr[hid][i:j+1][::-1]
        cache.inv(hid)


def _rand_move(hr, rng):
    ids = list(hr.keys())
    if len(ids) < 2: return None
    max_id = max(ids)
    k = rng.choice(['relocate','relocate','relocate','swap','swap','2opt'])
    if k == 'relocate':
        w = [(h/max_id)**2 for h in ids]; tw = sum(w)
        rv = rng.random()*tw; cum = 0.0; src = ids[-1]
        for h, ww in zip(ids, w):
            cum += ww
            if rv <= cum: src = h; break
        lows = sorted(h for h in ids if h != src)
        if not lows: return None
        dst = rng.choice(lows[:max(1, len(lows)//3+1)])
        sr = hr[src]
        if sr:
            return ('relocate', src, rng.randrange(len(sr)),
                    dst, rng.randint(0, len(hr[dst])))
    elif k == 'swap':
        ha = rng.choice(ids); hb = rng.choice([h for h in ids if h!=ha])
        ra, rb = hr[ha], hr[hb]
        if ra and rb:
            return ('swap', ha, rng.randrange(len(ra)), hb, rng.randrange(len(rb)))
    elif k == '2opt':
        hid = rng.choice(ids); r = hr[hid]
        if len(r) >= 3:
            i = rng.randrange(len(r)-1)
            j = rng.randint(i+1, min(i+15, len(r)-1))
            return ('2opt', hid, i, j)
    return None


def sa_phase(hr, sim, n_iters=40_000, T_start=1500.0, T_end=0.5,
             seed=42, verbose=False):
    rng = random.Random(seed)
    cur = _copy_routes(hr); cache = RewardCache(cur, sim)
    cur_score = cache.score(); best = _copy_routes(cur); best_score = cur_score
    cooling = (T_end/T_start)**(1.0/max(1,n_iters))
    T = T_start; acc = imp = 0
    log_every = max(1, n_iters//5)
    for it in range(n_iters):
        move = _rand_move(cur, rng)
        if move is None: T *= cooling; continue
        d, ok = _sa_delta(cur, cache, move, sim)
        if not ok: T *= cooling; continue
        if d > 0 or rng.random() < math.exp(d/T):
            _sa_apply(cur, cache, move)
            cur_score += d; acc += 1
            if cur_score > best_score:
                best = _copy_routes(cur); best_score = cur_score; imp += 1
        T *= cooling
        if verbose and (it+1) % log_every == 0:
            print(f"      SA {it+1:5d}/{n_iters}  T={T:6.2f}  "
                  f"best={best_score:,}  max_hero={max(best) if best else 0}  imp={imp}")
    return best

# ─────────────────────────────────────────────────────────────────────────────
# Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def routes_to_df(hr):
    return pd.DataFrame(
        [{"hero_id": h, "object_id": o} for h in sorted(hr) for o in hr[h]],
        columns=["hero_id", "object_id"])


def solve(data_path="data/", out_path="solutions/submit.csv",
          sa_iters=40_000, seed=42, verbose=True):

    t0 = time.time()
    print("Loading data …")
    sim = HeroesSimulator(data_path)

    strategies = [
        ("Orig greedy (v1)",   lambda: greedy_orig(sim, beam=40, verbose=verbose)),
        ("Day-spread (2/day)", lambda: greedy_dayspread(sim, heroes_per_day=2,
                                                         day_bonus=25.0, beam=40,
                                                         verbose=verbose)),
        ("Day-spread (3/day)", lambda: greedy_dayspread(sim, heroes_per_day=3,
                                                         day_bonus=20.0, beam=40,
                                                         verbose=verbose)),
        ("Day-spread (4/day)", lambda: greedy_dayspread(sim, heroes_per_day=4,
                                                         day_bonus=30.0, beam=40,
                                                         verbose=verbose)),
        ("Hardest-first",      lambda: greedy_hardest_first(sim, beam=40,
                                                              verbose=verbose)),
    ]

    best_routes = None
    best_score = -999_999

    for name, greedy_fn in strategies:
        print(f"\n── Strategy: {name} ──")
        hr = greedy_fn()
        s0 = _stats(hr, sim, "After greedy")

        hr = compression_phase(hr, sim, verbose=verbose, tag="  C1")
        s1 = _stats(hr, sim, "After C1")

        hr = sa_phase(hr, sim, n_iters=sa_iters, T_start=1500, T_end=0.5,
                      seed=seed, verbose=verbose)
        _stats(hr, sim, "After SA")

        hr = compression_phase(hr, sim, verbose=verbose, tag="  C2")
        s_final = _stats(hr, sim, "After C2")

        if s_final > best_score:
            best_score = s_final
            best_routes = hr
            print(f"  ★ New best: {best_score:,}")

    # Final polish on winner
    print(f"\n── Final polish on best ({best_score:,}) ──")
    best_routes = sa_phase(best_routes, sim, n_iters=sa_iters,
                           T_start=800, T_end=0.5, seed=seed+99, verbose=verbose)
    best_routes = compression_phase(best_routes, sim, verbose=verbose, tag="  Cf")

    s_final = _total_score(best_routes, sim)
    n_h = max(best_routes)
    total_r = sum(_route_reward(h, r, sim) for h, r in best_routes.items())
    lates = _count_lates(best_routes, sim)
    submit = routes_to_df(best_routes)

    print(f"\n{'='*58}")
    print(f"  Objects   : {len(submit)} / {len(sim.obj_day)}")
    print(f"  On-time   : {len(submit)-lates}  (late: {lates})")
    print(f"  Max hero  : {n_h}")
    print(f"  Rewards   : {total_r:,}")
    print(f"  Hero cost : {n_h * HERO_COST:,}")
    print(f"  Score     : {s_final:,}")
    print(f"  Time      : {time.time()-t0:.1f}s")
    print(f"{'='*58}")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    submit.to_csv(out_path, index=False)
    print(f"\nSolution → {out_path}")
    return submit


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Heroes VRPTW Solver v11")
    ap.add_argument("--data",     default="data/")
    ap.add_argument("--out",      default="solutions/submit.csv")
    ap.add_argument("--sa-iters", type=int,   default=40_000)
    ap.add_argument("--seed",     type=int,   default=42)
    ap.add_argument("--quiet",    action="store_true")
    args = ap.parse_args()
    solve(data_path=args.data, out_path=args.out,
          sa_iters=args.sa_iters, seed=args.seed,
          verbose=not args.quiet)
