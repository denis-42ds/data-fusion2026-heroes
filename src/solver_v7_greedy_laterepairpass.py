"""
solver.py — Heroes VRPTW solver v7
─────────────────────────────────────────────────────────────────────────────
Root cause of all v2-v6 failures:

  Compression always sorted destinations by hero_id ascending, so hero 1
  absorbed the most objects (cheapest insertion cost = most reward retained).
  Result: hero 1 ends up with 49 objects across incompatible days → 21 lates.

  SA produced 0 improvements because move space was either over-constrained
  (v4/v5: all_ontime gate) or under-constrained (v3/v6: lates allowed but
  hero 1 becomes a dumping ground that only gets worse).

v7 key insight:
  Each victim object has a day_open. The only heroes that can absorb it
  WITHOUT timing conflicts are those that already visit nearby days.
  → Match objects to day-compatible heroes, not just "smallest hero_id".

v7 changes:
  1. Day-compatible compression
     For each victim object (day D), only consider destination heroes whose
     routes already contain objects of day D±1. Score destinations by
     day-compatibility first, reward-delta second.
     This prevents day-7 objects from being crammed into day-1/2 routes.

  2. Merge-then-reorder compression  
     Instead of inserting one object at a time, collect ALL victim objects,
     append them to destination route, then do a full greedy re-sort
     (nearest-neighbour per day group). Check the full merged route for
     all_ontime BEFORE committing. Discard merge if any late created.

  3. Compression victim ordering: smallest route first
     Heroes with 2-4 objects are easiest to absorb → try them before 
     heroes with 10+ objects. Frees up hero slots faster.

  4. SA remains score-delta (no all_ontime gate) but runs AFTER compression
     to polish, not before.

  5. Post-SA repair: for each late visit, swap it with an on-time object from
     another hero that serves the same day and is closer to that hero's path.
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
# Core helpers
# ─────────────────────────────────────────────────────────────────────────────

def _route_reward(hid: int, route: list, sim: HeroesSimulator) -> int:
    return sum(s["reward"] for s in sim.hero_journey(hid, route))

def _all_ontime(hid: int, route: list, sim: HeroesSimulator) -> bool:
    return all(s["reward"] > 0 for s in sim.hero_journey(hid, route))

def _total_score(hero_routes: dict, sim: HeroesSimulator) -> int:
    if not hero_routes:
        return 0
    total_r = sum(_route_reward(hid, r, sim) for hid, r in hero_routes.items())
    return total_r - max(hero_routes) * HERO_COST

def _copy_routes(hero_routes: dict) -> dict:
    return {k: v[:] for k, v in hero_routes.items()}

# ─────────────────────────────────────────────────────────────────────────────
# Route reorder: greedy nearest-neighbour per day group
# ─────────────────────────────────────────────────────────────────────────────

def _reorder_route(hid: int, route: list, sim: HeroesSimulator) -> list:
    if len(route) <= 1:
        return route
    by_day: dict = {}
    for obj in route:
        by_day.setdefault(sim.obj_day[obj], []).append(obj)
    new_route = []
    cur = 0
    for day in sorted(by_day.keys()):
        remaining = by_day[day][:]
        while remaining:
            nearest = min(remaining, key=lambda o: sim.get_dist(cur, o))
            new_route.append(nearest)
            remaining.remove(nearest)
            cur = nearest
    return new_route

# ─────────────────────────────────────────────────────────────────────────────
# Phase 1 — Greedy sequential construction
# ─────────────────────────────────────────────────────────────────────────────

def _look_ahead_score(step, available, sim, hid, beam=25):
    ns = {"obj": step["obj"], "day": step["day"], "mp": step["mp"]}
    nearby = sorted([o for o in available if o != step["obj"]],
                    key=lambda o: sim.get_dist(step["obj"], o))[:beam]
    future = sum(1 for o in nearby
                 if sim.simulate_step(hid, ns, o)["reward"] > 0)
    return -step["day_arrive"] * 1.5 + step["mp"] * 0.001 + future * 10.0

def build_hero_route(hid, available, sim, beam=40):
    state = {"obj": 0, "day": 1, "mp": sim.hero_mp[hid]}
    route = []
    while available:
        cur_day = state["day"]
        cands = [o for o in available if cur_day <= sim.obj_day[o] <= 7]
        if not cands:
            break
        if len(cands) > beam:
            cands = sorted(cands, key=lambda o: sim.get_dist(state["obj"], o))[:beam]
        reachable = [sim.simulate_step(hid, state, o) for o in cands]
        reachable = [s for s in reachable if s["reward"] > 0 and s["day_arrive"] <= 7]
        if not reachable:
            break
        best = max(reachable, key=lambda s: _look_ahead_score(s, available, sim, hid))
        route.append(best["obj"])
        available.discard(best["obj"])
        state = {"obj": best["obj"], "day": best["day"], "mp": best["mp"]}
    return route

def greedy_phase(sim, beam=40, verbose=True):
    available = set(sim.obj_day.keys())
    hero_routes = {}
    for hid in range(1, 101):
        if not available:
            break
        route = build_hero_route(hid, available, sim, beam=beam)
        if not route:
            if verbose:
                print(f"  Hero {hid:3d}: nothing reachable — stop.")
            break
        hero_routes[hid] = route
        if verbose:
            print(f"  Hero {hid:3d}: {len(route):3d} objs | pool: {len(available)}")
    return hero_routes

# ─────────────────────────────────────────────────────────────────────────────
# Phase 2 — Day-compatible merge compression
# ─────────────────────────────────────────────────────────────────────────────

def _day_compatibility(dst_route: list, obj: int, sim: HeroesSimulator) -> int:
    """
    Score how day-compatible `obj` is with `dst_route`.
    Higher = better match. Uses day_open proximity.
    """
    obj_day = sim.obj_day[obj]
    if not dst_route:
        return 0
    days_in_route = set(sim.obj_day[o] for o in dst_route)
    # +3 if exact day match, +1 if adjacent day, 0 otherwise
    if obj_day in days_in_route:
        return 3
    if (obj_day - 1) in days_in_route or (obj_day + 1) in days_in_route:
        return 1
    return 0


def _try_merge_all_ontime(hid: int, base_route: list,
                           new_objs: list, sim: HeroesSimulator):
    """
    Try to merge `new_objs` into `base_route` for hero `hid`.
    Strategy: append all new objects then reorder. Accept only if all_ontime.
    Returns merged route if feasible, else None.
    """
    combined = base_route + new_objs
    reordered = _reorder_route(hid, combined, sim)
    if _all_ontime(hid, reordered, sim):
        return reordered
    # Try without reorder (original order + appended)
    if _all_ontime(hid, combined, sim):
        return combined
    # Try inserting one-by-one in day order, keeping all_ontime
    route = base_route[:]
    sorted_new = sorted(new_objs, key=lambda o: sim.obj_day[o])
    for obj in sorted_new:
        placed = False
        best_r = _route_reward(hid, route, sim) - 1
        best_candidate = None
        for pos in range(len(route) + 1):
            candidate = route[:pos] + [obj] + route[pos:]
            if _all_ontime(hid, candidate, sim):
                r = _route_reward(hid, candidate, sim)
                if r > best_r:
                    best_r = r
                    best_candidate = candidate
                    placed = True
        if placed:
            route = best_candidate
        else:
            # Try with reorder after insert
            for pos in range(len(route) + 1):
                candidate = _reorder_route(hid, route[:pos] + [obj] + route[pos:], sim)
                if _all_ontime(hid, candidate, sim):
                    r = _route_reward(hid, candidate, sim)
                    if r > best_r:
                        best_r = r
                        best_candidate = candidate
                        placed = True
                        break
            if placed:
                route = best_candidate
            else:
                return None  # couldn't place this object without lates
    return route


def compression_phase(hero_routes: dict, sim: HeroesSimulator,
                      verbose: bool = True, tag: str = "Compress",
                      strict_ontime: bool = True) -> dict:
    """
    Eliminate heroes by merging their routes into lower-id heroes.

    strict_ontime=True:  only accept merges that produce 0 late visits
                         (correct approach; prevents hero-1 dumping problem)
    strict_ontime=False: accept if _total_score improves (v6 fallback,
                         used only when strict mode exhausted all options)

    Victim ordering: smallest route first (easiest to absorb).
    Destination selection: sorted by day-compatibility with victim's objects.
    """
    changed = True
    while changed and hero_routes:
        changed = False

        # Try victims smallest-route-first
        hero_ids_by_size = sorted(
            hero_routes.keys(),
            key=lambda h: (len(hero_routes[h]), h)
        )

        for victim_id in hero_ids_by_size:
            if victim_id not in hero_routes:
                continue
            victim_objs = hero_routes[victim_id][:]
            # Destinations: heroes with lower id only (tavern rule)
            dsts = [h for h in hero_routes if h < victim_id]
            if not dsts:
                continue

            # Score each destination by day-compatibility with victim objects
            def dst_compat(hid):
                compat = sum(_day_compatibility(hero_routes[hid], o, sim)
                             for o in victim_objs)
                return -compat  # sort ascending → most compatible first

            dsts_sorted = sorted(dsts, key=dst_compat)

            best_result = None
            best_dst = None
            best_score_delta = -1

            for dst in dsts_sorted:
                old_dst_r = _route_reward(dst, hero_routes[dst], sim)
                merged = _try_merge_all_ontime(dst, hero_routes[dst],
                                               victim_objs, sim)
                if merged is None:
                    continue
                new_dst_r = _route_reward(dst, merged, sim)
                score_delta = new_dst_r - old_dst_r
                if score_delta > best_score_delta:
                    best_score_delta = score_delta
                    best_result = merged
                    best_dst = dst

            if best_dst is not None:
                # Commit: check overall score
                temp = _copy_routes(hero_routes)
                temp[best_dst] = best_result
                del temp[victim_id]
                old_s = _total_score(hero_routes, sim)
                new_s = _total_score(temp, sim)

                if new_s >= old_s - 1:
                    hero_routes = temp
                    changed = True
                    if verbose:
                        print(f"  {tag}: eliminated hero {victim_id} → "
                              f"max {max(hero_routes)} | Δ {new_s-old_s:+,}")
                    break  # restart scan after any elimination

    return hero_routes

# ─────────────────────────────────────────────────────────────────────────────
# Phase 3 — Late repair: swap late objects to better-suited heroes
# ─────────────────────────────────────────────────────────────────────────────

def repair_lates(hero_routes: dict, sim: HeroesSimulator,
                 verbose: bool = True) -> dict:
    """
    For each late-visiting object, try to:
      a) move it to a different hero that visits its day_open (all_ontime kept)
      b) simply drop it from the route (free up timing for others)
    Accept if _total_score improves or stays same.
    """
    improved = True
    passes = 0
    while improved:
        improved = False
        passes += 1
        for hid in list(hero_routes.keys()):
            if hid not in hero_routes:
                continue
            journey = sim.hero_journey(hid, hero_routes[hid])
            late_objs = [s["obj"] for s in journey if s["reward"] == 0]
            if not late_objs:
                continue

            for obj in late_objs:
                obj_day = sim.obj_day[obj]
                idx = hero_routes[hid].index(obj)

                # Option A: remove from current route
                route_without = hero_routes[hid][:idx] + hero_routes[hid][idx+1:]
                r_without = _route_reward(hid, route_without, sim)
                r_with = _route_reward(hid, hero_routes[hid], sim)
                drop_delta = r_without - r_with  # usually 0 since late anyway

                best_delta = drop_delta
                best_action = ('drop', hid, route_without)

                # Option B: move to another hero that serves obj_day
                for dst in hero_routes:
                    if dst == hid:
                        continue
                    dst_days = set(sim.obj_day[o] for o in hero_routes[dst])
                    if obj_day not in dst_days and (obj_day-1) not in dst_days and \
                       (obj_day+1) not in dst_days:
                        continue  # day-incompatible, skip

                    dst_route = hero_routes[dst]
                    for pos in range(len(dst_route) + 1):
                        candidate = dst_route[:pos] + [obj] + dst_route[pos:]
                        reordered = _reorder_route(dst, candidate, sim)
                        for test_route in [candidate, reordered]:
                            if not _all_ontime(dst, test_route, sim):
                                continue
                            dst_r_new = _route_reward(dst, test_route, sim)
                            dst_r_old = _route_reward(dst, dst_route, sim)
                            delta = (dst_r_new - dst_r_old) + drop_delta
                            if delta > best_delta:
                                best_delta = delta
                                best_action = ('move', hid, route_without,
                                               dst, test_route)

                if best_delta >= 0 and best_action[0] != 'noop':
                    if best_action[0] == 'drop':
                        _, h, new_r = best_action
                        hero_routes[h] = new_r
                        if not hero_routes[h]:
                            del hero_routes[h]
                    else:
                        _, src, src_new, dst, dst_new = best_action
                        hero_routes[src] = src_new
                        hero_routes[dst] = dst_new
                        if not hero_routes[src]:
                            del hero_routes[src]
                    improved = True

    if verbose:
        total_lates = sum(
            1 for hid, r in hero_routes.items()
            for s in sim.hero_journey(hid, r) if s["reward"] == 0
        )
        print(f"  Repair: {passes} pass(es), {total_lates} late(s) remaining.")
    return hero_routes

# ─────────────────────────────────────────────────────────────────────────────
# Phase 4 — Simulated Annealing (score-delta, no all_ontime gate)
# ─────────────────────────────────────────────────────────────────────────────

class RewardCache:
    def __init__(self, hero_routes, sim):
        self.sim = sim
        self.hero_routes = hero_routes
        self._cache = {}

    def get(self, hid):
        if hid not in self._cache:
            self._cache[hid] = _route_reward(hid, self.hero_routes.get(hid, []), self.sim)
        return self._cache[hid]

    def invalidate(self, hid):
        self._cache.pop(hid, None)

    def total_score(self):
        if not self.hero_routes:
            return 0
        return sum(self.get(h) for h in self.hero_routes) - max(self.hero_routes) * HERO_COST

    def reward_for_route(self, hid, route):
        return _route_reward(hid, route, self.sim)


def _sa_delta_relocate(hero_routes, cache, src, idx, dst, pos, sim):
    sr = hero_routes.get(src, [])
    dr = hero_routes.get(dst, [])
    if not sr or idx >= len(sr):
        return 0.0, False
    obj = sr[idx]
    new_src = sr[:idx] + sr[idx+1:]
    new_dst = dr[:pos] + [obj] + dr[pos:]
    delta_r = (
        (cache.reward_for_route(src, new_src) - cache.get(src)) +
        (cache.reward_for_route(dst, new_dst) - cache.get(dst))
    )
    old_max = max(hero_routes)
    if not new_src and src == old_max:
        remaining = [h for h in hero_routes if h != src]
        new_max = max(remaining) if remaining else 0
        delta_h = (new_max - old_max) * HERO_COST
    else:
        delta_h = 0
    return delta_r - delta_h, True


def _sa_delta_swap(hero_routes, cache, ha, ia, hb, ib, sim):
    ra = hero_routes.get(ha, [])
    rb = hero_routes.get(hb, [])
    if ia >= len(ra) or ib >= len(rb):
        return 0.0, False
    new_ra = ra[:ia] + [rb[ib]] + ra[ia+1:]
    new_rb = rb[:ib] + [ra[ia]] + rb[ib+1:]
    delta_r = (
        (cache.reward_for_route(ha, new_ra) - cache.get(ha)) +
        (cache.reward_for_route(hb, new_rb) - cache.get(hb))
    )
    return delta_r, True


def _sa_delta_2opt(hero_routes, cache, hid, i, j, sim):
    route = hero_routes.get(hid, [])
    if j >= len(route) or i >= j:
        return 0.0, False
    new_route = route[:i] + route[i:j+1][::-1] + route[j+1:]
    return cache.reward_for_route(hid, new_route) - cache.get(hid), True


def _sa_apply(hero_routes, cache, move):
    kind = move[0]
    if kind == 'relocate':
        _, src, idx, dst, pos = move
        obj = hero_routes[src].pop(idx)
        hero_routes[dst].insert(pos, obj)
        cache.invalidate(src); cache.invalidate(dst)
        if not hero_routes[src]:
            del hero_routes[src]
    elif kind == 'swap':
        _, ha, ia, hb, ib = move
        hero_routes[ha][ia], hero_routes[hb][ib] = (
            hero_routes[hb][ib], hero_routes[ha][ia])
        cache.invalidate(ha); cache.invalidate(hb)
    elif kind == '2opt':
        _, hid, i, j = move
        hero_routes[hid][i:j+1] = hero_routes[hid][i:j+1][::-1]
        cache.invalidate(hid)


def _sa_random_move(hero_routes, rng):
    hero_ids = list(hero_routes.keys())
    if len(hero_ids) < 2:
        return None
    max_id = max(hero_ids)
    kind = rng.choice(['relocate', 'relocate', 'swap', 'swap', '2opt'])

    if kind == 'relocate':
        weights = [(hid / max_id) ** 2 for hid in hero_ids]
        total_w = sum(weights)
        r = rng.random() * total_w
        cumw, src = 0.0, hero_ids[-1]
        for hid, w in zip(hero_ids, weights):
            cumw += w
            if r <= cumw:
                src = hid; break
        low_ids = sorted([h for h in hero_ids if h != src])
        dst = rng.choice(low_ids[:max(1, len(low_ids) // 3 + 1)])
        sr = hero_routes[src]
        if sr:
            return ('relocate', src, rng.randrange(len(sr)),
                    dst, rng.randint(0, len(hero_routes[dst])))
    elif kind == 'swap':
        ha = rng.choice(hero_ids)
        hb = rng.choice([h for h in hero_ids if h != ha])
        ra, rb = hero_routes[ha], hero_routes[hb]
        if ra and rb:
            return ('swap', ha, rng.randrange(len(ra)), hb, rng.randrange(len(rb)))
    elif kind == '2opt':
        hid = rng.choice(hero_ids)
        route = hero_routes[hid]
        if len(route) >= 3:
            i = rng.randrange(len(route) - 1)
            j = rng.randint(i + 1, min(i + 15, len(route) - 1))
            return ('2opt', hid, i, j)
    return None


def sa_phase(hero_routes, sim, n_iters=80_000, T_start=2000.0,
             T_end=0.5, seed=42, verbose=True):
    rng = random.Random(seed)
    current = _copy_routes(hero_routes)
    cache = RewardCache(current, sim)
    current_score = cache.total_score()
    best = _copy_routes(current)
    best_score = current_score
    cooling = (T_end / T_start) ** (1.0 / n_iters)
    T = T_start
    accepted = improved = 0
    log_every = max(1, n_iters // 10)

    for it in range(n_iters):
        move = _sa_random_move(current, rng)
        if move is None:
            T *= cooling; continue
        kind = move[0]
        if kind == 'relocate':
            delta, ok = _sa_delta_relocate(current, cache, *move[1:], sim)
        elif kind == 'swap':
            delta, ok = _sa_delta_swap(current, cache, *move[1:], sim)
        elif kind == '2opt':
            delta, ok = _sa_delta_2opt(current, cache, *move[1:], sim)
        else:
            T *= cooling; continue
        if not ok:
            T *= cooling; continue
        if delta > 0 or rng.random() < math.exp(delta / T):
            _sa_apply(current, cache, move)
            current_score += delta
            accepted += 1
            if current_score > best_score:
                best = _copy_routes(current)
                best_score = current_score
                improved += 1
        T *= cooling
        if verbose and (it + 1) % log_every == 0:
            print(f"    iter {it+1:6d}/{n_iters}  T={T:7.2f}  "
                  f"best={best_score:,}  "
                  f"max_hero={max(best) if best else 0}  "
                  f"acc={100*accepted/(it+1):.1f}%  new_best={improved}")
    return best

# ─────────────────────────────────────────────────────────────────────────────
# Output + pipeline
# ─────────────────────────────────────────────────────────────────────────────

def routes_to_df(hero_routes):
    rows = [{"hero_id": hid, "object_id": obj}
            for hid in sorted(hero_routes)
            for obj in hero_routes[hid]]
    return pd.DataFrame(rows, columns=["hero_id", "object_id"])


def solve(data_path="data/", out_path="solutions/submit.csv",
          sa_iters=80_000, sa_T0=2000.0, sa_Tend=0.5,
          seed=42, verbose=True):

    t0 = time.time()
    print("Loading data …")
    sim = HeroesSimulator(data_path)

    print("\n[Phase 1] Greedy sequential construction …")
    hero_routes = greedy_phase(sim, beam=40, verbose=verbose)
    s1 = _total_score(hero_routes, sim)
    print(f"\n  Greedy       : {s1:>10,}  (max hero {max(hero_routes)})")

    print("\n[Phase 2] Day-compatible merge compression …")
    hero_routes = compression_phase(hero_routes, sim, verbose=verbose, tag="P2")
    s2 = _total_score(hero_routes, sim)
    lates2 = sum(1 for hid, r in hero_routes.items()
                 for s in sim.hero_journey(hid, r) if s["reward"] == 0)
    print(f"\n  After P2     : {s2:>10,}  (max hero {max(hero_routes)})  "
          f"Δ {s2-s1:+,}  late={lates2}")

    print("\n[Phase 3] Late repair …")
    hero_routes = repair_lates(hero_routes, sim, verbose=verbose)
    s3 = _total_score(hero_routes, sim)
    print(f"\n  After repair : {s3:>10,}  (max hero {max(hero_routes)})  Δ {s3-s2:+,}")

    print(f"\n[Phase 4] Simulated Annealing ({sa_iters:,} iters) …")
    hero_routes = sa_phase(hero_routes, sim, n_iters=sa_iters,
                           T_start=sa_T0, T_end=sa_Tend,
                           seed=seed, verbose=verbose)
    s4 = _total_score(hero_routes, sim)
    print(f"\n  After SA     : {s4:>10,}  (max hero {max(hero_routes)})  Δ {s4-s3:+,}")

    print("\n[Phase 5] Final compression …")
    hero_routes = compression_phase(hero_routes, sim, verbose=verbose, tag="P5")
    s5 = _total_score(hero_routes, sim)

    n_h = max(hero_routes)
    total_r = sum(_route_reward(h, r, sim) for h, r in hero_routes.items())
    late_final = sum(1 for hid, r in hero_routes.items()
                     for s in sim.hero_journey(hid, r) if s["reward"] == 0)
    submit = routes_to_df(hero_routes)

    print(f"\n{'='*58}")
    print(f"  Objects   : {len(submit)} / {len(sim.obj_day)}")
    print(f"  On-time   : {len(submit) - late_final}  (late: {late_final})")
    print(f"  Max hero  : {n_h}")
    print(f"  Rewards   : {total_r:,}")
    print(f"  Hero cost : {n_h * HERO_COST:,}")
    print(f"  Score     : {s5:,}")
    print(f"  Time      : {time.time()-t0:.1f}s")
    print(f"{'='*58}")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    submit.to_csv(out_path, index=False)
    print(f"\nSolution → {out_path}")
    return submit


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Heroes VRPTW Solver v7")
    ap.add_argument("--data",     default="data/")
    ap.add_argument("--out",      default="solutions/submit.csv")
    ap.add_argument("--sa-iters", type=int,   default=80_000)
    ap.add_argument("--sa-T0",    type=float, default=2000.0)
    ap.add_argument("--sa-Tend",  type=float, default=0.5)
    ap.add_argument("--seed",     type=int,   default=42)
    ap.add_argument("--quiet",    action="store_true")
    args = ap.parse_args()
    solve(data_path=args.data, out_path=args.out,
          sa_iters=args.sa_iters, sa_T0=args.sa_T0, sa_Tend=args.sa_Tend,
          seed=args.seed, verbose=not args.quiet)
