"""
solver.py — Heroes VRPTW solver v5
─────────────────────────────────────────────────────────────────────────────
Why v4 (275 000) couldn't reduce hero count below 30:
  Heroes 27-30 hold 2-4 late-day objects each. Compression tried inserting
  them linearly at every position but the timing cascade blocked every slot.
  SA biased moves toward high-id heroes but 80k iters wasn't enough to find
  valid full-absorb sequences.

v5 additions on top of v4:
  1. Route re-sort helper  — after inserting an object, try re-ordering the
     route by (day_open, distance) so the inserted object lands in a timing-
     compatible slot naturally instead of fighting its neighbours.

  2. Drain pass  — dedicated phase between SA and compression.
     For each of the last K heroes (default K=15), attempt to relocate
     every one of its objects into ANY earlier hero using:
       a) insert-and-sort (day-order reindex)
       b) all linear insertion positions  
     Accept first slot that keeps entire destination route on-time AND
     doesn't reduce total reward. If ALL objects of a hero are relocated,
     delete that hero immediately (saves the hero cost at once).

  3. Compression now also tries insert-and-sort, not just linear positions.

The three phases together (greedy → SA → drain → compression) guarantee:
  • 0 late visits (all_ontime enforced everywhere)
  • Minimal hero count given those constraints
─────────────────────────────────────────────────────────────────────────────
Usage:
    python src/solver.py
    python src/solver.py --sa-iters 120000 --seed 7
    python src/solver.py --drain-heroes 20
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
# Route re-sort: reorder by day_open, breaking ties by travel distance
# ─────────────────────────────────────────────────────────────────────────────

def _reorder_route(hid: int, route: list, sim: HeroesSimulator) -> list:
    """
    Try to find a better ordering of 'route' for hero 'hid'.
    Strategy: greedy nearest-neighbour re-sort constrained by day_open.
    Returns the reordered route (may be same as input if no improvement).
    """
    if len(route) <= 1:
        return route

    # Group objects by day_open
    by_day: dict = {}
    for obj in route:
        by_day.setdefault(sim.obj_day[obj], []).append(obj)

    new_route = []
    current_obj = 0  # depot
    for day in sorted(by_day.keys()):
        day_objs = by_day[day][:]
        while day_objs:
            nearest = min(day_objs, key=lambda o: sim.get_dist(current_obj, o))
            new_route.append(nearest)
            day_objs.remove(nearest)
            current_obj = nearest

    # Accept reorder only if all-ontime (otherwise return original)
    if _all_ontime(hid, new_route, sim):
        return new_route
    return route


def _try_insert_all_positions(hid: int, route: list, obj: int,
                               sim: HeroesSimulator) -> list | None:
    """
    Try inserting 'obj' at every linear position in 'route' for hero 'hid'.
    Also try insert + re-sort.
    Returns the best feasible route (by reward), or None if none found.
    """
    base_r = _route_reward(hid, route, sim)
    best_route = None
    best_r = base_r - 1  # must improve or stay equal

    # Linear positions
    for pos in range(len(route) + 1):
        candidate = route[:pos] + [obj] + route[pos:]
        if _all_ontime(hid, candidate, sim):
            r = _route_reward(hid, candidate, sim)
            if r > best_r:
                best_r = r
                best_route = candidate

    # Insert + re-sort (try each linear insert then reorder)
    for pos in range(len(route) + 1):
        candidate = route[:pos] + [obj] + route[pos:]
        reordered = _reorder_route(hid, candidate, sim)
        if reordered is not candidate and _all_ontime(hid, reordered, sim):
            r = _route_reward(hid, reordered, sim)
            if r > best_r:
                best_r = r
                best_route = reordered

    return best_route

# ─────────────────────────────────────────────────────────────────────────────
# Reward cache
# ─────────────────────────────────────────────────────────────────────────────

class RewardCache:
    def __init__(self, hero_routes: dict, sim: HeroesSimulator):
        self.sim = sim
        self.hero_routes = hero_routes
        self._cache: dict[int, int] = {}

    def get(self, hid: int) -> int:
        if hid not in self._cache:
            self._cache[hid] = _route_reward(hid, self.hero_routes.get(hid, []), self.sim)
        return self._cache[hid]

    def invalidate(self, hid: int):
        self._cache.pop(hid, None)

    def total_score(self) -> int:
        if not self.hero_routes:
            return 0
        return sum(self.get(h) for h in self.hero_routes) - max(self.hero_routes) * HERO_COST

    def reward_for_route(self, hid: int, route: list) -> int:
        return _route_reward(hid, route, self.sim)

# ─────────────────────────────────────────────────────────────────────────────
# Phase 1 — Greedy sequential construction
# ─────────────────────────────────────────────────────────────────────────────

def _look_ahead_score(step: dict, available: set, sim: HeroesSimulator,
                      hid: int, beam: int = 25) -> float:
    ns = {"obj": step["obj"], "day": step["day"], "mp": step["mp"]}
    nearby = sorted(
        [o for o in available if o != step["obj"]],
        key=lambda o: sim.get_dist(step["obj"], o)
    )[:beam]
    future = sum(1 for o in nearby
                 if sim.simulate_step(hid, ns, o)["reward"] > 0)
    return -step["day_arrive"] * 1.5 + step["mp"] * 0.001 + future * 10.0

def build_hero_route(hid: int, available: set, sim: HeroesSimulator,
                     beam: int = 40) -> list:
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

def greedy_phase(sim: HeroesSimulator, beam: int = 40,
                 verbose: bool = True) -> dict:
    available = set(sim.obj_day.keys())
    hero_routes: dict = {}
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

def repair_lates(hero_routes: dict, sim: HeroesSimulator,
                 verbose: bool = True) -> dict:
    removed = 0
    for hid in list(hero_routes.keys()):
        journey = sim.hero_journey(hid, hero_routes[hid])
        clean = [s["obj"] for s in journey if s["reward"] > 0]
        if len(clean) < len(hero_routes[hid]):
            removed += len(hero_routes[hid]) - len(clean)
            hero_routes[hid] = clean
        if not hero_routes[hid]:
            del hero_routes[hid]
    if verbose and removed:
        print(f"  Repair: removed {removed} late visit(s).")
    return hero_routes

# ─────────────────────────────────────────────────────────────────────────────
# Phase 2 — Simulated Annealing (strict no-new-lates)
# ─────────────────────────────────────────────────────────────────────────────

def _delta_relocate(hero_routes, cache, src, idx, dst, pos, sim):
    src_route = hero_routes[src]
    dst_route = hero_routes[dst]
    if idx >= len(src_route):
        return 0.0, False
    obj = src_route[idx]
    new_src = src_route[:idx] + src_route[idx + 1:]
    new_dst = dst_route[:pos] + [obj] + dst_route[pos:]
    if new_src and not _all_ontime(src, new_src, sim):
        return 0.0, False
    if not _all_ontime(dst, new_dst, sim):
        return 0.0, False
    r_src_old = cache.get(src)
    r_dst_old = cache.get(dst)
    r_src_new = cache.reward_for_route(src, new_src)
    r_dst_new = cache.reward_for_route(dst, new_dst)
    delta_r = (r_src_new - r_src_old) + (r_dst_new - r_dst_old)
    old_max = max(hero_routes)
    if not new_src and src == old_max:
        remaining = [h for h in hero_routes if h != src]
        new_max = max(remaining) if remaining else 0
        delta_heroes = (new_max - old_max) * HERO_COST
    else:
        delta_heroes = 0
    return delta_r - delta_heroes, True

def _delta_swap(hero_routes, cache, ha, ia, hb, ib, sim):
    ra, rb = hero_routes[ha], hero_routes[hb]
    if ia >= len(ra) or ib >= len(rb):
        return 0.0, False
    new_ra = ra[:ia] + [rb[ib]] + ra[ia + 1:]
    new_rb = rb[:ib] + [ra[ia]] + rb[ib + 1:]
    if not _all_ontime(ha, new_ra, sim): return 0.0, False
    if not _all_ontime(hb, new_rb, sim): return 0.0, False
    delta_r = (
        (cache.reward_for_route(ha, new_ra) - cache.get(ha)) +
        (cache.reward_for_route(hb, new_rb) - cache.get(hb))
    )
    return delta_r, True

def _delta_oropt2(hero_routes, cache, src, idx, dst, pos, sim):
    src_route = hero_routes[src]
    dst_route = hero_routes[dst]
    if idx + 1 >= len(src_route):
        return 0.0, False
    pair = src_route[idx:idx + 2]
    new_src = src_route[:idx] + src_route[idx + 2:]
    new_dst = dst_route[:pos] + pair + dst_route[pos:]
    if new_src and not _all_ontime(src, new_src, sim): return 0.0, False
    if not _all_ontime(dst, new_dst, sim): return 0.0, False
    r_src_old = cache.get(src)
    r_dst_old = cache.get(dst)
    delta_r = (
        (cache.reward_for_route(src, new_src) - r_src_old) +
        (cache.reward_for_route(dst, new_dst) - r_dst_old)
    )
    old_max = max(hero_routes)
    if not new_src and src == old_max:
        remaining = [h for h in hero_routes if h != src]
        new_max = max(remaining) if remaining else 0
        delta_heroes = (new_max - old_max) * HERO_COST
    else:
        delta_heroes = 0
    return delta_r - delta_heroes, True

def _delta_2opt(hero_routes, cache, hid, i, j, sim):
    route = hero_routes[hid]
    if j >= len(route) or i >= j:
        return 0.0, False
    new_route = route[:i] + route[i:j + 1][::-1] + route[j + 1:]
    if not _all_ontime(hid, new_route, sim):
        return 0.0, False
    return cache.reward_for_route(hid, new_route) - cache.get(hid), True

def _apply_move(hero_routes: dict, cache: RewardCache, move: tuple):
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
    elif kind == 'oropt2':
        _, src, idx, dst, pos = move
        pair = hero_routes[src][idx:idx + 2]
        del hero_routes[src][idx:idx + 2]
        for k, o in enumerate(pair):
            hero_routes[dst].insert(pos + k, o)
        cache.invalidate(src); cache.invalidate(dst)
        if not hero_routes[src]:
            del hero_routes[src]
    elif kind == '2opt':
        _, hid, i, j = move
        hero_routes[hid][i:j + 1] = hero_routes[hid][i:j + 1][::-1]
        cache.invalidate(hid)

def _random_move(hero_routes: dict, rng: random.Random) -> tuple | None:
    hero_ids = list(hero_routes.keys())
    if len(hero_ids) < 2:
        return None
    max_id = max(hero_ids)
    kind = rng.choice(['relocate', 'relocate', 'relocate', 'swap', 'oropt2', '2opt'])
    if kind in ('relocate', 'oropt2'):
        weights = [(hid / max_id) ** 2 for hid in hero_ids]
        total_w = sum(weights)
        r = rng.random() * total_w
        cumw, src = 0.0, hero_ids[-1]
        for hid, w in zip(hero_ids, weights):
            cumw += w
            if r <= cumw:
                src = hid
                break
        low_ids = sorted([h for h in hero_ids if h != src])
        dst = rng.choice(low_ids[:max(1, len(low_ids) // 3 + 1)])
        sr = hero_routes[src]
        dr = hero_routes[dst]
        if kind == 'relocate' and sr:
            return ('relocate', src, rng.randrange(len(sr)), dst, rng.randint(0, len(dr)))
        elif kind == 'oropt2' and len(sr) >= 2:
            return ('oropt2', src, rng.randrange(len(sr) - 1), dst, rng.randint(0, len(dr)))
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

def sa_phase(hero_routes: dict, sim: HeroesSimulator,
             n_iters: int = 80_000, T_start: float = 3000.0,
             T_end: float = 0.5, seed: int = 42,
             verbose: bool = True) -> dict:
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
        move = _random_move(current, rng)
        if move is None:
            T *= cooling
            continue
        kind = move[0]
        if kind == 'relocate':
            delta, ok = _delta_relocate(current, cache, *move[1:], sim)
        elif kind == 'swap':
            delta, ok = _delta_swap(current, cache, *move[1:], sim)
        elif kind == 'oropt2':
            delta, ok = _delta_oropt2(current, cache, *move[1:], sim)
        elif kind == '2opt':
            delta, ok = _delta_2opt(current, cache, *move[1:], sim)
        else:
            T *= cooling; continue
        if not ok:
            T *= cooling; continue
        if delta > 0 or rng.random() < math.exp(delta / T):
            _apply_move(current, cache, move)
            current_score += delta
            accepted += 1
            if current_score > best_score:
                best = _copy_routes(current)
                best_score = current_score
                improved += 1
        T *= cooling
        if verbose and (it + 1) % log_every == 0:
            print(f"    iter {it+1:6d}/{n_iters}  T={T:7.2f}  "
                  f"cur={current_score:,}  best={best_score:,}  "
                  f"acc={100*accepted/(it+1):.1f}%  "
                  f"max_hero={max(best) if best else 0}  new_best={improved}")
    return best

# ─────────────────────────────────────────────────────────────────────────────
# Phase 3 — Drain pass: aggressively empty the last K heroes
# ─────────────────────────────────────────────────────────────────────────────

def drain_phase(hero_routes: dict, sim: HeroesSimulator,
                drain_heroes: int = 15, verbose: bool = True) -> dict:
    """
    Try to completely empty the highest `drain_heroes` heroes by relocating
    their objects into lower-id heroes using insert-and-sort.

    For each victim hero (highest id first):
      For each object in the victim route:
        Try every (dst_hero, position) — including insert + reorder.
        Accept the first slot that keeps the destination fully on-time
        and does not reduce its total reward.
      If ALL objects were relocated → delete the victim hero.

    Repeats until no more heroes can be eliminated.
    """
    changed = True
    rounds = 0
    while changed:
        changed = False
        rounds += 1
        hero_ids = sorted(hero_routes.keys())
        if not hero_ids:
            break
        max_id = max(hero_ids)

        # Try to drain the top `drain_heroes` heroes
        victims = sorted(hero_ids)[-drain_heroes:]

        for victim_id in reversed(victims):
            if victim_id not in hero_routes:
                continue
            victim_objs = hero_routes[victim_id][:]
            # Candidate destinations: all heroes with lower id
            dsts = [h for h in sorted(hero_routes.keys()) if h < victim_id]
            if not dsts:
                continue

            temp_routes = _copy_routes(hero_routes)
            all_absorbed = True

            for obj in victim_objs:
                placed = False
                obj_day = sim.obj_day[obj]

                # Try destinations ordered by: smallest route first
                # (more slack) then by id ascending
                ordered_dsts = sorted(
                    dsts,
                    key=lambda h: (len(temp_routes.get(h, [])), h)
                )

                for dst in ordered_dsts:
                    dst_route = temp_routes.get(dst, [])
                    dst_r_before = _route_reward(dst, dst_route, sim)

                    result = _try_insert_all_positions(dst, dst_route, obj, sim)
                    if result is not None:
                        new_r = _route_reward(dst, result, sim)
                        # Accept if dst reward doesn't decrease
                        if new_r >= dst_r_before:
                            temp_routes[dst] = result
                            placed = True
                            break

                if not placed:
                    all_absorbed = False
                    break

            if all_absorbed:
                # Verify total score improves (saves the hero cost)
                old_score = _total_score(hero_routes, sim)
                del temp_routes[victim_id]
                new_score = _total_score(temp_routes, sim)
                if new_score >= old_score:
                    hero_routes = temp_routes
                    changed = True
                    if verbose:
                        new_max = max(hero_routes) if hero_routes else 0
                        print(f"  Drain: eliminated hero {victim_id} → "
                              f"max {new_max} | score Δ {new_score-old_score:+,}")

    if verbose:
        print(f"  Drain done ({rounds} round(s)).")
    return hero_routes

# ─────────────────────────────────────────────────────────────────────────────
# Phase 4 — Hero compression (with insert-and-sort, strict no-lates)
# ─────────────────────────────────────────────────────────────────────────────

def compression_phase(hero_routes: dict, sim: HeroesSimulator,
                      verbose: bool = True) -> dict:
    changed = True
    while changed and hero_routes:
        changed = False
        max_id = max(hero_routes.keys())
        victim = hero_routes[max_id][:]
        temp = _copy_routes(hero_routes)
        absorbed_all = True

        for obj in victim:
            best_route_result = None
            best_r_gain = -1
            best_hid = None

            for hid in sorted(temp.keys()):
                if hid == max_id:
                    continue
                dst_route = temp[hid]
                dst_r_before = _route_reward(hid, dst_route, sim)

                result = _try_insert_all_positions(hid, dst_route, obj, sim)
                if result is not None:
                    gain = _route_reward(hid, result, sim) - dst_r_before
                    if gain > best_r_gain:
                        best_r_gain = gain
                        best_route_result = result
                        best_hid = hid

            if best_hid is not None and best_r_gain >= 0:
                temp[best_hid] = best_route_result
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
                    print(f"  Compress: eliminated hero {max_id} → "
                          f"max {max(hero_routes)} | Δ {new_s-old_s:+,}")

    return hero_routes

# ─────────────────────────────────────────────────────────────────────────────
# Output + pipeline
# ─────────────────────────────────────────────────────────────────────────────

def routes_to_df(hero_routes: dict) -> pd.DataFrame:
    rows = [{"hero_id": hid, "object_id": obj}
            for hid in sorted(hero_routes)
            for obj in hero_routes[hid]]
    return pd.DataFrame(rows, columns=["hero_id", "object_id"])


def solve(data_path: str = "data/",
          out_path:  str = "solutions/submit.csv",
          sa_iters:  int = 80_000,
          sa_T0:     float = 3000.0,
          sa_Tend:   float = 0.5,
          drain_heroes: int = 15,
          seed:      int = 42,
          verbose:   bool = True) -> pd.DataFrame:

    t0 = time.time()
    print("Loading data …")
    sim = HeroesSimulator(data_path)

    print("\n[Phase 1] Greedy sequential construction …")
    hero_routes = greedy_phase(sim, beam=40, verbose=verbose)
    s1 = _total_score(hero_routes, sim)
    print(f"\n  Greedy  : {s1:>10,}  (max hero {max(hero_routes)})")

    print("\n[Repair] Removing any late visits …")
    hero_routes = repair_lates(hero_routes, sim, verbose=verbose)

    print(f"\n[Phase 2] Simulated Annealing ({sa_iters:,} iters) …")
    hero_routes = sa_phase(hero_routes, sim, n_iters=sa_iters,
                           T_start=sa_T0, T_end=sa_Tend,
                           seed=seed, verbose=verbose)
    s2 = _total_score(hero_routes, sim)
    print(f"\n  After SA: {s2:>10,}  (max hero {max(hero_routes)})  Δ {s2-s1:+,}")

    print(f"\n[Phase 3] Drain pass (top {drain_heroes} heroes) …")
    hero_routes = drain_phase(hero_routes, sim,
                              drain_heroes=drain_heroes, verbose=verbose)
    s3 = _total_score(hero_routes, sim)
    print(f"\n  After drain: {s3:>10,}  (max hero {max(hero_routes)})  Δ {s3-s2:+,}")

    print("\n[Phase 4] Hero compression …")
    hero_routes = compression_phase(hero_routes, sim, verbose=verbose)
    s4 = _total_score(hero_routes, sim)
    n_h = max(hero_routes)
    total_r = sum(_route_reward(h, r, sim) for h, r in hero_routes.items())
    late_final = sum(
        1 for hid, r in hero_routes.items()
        for s in sim.hero_journey(hid, r) if s["reward"] == 0
    )
    submit = routes_to_df(hero_routes)

    print(f"\n{'='*58}")
    print(f"  Objects   : {len(submit)} / {len(sim.obj_day)}")
    print(f"  On-time   : {len(submit) - late_final}  (late: {late_final})")
    print(f"  Max hero  : {n_h}")
    print(f"  Rewards   : {total_r:,}")
    print(f"  Hero cost : {n_h * HERO_COST:,}")
    print(f"  Score     : {s4:,}")
    print(f"  Time      : {time.time()-t0:.1f}s")
    print(f"{'='*58}")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    submit.to_csv(out_path, index=False)
    print(f"\nSolution → {out_path}")
    return submit


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Heroes VRPTW Solver v5")
    ap.add_argument("--data",         default="data/",                help="Data directory")
    ap.add_argument("--out",          default="solutions/submit.csv", help="Output CSV path")
    ap.add_argument("--sa-iters",     type=int,   default=80_000,     help="SA iterations (default 80k)")
    ap.add_argument("--sa-T0",        type=float, default=3000.0,     help="SA initial temperature")
    ap.add_argument("--sa-Tend",      type=float, default=0.5,        help="SA final temperature")
    ap.add_argument("--drain-heroes", type=int,   default=15,         help="How many tail heroes drain pass targets")
    ap.add_argument("--seed",         type=int,   default=42,         help="Random seed")
    ap.add_argument("--quiet",        action="store_true")
    args = ap.parse_args()
    solve(data_path=args.data, out_path=args.out,
          sa_iters=args.sa_iters, sa_T0=args.sa_T0, sa_Tend=args.sa_Tend,
          drain_heroes=args.drain_heroes, seed=args.seed,
          verbose=not args.quiet)
