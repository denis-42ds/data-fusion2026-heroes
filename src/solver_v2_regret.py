"""
solver.py — Heroes VRPTW solver v2
─────────────────────────────────────────────────────────────────────────────
Improvements over v1 (282 000):

  Phase 1  Regret-based parallel construction
           Instead of building one hero at a time, we maintain *all* partial
           routes simultaneously. At each step we compute for every unassigned
           object:
             regret = second_best_hero_cost − best_hero_cost
           and assign the object with the highest regret first. This ensures
           "hard" objects (day-7, remote, few viable heroes) are placed before
           "easy" ones and don't end up stranded.

  Phase 2  Simulated Annealing local search
           Accepts worsening moves with prob exp(−|Δ|/T) to escape local
           optima. Four move types per iteration (chosen randomly):
             • Relocate  – move one object from route A → route B
             • Swap      – exchange one object between route A and route B
             • Or-opt-2  – move two consecutive objects from A → B
             • Intra-2-opt – reverse a segment within one route
           Best solution seen is always preserved.

  Phase 3  Hero compression (same as v1, still beneficial after SA)
─────────────────────────────────────────────────────────────────────────────
Usage:
    python src/solver.py
    python src/solver.py --data data/ --out solutions/submit.csv
    python src/solver.py --sa-iters 80000   # more SA budget
"""

import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from simulator import HeroesSimulator, HERO_COST

# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────────────────

def _route_reward(hero_id: int, route: list, sim: HeroesSimulator) -> int:
    return sum(s["reward"] for s in sim.hero_journey(hero_id, route))


def _obj_reward_in_route(hero_id: int, route: list, obj: int,
                         sim: HeroesSimulator) -> int:
    for s in sim.hero_journey(hero_id, route):
        if s["obj"] == obj:
            return s["reward"]
    return 0


def _total_score(hero_routes: dict, sim: HeroesSimulator) -> int:
    if not hero_routes:
        return 0
    total_r = sum(_route_reward(hid, r, sim) for hid, r in hero_routes.items())
    return total_r - max(hero_routes) * HERO_COST


def _copy_routes(hero_routes: dict) -> dict:
    return {k: v[:] for k, v in hero_routes.items()}


# ─────────────────────────────────────────────────────────────────────────────
# Phase 1 — Regret-based parallel construction
# ─────────────────────────────────────────────────────────────────────────────

def _step_cost(step: dict) -> float:
    """Lower is better: prefer early arrival and high remaining MP."""
    return step["day_arrive"] - step["mp"] * 0.0002


def regret_phase(sim: HeroesSimulator, max_heroes: int = 100,
                 beam: int = 50, verbose: bool = True) -> dict:
    """
    Regret-2 parallel construction.

    All hero routes grow simultaneously. Each round we pick the unassigned
    object whose cost gap between its best and second-best hero is largest
    (highest regret = most 'at risk' of being poorly served).

    beam: how many nearest objects to consider per hero when scanning
          candidates (limits the O(N·H) scan).
    """
    available = set(sim.obj_day.keys())
    hero_routes: dict = {hid: [] for hid in range(1, max_heroes + 1)}
    # Each hero's current routing state
    hero_states: dict = {
        hid: {"obj": 0, "day": 1, "mp": sim.hero_mp[hid]}
        for hid in range(1, max_heroes + 1)
    }

    # Pre-sort objects by day_open so we can quickly filter
    obj_by_day: dict = {}
    for obj, day in sim.obj_day.items():
        obj_by_day.setdefault(day, []).append(obj)

    assigned_heroes: set = set()   # heroes that have started a route

    while available:
        # ── Build assignment options ──────────────────────────────────────
        # For each available object, find best and 2nd-best (hero, cost)
        # To keep this tractable we limit hero scan:
        #   • Only heroes whose current_day <= obj.day_open
        #   • Within those, sorted by travel distance (beam nearest)
        best1: dict = {}   # obj → (cost, hid, step)
        best2: dict = {}   # obj → (cost, hid, step)  second-best

        # Group available objects by day for fast lookup
        avail_list = list(available)

        for hid, state in hero_states.items():
            cur_obj = state["obj"]
            cur_day = state["day"]

            # Hero can only reach objects whose day_open >= cur_day
            reachable_objs = [o for o in avail_list if sim.obj_day[o] >= cur_day]
            if not reachable_objs:
                continue

            # Spatial beam: nearest objects by distance from current position
            if len(reachable_objs) > beam:
                reachable_objs = sorted(
                    reachable_objs,
                    key=lambda o: sim.get_dist(cur_obj, o)
                )[:beam]

            for obj in reachable_objs:
                step = sim.simulate_step(hid, state, obj)
                if step["reward"] == 0 or step["day_arrive"] > 7:
                    continue
                cost = _step_cost(step)

                if obj not in best1 or cost < best1[obj][0]:
                    # Promote old best1 to best2 only if it actually exists
                    old_best = best1.get(obj)
                    if old_best is not None:
                        best2[obj] = old_best
                    best1[obj] = (cost, hid, step)
                elif obj not in best2 or (
                        best2[obj] is not None and cost < best2[obj][0]):
                    best2[obj] = (cost, hid, step)

        if not best1:
            break  # Nothing reachable on time by any hero — done

        # ── Compute regret and pick highest ──────────────────────────────
        def regret(obj):
            b1 = best1[obj][0]
            entry2 = best2.get(obj)
            b2 = entry2[0] if entry2 is not None else b1 + 1000.0
            return b2 - b1   # larger = "more urgent to assign now"

        chosen_obj = max(best1.keys(), key=regret)
        _, best_hid, best_step = best1[chosen_obj]

        hero_routes[best_hid].append(chosen_obj)
        available.discard(chosen_obj)
        hero_states[best_hid] = {
            "obj": best_step["obj"],
            "day": best_step["day"],
            "mp":  best_step["mp"],
        }
        assigned_heroes.add(best_hid)

        if verbose and len(available) % 100 == 0:
            n_active = sum(1 for r in hero_routes.values() if r)
            print(f"    pool: {len(available):3d} | active heroes: {n_active}")

    # Remove empty routes
    hero_routes = {hid: r for hid, r in hero_routes.items() if r}
    return hero_routes


# ─────────────────────────────────────────────────────────────────────────────
# Phase 2 — Simulated Annealing
# ─────────────────────────────────────────────────────────────────────────────

def _sa_delta(hero_routes: dict, move: tuple, sim: HeroesSimulator) -> tuple:
    """
    Compute score delta for a proposed SA move WITHOUT modifying hero_routes.
    Returns (delta, is_feasible).

    move format:
      ('relocate', src_hid, idx,    dst_hid, pos)
      ('swap',     hid_a,   idx_a,  hid_b,   idx_b)
      ('oropt2',   src_hid, idx,    dst_hid, pos)
      ('2opt',     hid,     i,      j)
    """
    kind = move[0]

    if kind == 'relocate':
        _, src_hid, idx, dst_hid, pos = move
        if src_hid not in hero_routes or dst_hid not in hero_routes:
            return 0, False
        src_route = hero_routes[src_hid]
        dst_route = hero_routes[dst_hid]
        if idx >= len(src_route):
            return 0, False
        obj = src_route[idx]

        r_src_before = _route_reward(src_hid, src_route, sim)
        new_src = src_route[:idx] + src_route[idx+1:]
        r_src_after  = _route_reward(src_hid, new_src, sim)

        new_dst = dst_route[:pos] + [obj] + dst_route[pos:]
        obj_r   = _obj_reward_in_route(dst_hid, new_dst, obj, sim)
        if obj_r == 0:
            return 0, False
        r_dst_before = _route_reward(dst_hid, dst_route, sim)
        r_dst_after  = _route_reward(dst_hid, new_dst, sim)

        # Hero cost changes if src becomes empty (rare but possible)
        hero_delta = 0
        if len(new_src) == 0 and src_hid == max(hero_routes):
            # src_hid was max and will be removed — hero cost drops
            remaining = [h for h in hero_routes if h != src_hid]
            if remaining:
                hero_delta = (src_hid - max(remaining)) * HERO_COST
        delta = (r_src_after - r_src_before) + (r_dst_after - r_dst_before) + hero_delta
        return delta, True

    elif kind == 'swap':
        _, hid_a, idx_a, hid_b, idx_b = move
        if hid_a not in hero_routes or hid_b not in hero_routes:
            return 0, False
        route_a = hero_routes[hid_a]
        route_b = hero_routes[hid_b]
        if idx_a >= len(route_a) or idx_b >= len(route_b):
            return 0, False
        obj_a = route_a[idx_a]
        obj_b = route_b[idx_b]

        new_a = route_a[:idx_a] + [obj_b] + route_a[idx_a+1:]
        new_b = route_b[:idx_b] + [obj_a] + route_b[idx_b+1:]

        # Both swapped objects must get reward
        if _obj_reward_in_route(hid_a, new_a, obj_b, sim) == 0:
            return 0, False
        if _obj_reward_in_route(hid_b, new_b, obj_a, sim) == 0:
            return 0, False

        r_a_before = _route_reward(hid_a, route_a, sim)
        r_b_before = _route_reward(hid_b, route_b, sim)
        r_a_after  = _route_reward(hid_a, new_a, sim)
        r_b_after  = _route_reward(hid_b, new_b, sim)
        delta = (r_a_after - r_a_before) + (r_b_after - r_b_before)
        return delta, True

    elif kind == 'oropt2':
        _, src_hid, idx, dst_hid, pos = move
        if src_hid not in hero_routes or dst_hid not in hero_routes:
            return 0, False
        src_route = hero_routes[src_hid]
        dst_route = hero_routes[dst_hid]
        if idx + 1 >= len(src_route):
            return 0, False
        pair = src_route[idx:idx+2]

        r_src_before = _route_reward(src_hid, src_route, sim)
        new_src = src_route[:idx] + src_route[idx+2:]
        r_src_after  = _route_reward(src_hid, new_src, sim)

        new_dst = dst_route[:pos] + pair + dst_route[pos:]
        # Both objects must get reward
        for o in pair:
            if _obj_reward_in_route(dst_hid, new_dst, o, sim) == 0:
                return 0, False
        r_dst_before = _route_reward(dst_hid, dst_route, sim)
        r_dst_after  = _route_reward(dst_hid, new_dst, sim)
        delta = (r_src_after - r_src_before) + (r_dst_after - r_dst_before)
        return delta, True

    elif kind == '2opt':
        _, hid, i, j = move
        if hid not in hero_routes:
            return 0, False
        route = hero_routes[hid]
        if j >= len(route) or i >= j:
            return 0, False
        new_route = route[:i] + route[i:j+1][::-1] + route[j+1:]
        r_before = _route_reward(hid, route, sim)
        r_after  = _route_reward(hid, new_route, sim)
        return r_after - r_before, True

    return 0, False


def _apply_move(hero_routes: dict, move: tuple) -> dict:
    """Apply move in-place (modifies hero_routes directly)."""
    kind = move[0]

    if kind == 'relocate':
        _, src_hid, idx, dst_hid, pos = move
        obj = hero_routes[src_hid].pop(idx)
        hero_routes[dst_hid].insert(pos, obj)
        if not hero_routes[src_hid]:
            del hero_routes[src_hid]

    elif kind == 'swap':
        _, hid_a, idx_a, hid_b, idx_b = move
        ra = hero_routes[hid_a]
        rb = hero_routes[hid_b]
        ra[idx_a], rb[idx_b] = rb[idx_b], ra[idx_a]

    elif kind == 'oropt2':
        _, src_hid, idx, dst_hid, pos = move
        pair = hero_routes[src_hid][idx:idx+2]
        del hero_routes[src_hid][idx:idx+2]
        for k, o in enumerate(pair):
            hero_routes[dst_hid].insert(pos + k, o)
        if not hero_routes[src_hid]:
            del hero_routes[src_hid]

    elif kind == '2opt':
        _, hid, i, j = move
        hero_routes[hid][i:j+1] = hero_routes[hid][i:j+1][::-1]

    return hero_routes


def _random_move(hero_routes: dict, rng: random.Random) -> tuple:
    """Sample a random move uniformly from the four move types."""
    hero_ids = list(hero_routes.keys())
    if len(hero_ids) < 2:
        return None

    kind = rng.choice(['relocate', 'swap', 'oropt2', '2opt'])

    if kind in ('relocate', 'oropt2'):
        src_hid = rng.choice(hero_ids)
        dst_hid = rng.choice([h for h in hero_ids if h != src_hid])
        src_route = hero_routes[src_hid]
        dst_route = hero_routes[dst_hid]
        if kind == 'relocate' and len(src_route) >= 1:
            idx = rng.randrange(len(src_route))
            pos = rng.randint(0, len(dst_route))
            return (kind, src_hid, idx, dst_hid, pos)
        elif kind == 'oropt2' and len(src_route) >= 2:
            idx = rng.randrange(len(src_route) - 1)
            pos = rng.randint(0, len(dst_route))
            return (kind, src_hid, idx, dst_hid, pos)

    elif kind == 'swap':
        hid_a = rng.choice(hero_ids)
        hid_b = rng.choice([h for h in hero_ids if h != hid_a])
        ra, rb = hero_routes[hid_a], hero_routes[hid_b]
        if ra and rb:
            return ('swap', hid_a, rng.randrange(len(ra)),
                    hid_b, rng.randrange(len(rb)))

    elif kind == '2opt':
        hid = rng.choice(hero_ids)
        route = hero_routes[hid]
        if len(route) >= 3:
            i = rng.randrange(len(route) - 1)
            j = rng.randint(i + 1, min(i + 12, len(route) - 1))  # limit segment
            return ('2opt', hid, i, j)

    return None  # failed to generate — caller skips


def sa_phase(hero_routes: dict, sim: HeroesSimulator,
             n_iters: int = 60_000,
             T_start: float = 3000.0,
             T_end: float = 5.0,
             seed: int = 42,
             verbose: bool = True) -> dict:
    """
    Simulated Annealing local search.

    Temperature drops geometrically from T_start → T_end over n_iters steps.
    Best solution seen is always kept in memory and returned.
    """
    rng = random.Random(seed)
    current = _copy_routes(hero_routes)
    current_score = _total_score(current, sim)
    best = _copy_routes(current)
    best_score = current_score

    cooling = (T_end / T_start) ** (1.0 / n_iters)
    T = T_start
    accepted = 0
    improved = 0

    log_every = n_iters // 10

    for it in range(n_iters):
        move = _random_move(current, rng)
        if move is None:
            T *= cooling
            continue

        delta, feasible = _sa_delta(current, move, sim)
        if not feasible:
            T *= cooling
            continue

        if delta > 0 or rng.random() < math.exp(delta / T):
            _apply_move(current, move)
            current_score += delta
            accepted += 1
            if current_score > best_score:
                best = _copy_routes(current)
                best_score = current_score
                improved += 1

        T *= cooling

        if verbose and (it + 1) % log_every == 0:
            pct = 100 * accepted / (it + 1)
            print(f"    iter {it+1:6d}/{n_iters}  T={T:7.1f}  "
                  f"cur={current_score:,}  best={best_score:,}  "
                  f"acc={pct:.1f}%  improved={improved}")

    return best


# ─────────────────────────────────────────────────────────────────────────────
# Phase 3 — Hero compression (same as v1)
# ─────────────────────────────────────────────────────────────────────────────

def compression_phase(hero_routes: dict, sim: HeroesSimulator,
                      verbose: bool = True) -> dict:
    """
    Repeatedly try to eliminate the highest-id hero by absorbing its objects
    into lower-id heroes. Accepted only when overall score does not decrease.
    """
    changed = True
    while changed and hero_routes:
        changed = False
        max_id = max(hero_routes.keys())
        victim = hero_routes[max_id][:]
        temp = _copy_routes(hero_routes)
        absorbed_all = True

        for obj in victim:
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
                          f"| Δ {new_s - old_s:+,}")

    return hero_routes


# ─────────────────────────────────────────────────────────────────────────────
# Output helpers
# ─────────────────────────────────────────────────────────────────────────────

def routes_to_df(hero_routes: dict) -> pd.DataFrame:
    rows = []
    for hid in sorted(hero_routes):
        for obj in hero_routes[hid]:
            rows.append({"hero_id": hid, "object_id": obj})
    return pd.DataFrame(rows, columns=["hero_id", "object_id"])


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def solve(data_path: str = "data/",
          out_path:  str = "solutions/submit.csv",
          sa_iters:  int = 60_000,
          sa_T0:     float = 3000.0,
          sa_Tend:   float = 5.0,
          seed:      int = 42,
          verbose:   bool = True) -> pd.DataFrame:

    t0 = time.time()
    print("Loading data …")
    sim = HeroesSimulator(data_path)

    # ── Phase 1: Regret-based construction ───────────────────────────────────
    print("\n[Phase 1] Regret-based parallel construction …")
    hero_routes = regret_phase(sim, beam=50, verbose=verbose)
    s1 = _total_score(hero_routes, sim)
    print(f"\n  Regret-greedy : {s1:>10,}  (max hero {max(hero_routes)})")

    # ── Phase 2: Simulated Annealing ─────────────────────────────────────────
    print(f"\n[Phase 2] Simulated Annealing  ({sa_iters:,} iters) …")
    hero_routes = sa_phase(hero_routes, sim,
                           n_iters=sa_iters,
                           T_start=sa_T0,
                           T_end=sa_Tend,
                           seed=seed,
                           verbose=verbose)
    s2 = _total_score(hero_routes, sim)
    print(f"\n  After SA      : {s2:>10,}  (max hero {max(hero_routes)})  Δ {s2-s1:+,}")

    # ── Phase 3: Hero compression ─────────────────────────────────────────────
    print("\n[Phase 3] Hero compression …")
    hero_routes = compression_phase(hero_routes, sim, verbose=verbose)
    s3 = _total_score(hero_routes, sim)
    n_h = max(hero_routes)
    total_r = sum(_route_reward(h, r, sim) for h, r in hero_routes.items())
    submit = routes_to_df(hero_routes)

    print(f"\n{'='*58}")
    print(f"  Objects   : {len(submit)} / {len(sim.obj_day)}")
    print(f"  Max hero  : {n_h}")
    print(f"  Rewards   : {total_r:,}")
    print(f"  Hero cost : {n_h * HERO_COST:,}")
    print(f"  Score     : {s3:,}")
    print(f"  Time      : {time.time()-t0:.1f}s")
    print(f"{'='*58}")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    submit.to_csv(out_path, index=False)
    print(f"\nSolution → {out_path}")
    return submit


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Heroes VRPTW Solver v2")
    ap.add_argument("--data",      default="data/",                 help="Data directory")
    ap.add_argument("--out",       default="solutions/submit.csv",  help="Output CSV path")
    ap.add_argument("--sa-iters",  type=int,   default=60_000,      help="SA iterations (default 60k)")
    ap.add_argument("--sa-T0",     type=float, default=3000.0,      help="SA initial temperature")
    ap.add_argument("--sa-Tend",   type=float, default=5.0,         help="SA final temperature")
    ap.add_argument("--seed",      type=int,   default=42,          help="Random seed")
    ap.add_argument("--quiet",     action="store_true")
    args = ap.parse_args()

    solve(
        data_path=args.data,
        out_path=args.out,
        sa_iters=args.sa_iters,
        sa_T0=args.sa_T0,
        sa_Tend=args.sa_Tend,
        seed=args.seed,
        verbose=not args.quiet,
    )
