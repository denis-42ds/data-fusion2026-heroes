"""
solver.py — Heroes VRPTW solver v6
─────────────────────────────────────────────────────────────────────────────
Lessons from v1-v5:

  v1 (282 000): greedy + compression that allowed cascade lates in exchange
    for hero elimination when net score improved. Simple and effective.

  v4/v5 (275 000): added strict all_ontime constraint everywhere. SA and drain
    both rejected 100% of moves since remote day-6/7 objects can't be
    inserted into any earlier route without some timing conflict. Result:
    30 heroes, 0 lates, but worse score than v1.

v6 insight:
  The correct objective is max VRPTW Score = total_reward - max_hero * 2500.
  Late visits cost 500 each. Eliminating one hero saves 2500 = 5 late visits
  worth of savings. So it's ALWAYS net-positive to eliminate a hero even if
  it causes up to 4 cascade lates.

  Strategy: use score-delta as the single acceptance criterion everywhere.
  No separate late-visit constraint.

v6 pipeline:
  Phase 1  Greedy (same as v1, beam=40)

  Phase 2  Score-delta compression with route reordering
           For each victim object we try:
             a) all linear insertion positions
             b) insert + reorder-by-day (nearest-neighbour within each day)
           Accept best insertion that maximises route reward (cascade lates ok
           if net gain is non-negative). Victim hero eliminated only when ALL
           objects absorbed AND _total_score does not decrease.

  Phase 3  Score-delta SA
           Move types: relocate, swap, or-opt-2, intra-2-opt.
           Acceptance: delta_total_score > 0, or Boltzmann with delta < 0.
           No all_ontime check — the score already penalises late visits.
           SA runs AFTER compression to polish the solution further.

  Phase 4  Final compression (same as Phase 2, catches new opportunities
           opened by SA).
─────────────────────────────────────────────────────────────────────────────
Usage:
    python src/solver.py
    python src/solver.py --sa-iters 120000 --seed 7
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

def _total_score(hero_routes: dict, sim: HeroesSimulator) -> int:
    if not hero_routes:
        return 0
    total_r = sum(_route_reward(hid, r, sim) for hid, r in hero_routes.items())
    return total_r - max(hero_routes) * HERO_COST

def _copy_routes(hero_routes: dict) -> dict:
    return {k: v[:] for k, v in hero_routes.items()}

def _obj_reward_in_route(hid: int, route: list, obj: int,
                         sim: HeroesSimulator) -> int:
    for s in sim.hero_journey(hid, route):
        if s["obj"] == obj:
            return s["reward"]
    return 0

# ─────────────────────────────────────────────────────────────────────────────
# Route reorder: nearest-neighbour within each day_open group
# ─────────────────────────────────────────────────────────────────────────────

def _reorder_route(hid: int, route: list, sim: HeroesSimulator) -> list:
    """
    Reorder route by grouping on day_open, then nearest-neighbour within each
    group. Returns reordered list (may equal input if single-day or trivial).
    Does NOT enforce feasibility — caller checks reward if needed.
    """
    if len(route) <= 1:
        return route
    by_day: dict = {}
    for obj in route:
        by_day.setdefault(sim.obj_day[obj], []).append(obj)
    new_route = []
    cur = 0  # depot
    for day in sorted(by_day.keys()):
        remaining = by_day[day][:]
        while remaining:
            nearest = min(remaining, key=lambda o: sim.get_dist(cur, o))
            new_route.append(nearest)
            remaining.remove(nearest)
            cur = nearest
    return new_route


def _best_insert(hid: int, route: list, obj: int,
                 sim: HeroesSimulator) -> tuple[list, int] | tuple[None, int]:
    """
    Find the best way to insert `obj` into `route` for hero `hid`.
    Tries: all linear positions + each linear position followed by reorder.
    Returns (best_route, best_reward) or (None, base_reward) if nothing helps.
    """
    base_r = _route_reward(hid, route, sim)
    best_r = base_r - 1   # must be at least equal to current
    best_route = None

    # 1. Linear positions
    for pos in range(len(route) + 1):
        candidate = route[:pos] + [obj] + route[pos:]
        r = _route_reward(hid, candidate, sim)
        if r > best_r:
            best_r = r
            best_route = candidate

    # 2. Insert then reorder
    for pos in range(len(route) + 1):
        candidate = _reorder_route(hid, route[:pos] + [obj] + route[pos:], sim)
        r = _route_reward(hid, candidate, sim)
        if r > best_r:
            best_r = r
            best_route = candidate

    return best_route, base_r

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
            self._cache[hid] = _route_reward(
                hid, self.hero_routes.get(hid, []), self.sim)
        return self._cache[hid]

    def invalidate(self, hid: int):
        self._cache.pop(hid, None)

    def total_score(self) -> int:
        if not self.hero_routes:
            return 0
        return (sum(self.get(h) for h in self.hero_routes)
                - max(self.hero_routes) * HERO_COST)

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
        reachable = [s for s in reachable
                     if s["reward"] > 0 and s["day_arrive"] <= 7]
        if not reachable:
            break
        best = max(reachable,
                   key=lambda s: _look_ahead_score(s, available, sim, hid))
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

# ─────────────────────────────────────────────────────────────────────────────
# Phase 2/4 — Score-delta compression with reorder
# ─────────────────────────────────────────────────────────────────────────────

def compression_phase(hero_routes: dict, sim: HeroesSimulator,
                      verbose: bool = True, tag: str = "Compress") -> dict:
    """
    Repeatedly eliminate the highest-id hero.
    Acceptance criterion: _total_score must not decrease after elimination.
    Uses _best_insert (linear + reorder) for each victim object.
    Late visits are allowed — the score delta captures their cost.
    """
    changed = True
    while changed and hero_routes:
        changed = False
        max_id = max(hero_routes.keys())
        victim_objs = hero_routes[max_id][:]
        temp = _copy_routes(hero_routes)
        absorbed_all = True

        for obj in victim_objs:
            best_gain = -1
            best_hid = None
            best_new_route = None

            for hid in sorted(temp.keys()):
                if hid == max_id:
                    continue
                result, base_r = _best_insert(hid, temp[hid], obj, sim)
                if result is not None:
                    gain = _route_reward(hid, result, sim) - base_r
                    if gain > best_gain:
                        best_gain = gain
                        best_hid = hid
                        best_new_route = result

            # Accept insertion if dest reward doesn't drop
            if best_hid is not None and best_gain >= 0:
                temp[best_hid] = best_new_route
            else:
                absorbed_all = False
                break

        if absorbed_all:
            old_s = _total_score(hero_routes, sim)
            del temp[max_id]
            new_s = _total_score(temp, sim)
            if new_s >= old_s - 1:   # allow 1-pt rounding tolerance
                hero_routes = temp
                changed = True
                if verbose:
                    print(f"  {tag}: eliminated hero {max_id} → "
                          f"max {max(hero_routes)} | Δ {new_s - old_s:+,}")

    return hero_routes

# ─────────────────────────────────────────────────────────────────────────────
# Phase 3 — Score-delta SA (no all_ontime gate)
# ─────────────────────────────────────────────────────────────────────────────

def _sa_compute_delta(hero_routes: dict, cache: RewardCache,
                      move: tuple, sim: HeroesSimulator) -> tuple[float, bool]:
    """
    Compute exact VRPTW score delta for a move.
    No feasibility gate beyond basic bounds — score captures late penalties.
    """
    kind = move[0]
    old_max = max(hero_routes)

    if kind == 'relocate':
        _, src, idx, dst, pos = move
        if src not in hero_routes or dst not in hero_routes:
            return 0.0, False
        src_route = hero_routes[src]
        dst_route = hero_routes[dst]
        if idx >= len(src_route):
            return 0.0, False
        obj = src_route[idx]
        new_src = src_route[:idx] + src_route[idx + 1:]
        new_dst = dst_route[:pos] + [obj] + dst_route[pos:]

        delta_r = (
            (cache.reward_for_route(src, new_src) - cache.get(src)) +
            (cache.reward_for_route(dst, new_dst) - cache.get(dst))
        )
        if not new_src and src == old_max:
            remaining = [h for h in hero_routes if h != src]
            new_max = max(remaining) if remaining else 0
            delta_heroes = (new_max - old_max) * HERO_COST
        else:
            delta_heroes = 0
        return delta_r - delta_heroes, True

    elif kind == 'relocate_reorder':
        # relocate + reorder destination route
        _, src, idx, dst = move
        if src not in hero_routes or dst not in hero_routes:
            return 0.0, False
        src_route = hero_routes[src]
        dst_route = hero_routes[dst]
        if idx >= len(src_route):
            return 0.0, False
        obj = src_route[idx]
        new_src = src_route[:idx] + src_route[idx + 1:]
        # Use best_insert which tries all positions + reorder
        result, base_r = _best_insert(dst, dst_route, obj, sim)
        if result is None:
            return 0.0, False
        new_dst = result
        delta_r = (
            (cache.reward_for_route(src, new_src) - cache.get(src)) +
            (_route_reward(dst, new_dst, sim) - cache.get(dst))
        )
        if not new_src and src == old_max:
            remaining = [h for h in hero_routes if h != src]
            new_max = max(remaining) if remaining else 0
            delta_heroes = (new_max - old_max) * HERO_COST
        else:
            delta_heroes = 0
        return delta_r - delta_heroes, True

    elif kind == 'swap':
        _, ha, ia, hb, ib = move
        if ha not in hero_routes or hb not in hero_routes:
            return 0.0, False
        ra, rb = hero_routes[ha], hero_routes[hb]
        if ia >= len(ra) or ib >= len(rb):
            return 0.0, False
        new_ra = ra[:ia] + [rb[ib]] + ra[ia + 1:]
        new_rb = rb[:ib] + [ra[ia]] + rb[ib + 1:]
        delta_r = (
            (cache.reward_for_route(ha, new_ra) - cache.get(ha)) +
            (cache.reward_for_route(hb, new_rb) - cache.get(hb))
        )
        return delta_r, True

    elif kind == 'oropt2':
        _, src, idx, dst, pos = move
        if src not in hero_routes or dst not in hero_routes:
            return 0.0, False
        src_route = hero_routes[src]
        dst_route = hero_routes[dst]
        if idx + 1 >= len(src_route):
            return 0.0, False
        pair = src_route[idx:idx + 2]
        new_src = src_route[:idx] + src_route[idx + 2:]
        new_dst = dst_route[:pos] + pair + dst_route[pos:]
        delta_r = (
            (cache.reward_for_route(src, new_src) - cache.get(src)) +
            (cache.reward_for_route(dst, new_dst) - cache.get(dst))
        )
        if not new_src and src == old_max:
            remaining = [h for h in hero_routes if h != src]
            new_max = max(remaining) if remaining else 0
            delta_heroes = (new_max - old_max) * HERO_COST
        else:
            delta_heroes = 0
        return delta_r - delta_heroes, True

    elif kind == '2opt':
        _, hid, i, j = move
        if hid not in hero_routes:
            return 0.0, False
        route = hero_routes[hid]
        if j >= len(route) or i >= j:
            return 0.0, False
        new_route = route[:i] + route[i:j + 1][::-1] + route[j + 1:]
        return cache.reward_for_route(hid, new_route) - cache.get(hid), True

    return 0.0, False


def _sa_apply(hero_routes: dict, cache: RewardCache, move: tuple):
    kind = move[0]
    if kind == 'relocate':
        _, src, idx, dst, pos = move
        obj = hero_routes[src].pop(idx)
        hero_routes[dst].insert(pos, obj)
        cache.invalidate(src); cache.invalidate(dst)
        if not hero_routes[src]:
            del hero_routes[src]
    elif kind == 'relocate_reorder':
        _, src, idx, dst = move
        obj = hero_routes[src].pop(idx)
        result, _ = _best_insert(dst, hero_routes[dst], obj, cache.sim)
        hero_routes[dst] = result if result else hero_routes[dst] + [obj]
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


def _random_move_sa(hero_routes: dict, rng: random.Random) -> tuple | None:
    hero_ids = list(hero_routes.keys())
    if len(hero_ids) < 2:
        return None
    max_id = max(hero_ids)

    kind = rng.choice([
        'relocate', 'relocate', 'relocate',
        'relocate_reorder', 'relocate_reorder',
        'swap', 'oropt2', '2opt'
    ])

    if kind in ('relocate', 'oropt2', 'relocate_reorder'):
        # src: biased toward HIGH-id heroes (quadratic weight)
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
        # dst: choose from bottom third (pack them)
        dst = rng.choice(low_ids[:max(1, len(low_ids) // 3 + 1)])
        sr = hero_routes[src]
        dr = hero_routes[dst]
        if kind == 'relocate' and sr:
            return ('relocate', src, rng.randrange(len(sr)),
                    dst, rng.randint(0, len(dr)))
        elif kind == 'relocate_reorder' and sr:
            return ('relocate_reorder', src, rng.randrange(len(sr)), dst)
        elif kind == 'oropt2' and len(sr) >= 2:
            return ('oropt2', src, rng.randrange(len(sr) - 1),
                    dst, rng.randint(0, len(dr)))

    elif kind == 'swap':
        ha = rng.choice(hero_ids)
        hb = rng.choice([h for h in hero_ids if h != ha])
        ra, rb = hero_routes[ha], hero_routes[hb]
        if ra and rb:
            return ('swap', ha, rng.randrange(len(ra)),
                    hb, rng.randrange(len(rb)))

    elif kind == '2opt':
        hid = rng.choice(hero_ids)
        route = hero_routes[hid]
        if len(route) >= 3:
            i = rng.randrange(len(route) - 1)
            j = rng.randint(i + 1, min(i + 15, len(route) - 1))
            return ('2opt', hid, i, j)

    return None


def sa_phase(hero_routes: dict, sim: HeroesSimulator,
             n_iters: int = 80_000,
             T_start: float = 3000.0,
             T_end:   float = 0.5,
             seed:    int = 42,
             verbose: bool = True) -> dict:
    """
    SA with score-delta acceptance (no all_ontime gate).
    Late visits are allowed — they just cost 500 each in the score.
    Reducing max_hero by 1 is worth up to 5 late visits in savings.
    Best seen solution always returned.
    """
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
        move = _random_move_sa(current, rng)
        if move is None:
            T *= cooling
            continue

        delta, ok = _sa_compute_delta(current, cache, move, sim)
        if not ok:
            T *= cooling
            continue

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
                  f"cur={current_score:,}  best={best_score:,}  "
                  f"acc={100*accepted/(it+1):.1f}%  "
                  f"max_hero={max(best) if best else 0}  new_best={improved}")

    return best

# ─────────────────────────────────────────────────────────────────────────────
# Output + main pipeline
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
          seed:      int = 42,
          verbose:   bool = True) -> pd.DataFrame:

    t0 = time.time()
    print("Loading data …")
    sim = HeroesSimulator(data_path)

    # Phase 1
    print("\n[Phase 1] Greedy sequential construction …")
    hero_routes = greedy_phase(sim, beam=40, verbose=verbose)
    s1 = _total_score(hero_routes, sim)
    print(f"\n  Greedy      : {s1:>10,}  (max hero {max(hero_routes)})")

    # Phase 2
    print("\n[Phase 2] Compression with reorder …")
    hero_routes = compression_phase(hero_routes, sim, verbose=verbose, tag="P2")
    s2 = _total_score(hero_routes, sim)
    print(f"\n  After P2    : {s2:>10,}  (max hero {max(hero_routes)})  Δ {s2-s1:+,}")

    # Phase 3
    print(f"\n[Phase 3] Simulated Annealing ({sa_iters:,} iters) …")
    hero_routes = sa_phase(hero_routes, sim, n_iters=sa_iters,
                           T_start=sa_T0, T_end=sa_Tend,
                           seed=seed, verbose=verbose)
    s3 = _total_score(hero_routes, sim)
    print(f"\n  After SA    : {s3:>10,}  (max hero {max(hero_routes)})  Δ {s3-s2:+,}")

    # Phase 4
    print("\n[Phase 4] Final compression …")
    hero_routes = compression_phase(hero_routes, sim, verbose=verbose, tag="P4")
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
    ap = argparse.ArgumentParser(description="Heroes VRPTW Solver v6")
    ap.add_argument("--data",     default="data/",                help="Data directory")
    ap.add_argument("--out",      default="solutions/submit.csv", help="Output CSV path")
    ap.add_argument("--sa-iters", type=int,   default=80_000,     help="SA iterations (default 80k)")
    ap.add_argument("--sa-T0",    type=float, default=3000.0,     help="SA initial temperature")
    ap.add_argument("--sa-Tend",  type=float, default=0.5,        help="SA final temperature")
    ap.add_argument("--seed",     type=int,   default=42,         help="Random seed")
    ap.add_argument("--quiet",    action="store_true")
    args = ap.parse_args()
    solve(data_path=args.data, out_path=args.out,
          sa_iters=args.sa_iters, sa_T0=args.sa_T0, sa_Tend=args.sa_Tend,
          seed=args.seed, verbose=not args.quiet)
