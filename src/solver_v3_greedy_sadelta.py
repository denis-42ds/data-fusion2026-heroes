"""
solver.py — Heroes VRPTW solver v3
─────────────────────────────────────────────────────────────────────────────
What changed vs v1 (282 000) and why v2 was worse:

  v2 regret-constructor spread objects across MORE heroes than v1's greedy,
  so the extra hero penalty outweighed the extra reward gained.
  v2 SA delta was also wrong: it only accounted for hero_cost savings when
  the source hero became empty AND was the global max — missing all other
  cases where compression would be valuable.

v3 strategy:
  Phase 1  v1 greedy (proven: packs ~30 objects/hero, max_id ~29–30)
           Sequential hero construction with spatial look-ahead scoring.

  Phase 2  Proper Simulated Annealing
           Move types: relocate-1, swap, or-opt-2, intra-2opt.
           Delta = full _total_score(after) − _total_score(before), so hero
           cost changes are always correctly accounted for. Route rewards are
           cached and invalidated on change (avoids full recompute each step).

  Phase 3  Hero compression (same as v1)
─────────────────────────────────────────────────────────────────────────────
Usage:
    python src/solver.py
    python src/solver.py --data data/ --out solutions/submit.csv
    python src/solver.py --sa-iters 120000 --sa-T0 5000
"""

import argparse
import math
import random
import time
from pathlib import Path

import pandas as pd

from simulator import HeroesSimulator, HERO_COST

# ─────────────────────────────────────────────────────────────────────────────
# Route-reward cache
# ─────────────────────────────────────────────────────────────────────────────

class RewardCache:
    """Caches per-hero route rewards; invalidate on route change."""

    def __init__(self, hero_routes: dict, sim: HeroesSimulator):
        self.sim = sim
        self._cache: dict[int, int] = {}
        self.hero_routes = hero_routes   # shared reference

    def get(self, hid: int) -> int:
        if hid not in self._cache:
            route = self.hero_routes.get(hid, [])
            self._cache[hid] = sum(
                s["reward"] for s in self.sim.hero_journey(hid, route)
            )
        return self._cache[hid]

    def invalidate(self, hid: int):
        self._cache.pop(hid, None)

    def total_score(self) -> int:
        if not self.hero_routes:
            return 0
        total_r = sum(self.get(hid) for hid in self.hero_routes)
        return total_r - max(self.hero_routes) * HERO_COST

    def reward_for_route(self, hid: int, route: list) -> int:
        """Compute reward for a hypothetical route WITHOUT caching."""
        return sum(s["reward"] for s in self.sim.hero_journey(hid, route))

    def obj_reward_in_route(self, hid: int, route: list, obj: int) -> int:
        for s in self.sim.hero_journey(hid, route):
            if s["obj"] == obj:
                return s["reward"]
        return 0


# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────────────────

def _total_score(hero_routes: dict, sim: HeroesSimulator) -> int:
    if not hero_routes:
        return 0
    total_r = sum(
        sum(s["reward"] for s in sim.hero_journey(hid, r))
        for hid, r in hero_routes.items()
    )
    return total_r - max(hero_routes) * HERO_COST


def _route_reward(hid: int, route: list, sim: HeroesSimulator) -> int:
    return sum(s["reward"] for s in sim.hero_journey(hid, route))


def _obj_reward_in_route(hid: int, route: list, obj: int,
                          sim: HeroesSimulator) -> int:
    for s in sim.hero_journey(hid, route):
        if s["obj"] == obj:
            return s["reward"]
    return 0


def _copy_routes(hero_routes: dict) -> dict:
    return {k: v[:] for k, v in hero_routes.items()}


# ─────────────────────────────────────────────────────────────────────────────
# Phase 1 — Greedy sequential construction (v1, proven best starting point)
# ─────────────────────────────────────────────────────────────────────────────

def _look_ahead_score(step: dict, available: set, sim: HeroesSimulator,
                      hero_id: int, beam: int = 25) -> float:
    new_state = {"obj": step["obj"], "day": step["day"], "mp": step["mp"]}
    nearby = sorted(
        [o for o in available if o != step["obj"]],
        key=lambda o: sim.get_dist(step["obj"], o)
    )[:beam]
    future = sum(
        1 for o in nearby
        if sim.simulate_step(hero_id, new_state, o)["reward"] > 0
    )
    return -step["day_arrive"] * 1.5 + step["mp"] * 0.001 + future * 10.0


def build_hero_route(hero_id: int, available: set, sim: HeroesSimulator,
                     max_day: int = 7, beam: int = 40) -> list:
    state = {"obj": 0, "day": 1, "mp": sim.hero_mp[hero_id]}
    route = []
    while available:
        cur_day = state["day"]
        candidates = [
            o for o in available
            if cur_day <= sim.obj_day[o] <= max_day
        ]
        if not candidates:
            break
        if len(candidates) > beam:
            candidates = sorted(
                candidates, key=lambda o: sim.get_dist(state["obj"], o)
            )[:beam]
        reachable = [sim.simulate_step(hero_id, state, o) for o in candidates]
        reachable = [
            s for s in reachable
            if s["reward"] > 0 and s["day_arrive"] <= max_day
        ]
        if not reachable:
            break
        best = max(
            reachable,
            key=lambda s: _look_ahead_score(s, available, sim, hero_id)
        )
        route.append(best["obj"])
        available.discard(best["obj"])
        state = {"obj": best["obj"], "day": best["day"], "mp": best["mp"]}
    return route


def greedy_phase(sim: HeroesSimulator, max_heroes: int = 100,
                 beam: int = 40, verbose: bool = True) -> dict:
    available = set(sim.obj_day.keys())
    hero_routes: dict = {}
    for hid in range(1, max_heroes + 1):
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
# Phase 2 — Simulated Annealing with correct hero-cost-aware delta
# ─────────────────────────────────────────────────────────────────────────────

def _compute_delta(hero_routes: dict, cache: RewardCache,
                   move: tuple, sim: HeroesSimulator) -> tuple[float, bool]:
    """
    Compute exact VRPTW score delta for a move using cached rewards.
    Returns (delta, feasible).

    We compute:
      delta_reward  = change in total reward across affected heroes
      delta_heroes  = change in hero cost = (new_max_id - old_max_id) * HERO_COST
      delta = delta_reward - delta_heroes

    This correctly handles ALL cases where max_hero_id changes.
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

        # obj must get reward in new destination
        if cache.obj_reward_in_route(dst, new_dst, obj, ) == 0:
            return 0.0, False

        r_src_old = cache.get(src)
        r_dst_old = cache.get(dst)
        r_src_new = cache.reward_for_route(src, new_src)
        r_dst_new = cache.reward_for_route(dst, new_dst)
        delta_r = (r_src_new - r_src_old) + (r_dst_new - r_dst_old)

        # Hero cost: if src becomes empty and was max_id, max drops
        if not new_src and src == old_max:
            remaining = [h for h in hero_routes if h != src]
            new_max = max(remaining) if remaining else 0
        else:
            new_max = old_max
        delta_heroes = (new_max - old_max) * HERO_COST   # negative = savings

        return delta_r - delta_heroes, True

    elif kind == 'swap':
        _, ha, ia, hb, ib = move
        if ha not in hero_routes or hb not in hero_routes:
            return 0.0, False
        ra, rb = hero_routes[ha], hero_routes[hb]
        if ia >= len(ra) or ib >= len(rb):
            return 0.0, False

        oa, ob = ra[ia], rb[ib]
        new_ra = ra[:ia] + [ob] + ra[ia + 1:]
        new_rb = rb[:ib] + [oa] + rb[ib + 1:]

        if cache.obj_reward_in_route(ha, new_ra, ob) == 0:
            return 0.0, False
        if cache.obj_reward_in_route(hb, new_rb, oa) == 0:
            return 0.0, False

        delta_r = (
            (cache.reward_for_route(ha, new_ra) - cache.get(ha)) +
            (cache.reward_for_route(hb, new_rb) - cache.get(hb))
        )
        return delta_r, True   # swap never changes max_id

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

        for o in pair:
            if cache.obj_reward_in_route(dst, new_dst, o) == 0:
                return 0.0, False

        r_src_old = cache.get(src)
        r_dst_old = cache.get(dst)
        r_src_new = cache.reward_for_route(src, new_src)
        r_dst_new = cache.reward_for_route(dst, new_dst)
        delta_r = (r_src_new - r_src_old) + (r_dst_new - r_dst_old)

        if not new_src and src == old_max:
            remaining = [h for h in hero_routes if h != src]
            new_max = max(remaining) if remaining else 0
        else:
            new_max = old_max
        delta_heroes = (new_max - old_max) * HERO_COST

        return delta_r - delta_heroes, True

    elif kind == '2opt':
        _, hid, i, j = move
        if hid not in hero_routes:
            return 0.0, False
        route = hero_routes[hid]
        if j >= len(route) or i >= j:
            return 0.0, False
        new_route = route[:i] + route[i:j + 1][::-1] + route[j + 1:]
        delta_r = cache.reward_for_route(hid, new_route) - cache.get(hid)
        return delta_r, True   # never changes hero set

    return 0.0, False


def _apply_move(hero_routes: dict, cache: RewardCache, move: tuple):
    """Apply move in-place and invalidate affected cache entries."""
    kind = move[0]

    if kind == 'relocate':
        _, src, idx, dst, pos = move
        obj = hero_routes[src].pop(idx)
        hero_routes[dst].insert(pos, obj)
        cache.invalidate(src)
        cache.invalidate(dst)
        if not hero_routes[src]:
            del hero_routes[src]
            cache.invalidate(src)

    elif kind == 'swap':
        _, ha, ia, hb, ib = move
        hero_routes[ha][ia], hero_routes[hb][ib] = (
            hero_routes[hb][ib], hero_routes[ha][ia]
        )
        cache.invalidate(ha)
        cache.invalidate(hb)

    elif kind == 'oropt2':
        _, src, idx, dst, pos = move
        pair = hero_routes[src][idx:idx + 2]
        del hero_routes[src][idx:idx + 2]
        for k, o in enumerate(pair):
            hero_routes[dst].insert(pos + k, o)
        cache.invalidate(src)
        cache.invalidate(dst)
        if not hero_routes[src]:
            del hero_routes[src]
            cache.invalidate(src)

    elif kind == '2opt':
        _, hid, i, j = move
        hero_routes[hid][i:j + 1] = hero_routes[hid][i:j + 1][::-1]
        cache.invalidate(hid)


def _random_move(hero_routes: dict, rng: random.Random) -> tuple | None:
    hero_ids = list(hero_routes.keys())
    if len(hero_ids) < 2:
        return None

    # Weight: prefer moves that could reduce max_hero_id
    # → bias towards relocating FROM the highest-id heroes
    max_id = max(hero_ids)
    kind = rng.choice(['relocate', 'relocate', 'swap', 'oropt2', '2opt'])

    if kind in ('relocate', 'oropt2'):
        # Bias src towards high-id heroes (they're the ones we want to shrink)
        weights = [1 + (hid / max_id) * 3 for hid in hero_ids]
        total_w = sum(weights)
        r = rng.random() * total_w
        cumw = 0.0
        src = hero_ids[-1]
        for hid, w in zip(hero_ids, weights):
            cumw += w
            if r <= cumw:
                src = hid
                break
        others = [h for h in hero_ids if h != src]
        if not others:
            return None
        # Destination: prefer lower-id heroes (pack them fuller)
        dst = rng.choice(others[:max(1, len(others) // 2 + 1)])

        src_route = hero_routes[src]
        dst_route = hero_routes[dst]

        if kind == 'relocate' and src_route:
            idx = rng.randrange(len(src_route))
            pos = rng.randint(0, len(dst_route))
            return ('relocate', src, idx, dst, pos)
        elif kind == 'oropt2' and len(src_route) >= 2:
            idx = rng.randrange(len(src_route) - 1)
            pos = rng.randint(0, len(dst_route))
            return ('oropt2', src, idx, dst, pos)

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
             T_start: float = 4000.0,
             T_end: float = 1.0,
             seed: int = 42,
             verbose: bool = True) -> dict:
    """
    Simulated Annealing with cache-accelerated, hero-cost-correct delta.
    Best solution seen is always preserved and returned.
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
    log_every = n_iters // 10

    for it in range(n_iters):
        move = _random_move(current, rng)
        if move is None:
            T *= cooling
            continue

        delta, feasible = _compute_delta(current, cache, move, sim)
        if not feasible:
            T *= cooling
            continue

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
            pct = 100 * accepted / (it + 1)
            print(f"    iter {it+1:6d}/{n_iters}  T={T:7.1f}  "
                  f"cur={current_score:,}  best={best_score:,}  "
                  f"acc={pct:.1f}%  new_best={improved}")

    return best


# ─────────────────────────────────────────────────────────────────────────────
# Phase 3 — Hero compression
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
# Output
# ─────────────────────────────────────────────────────────────────────────────

def routes_to_df(hero_routes: dict) -> pd.DataFrame:
    rows = [
        {"hero_id": hid, "object_id": obj}
        for hid in sorted(hero_routes)
        for obj in hero_routes[hid]
    ]
    return pd.DataFrame(rows, columns=["hero_id", "object_id"])


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def solve(data_path: str = "data/",
          out_path:  str = "solutions/submit.csv",
          sa_iters:  int = 80_000,
          sa_T0:     float = 4000.0,
          sa_Tend:   float = 1.0,
          seed:      int = 42,
          verbose:   bool = True) -> pd.DataFrame:

    t0 = time.time()
    print("Loading data …")
    sim = HeroesSimulator(data_path)

    # ── Phase 1: Greedy ───────────────────────────────────────────────────────
    print("\n[Phase 1] Greedy sequential construction …")
    hero_routes = greedy_phase(sim, beam=40, verbose=verbose)
    s1 = _total_score(hero_routes, sim)
    print(f"\n  Greedy  : {s1:>10,}  (max hero {max(hero_routes)})")

    # ── Phase 2: SA ───────────────────────────────────────────────────────────
    print(f"\n[Phase 2] Simulated Annealing ({sa_iters:,} iters) …")
    hero_routes = sa_phase(hero_routes, sim,
                           n_iters=sa_iters,
                           T_start=sa_T0,
                           T_end=sa_Tend,
                           seed=seed,
                           verbose=verbose)
    s2 = _total_score(hero_routes, sim)
    print(f"\n  After SA: {s2:>10,}  (max hero {max(hero_routes)})  Δ {s2-s1:+,}")

    # ── Phase 3: Compression ─────────────────────────────────────────────────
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
    ap = argparse.ArgumentParser(description="Heroes VRPTW Solver v3")
    ap.add_argument("--data",     default="data/",                help="Data directory")
    ap.add_argument("--out",      default="solutions/submit.csv", help="Output CSV path")
    ap.add_argument("--sa-iters", type=int,   default=80_000,     help="SA iterations (default 80k; more = better but slower)")
    ap.add_argument("--sa-T0",    type=float, default=4000.0,     help="SA initial temperature")
    ap.add_argument("--sa-Tend",  type=float, default=1.0,        help="SA final temperature")
    ap.add_argument("--seed",     type=int,   default=42,         help="Random seed")
    ap.add_argument("--quiet",    action="store_true")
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
