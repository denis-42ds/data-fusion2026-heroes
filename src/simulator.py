"""
heroes_simulator.py
Fast Heroes VRPTW simulator using numpy/pandas (no polars required).
Mirrors the logic of HeroesInstance from heroes_utils.py.
"""

import numpy as np
import pandas as pd

VISIT_COST = 100
HERO_COST = 2500


class HeroesSimulator:
    """Fast simulator for Heroes VRPTW — pandas/numpy only."""

    def __init__(self, data_path: str = "data/"):
        self.heroes = pd.read_csv(f"{data_path}data_heroes.csv")
        self.objects = pd.read_csv(f"{data_path}data_objects.csv")
        dist_start_df = pd.read_csv(f"{data_path}dist_start.csv")
        dist_obj_df = pd.read_csv(f"{data_path}dist_objects.csv")

        # Distance matrix (0-indexed internally, object ids are 1..700)
        self.dist_matrix = dist_obj_df.values.astype(np.int32)

        # Lookup dicts
        self.hero_mp: dict[int, int] = dict(
            zip(self.heroes["hero_id"], self.heroes["move_points"])
        )
        self.obj_day: dict[int, int] = dict(
            zip(self.objects["object_id"], self.objects["day_open"])
        )
        self.obj_reward: dict[int, int] = dict(
            zip(self.objects["object_id"], self.objects["reward"])
        )
        self.dist_from_start: dict[int, int] = dict(
            zip(dist_start_df["object_id"], dist_start_df["dist_start"])
        )

    # ------------------------------------------------------------------
    # Distance helpers
    # ------------------------------------------------------------------

    def get_dist(self, from_id: int, to_id: int) -> int:
        if from_id == 0:
            return int(self.dist_from_start.get(to_id, 0))
        return int(self.dist_matrix[from_id - 1, to_id - 1])

    # ------------------------------------------------------------------
    # Single transition simulation (same logic as heroes_utils)
    # ------------------------------------------------------------------

    def simulate_step(
        self, hero_id: int, state: dict, target_obj: int
    ) -> dict:
        max_mp = self.hero_mp.get(hero_id, 0)
        target_day = self.obj_day[target_obj]
        target_reward = self.obj_reward[target_obj]
        prev_obj = state["obj"]

        travel = self.get_dist(prev_obj, target_obj)

        # Special start: hero leaves tavern on target's day_open
        if prev_obj == 0:
            cur_day = target_day
            cur_mp = max_mp
        else:
            cur_day = state["day"]
            cur_mp = state["mp"]

        diff = cur_mp - travel
        if diff >= 0:
            day_arrive = cur_day
            mp_arrive = diff
        else:
            day_arrive = cur_day + 1
            mp_arrive = max_mp + diff

        days_diff = day_arrive - target_day

        if days_diff < 0:
            # Early arrival — wait
            wasted_days = -days_diff - 1
            day_leave = target_day
            mp_leave = max_mp - VISIT_COST
            reward = target_reward
            is_late = False
        elif days_diff == 0:
            # On time
            day_leave = day_arrive
            mp_leave = max(mp_arrive - VISIT_COST, 0)
            reward = target_reward
            is_late = False
        else:
            # Late
            day_leave = day_arrive
            mp_leave = max(mp_arrive - VISIT_COST, 0)
            reward = 0
            is_late = True

        return {
            "obj": target_obj,
            "day": day_leave,
            "mp": mp_leave,
            "reward": reward,
            "is_late": is_late,
            "day_arrive": day_arrive,
        }

    # ------------------------------------------------------------------
    # Full hero journey
    # ------------------------------------------------------------------

    def hero_journey(self, hero_id: int, route: list[int]) -> list[dict]:
        state = {"obj": 0, "day": 1, "mp": self.hero_mp.get(hero_id, 0)}
        rows = []
        for obj in route:
            step = self.simulate_step(hero_id, state, obj)
            rows.append({"hero_id": hero_id, **step})
            state = {"obj": step["obj"], "day": step["day"], "mp": step["mp"]}
        return rows

    # ------------------------------------------------------------------
    # Evaluate full solution (DataFrame with hero_id, object_id columns)
    # ------------------------------------------------------------------

    def evaluate(self, submit: pd.DataFrame) -> int:
        if submit is None or len(submit) == 0:
            return 0

        # Clean: valid ids, remove duplicates
        submit = submit[
            submit["hero_id"].between(1, 100) & submit["object_id"].between(1, 700)
        ].copy()
        submit = submit.drop_duplicates(subset=["object_id"], keep="first")

        total_reward = 0
        max_hero = 0

        for hero_id, grp in submit.groupby("hero_id"):
            route = grp["object_id"].tolist()
            journey = self.hero_journey(hero_id, route)
            total_reward += sum(s["reward"] for s in journey)
            if hero_id > max_hero:
                max_hero = hero_id

        return int(total_reward - max_hero * HERO_COST)

    def evaluate_detailed(self, submit: pd.DataFrame) -> pd.DataFrame:
        """Return full step-by-step breakdown."""
        if submit is None or len(submit) == 0:
            return pd.DataFrame()

        submit = submit[
            submit["hero_id"].between(1, 100) & submit["object_id"].between(1, 700)
        ].copy()
        submit = submit.drop_duplicates(subset=["object_id"], keep="first")

        all_rows = []
        for hero_id, grp in submit.groupby("hero_id"):
            route = grp["object_id"].tolist()
            journey = self.hero_journey(hero_id, route)
            all_rows.extend(journey)

        return pd.DataFrame(all_rows) if all_rows else pd.DataFrame()
