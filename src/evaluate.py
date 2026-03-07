"""
evaluate.py
Evaluate any submission CSV and print a detailed score breakdown.

Usage:
    python src/evaluate.py solutions/submit.csv
    python src/evaluate.py solutions/submit.csv --data data/ --detail
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

# Ensure src/ is importable
sys.path.insert(0, str(Path(__file__).parent))
from simulator import HeroesSimulator, HERO_COST


def evaluate_file(submit_path: str, data_path: str = "data/",
                  show_detail: bool = False) -> int:
    sim = HeroesSimulator(data_path)
    submit = pd.read_csv(submit_path)

    score = sim.evaluate(submit)

    print(f"\n{'='*55}")
    print(f"  Submission : {submit_path}")

    # Hero stats
    valid = submit[
        submit["hero_id"].between(1, 100) & submit["object_id"].between(1, 700)
    ].drop_duplicates(subset=["object_id"], keep="first")

    max_hero = int(valid["hero_id"].max()) if len(valid) else 0
    n_objects = len(valid)

    detail = sim.evaluate_detailed(submit)
    if len(detail):
        on_time = int((detail["reward"] > 0).sum())
        late = int((detail["is_late"]).sum())
        total_reward = int(detail["reward"].sum())
    else:
        on_time = late = total_reward = 0

    print(f"  Objects in submit : {n_objects} / {len(sim.obj_day)}")
    print(f"  On-time visits    : {on_time}")
    print(f"  Late visits       : {late} (no reward)")
    print(f"  Total reward      : {total_reward:,}")
    print(f"  Max hero_id       : {max_hero}")
    print(f"  Hero costs        : {max_hero * HERO_COST:,}")
    print(f"  ─────────────────────────────────────")
    print(f"  VRPTW Score       : {score:,}")
    print(f"{'='*55}\n")

    if show_detail and len(detail):
        by_hero = (
            detail.groupby("hero_id")
            .agg(
                objects=("obj", "count"),
                reward=("reward", "sum"),
                late=("is_late", "sum"),
            )
            .reset_index()
        )
        print(by_hero.to_string(index=False))
        print()

    return score


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Heroes VRPTW solution")
    parser.add_argument("submit", help="Path to submission CSV")
    parser.add_argument("--data", default="data/", help="Data directory")
    parser.add_argument("--detail", action="store_true", help="Print per-hero breakdown")
    args = parser.parse_args()

    evaluate_file(args.submit, data_path=args.data, show_detail=args.detail)
