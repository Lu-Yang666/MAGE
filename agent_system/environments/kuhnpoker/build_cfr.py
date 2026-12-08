import pyspiel
import gzip
import pickle
from pathlib import Path
from open_spiel.python.algorithms import cfr

DEFAULT_CHECKPOINT = Path(__file__).with_name("cfr.pkl.gz")


def build_and_save_cfr(iterations=5000, save_path=DEFAULT_CHECKPOINT):
    if iterations < 1:
        raise ValueError("iterations must be positive")
    game = pyspiel.load_game("kuhn_poker")
    solver = cfr.CFRSolver(game)

    for i in range(iterations):
        solver.evaluate_and_update_policy()
        if (i+1) % 500 == 0:
            print(f"[CFR] Iteration {i+1}/{iterations}")

    avg_policy = solver.average_policy()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(save_path, "wb") as f:
        pickle.dump(avg_policy, f)

    print(f"Saved CFR avg policy to {save_path}")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build the Kuhn Poker CFR opponent checkpoint.")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()
    build_and_save_cfr(iterations=args.iterations, save_path=args.output)
