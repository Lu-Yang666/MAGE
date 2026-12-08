"""Generate placeholder batches for the environment-driven training loop."""

import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/mage"))
    parser.add_argument("--train-rows", type=int, default=128)
    parser.add_argument("--val-rows", type=int, default=128)
    args = parser.parse_args()
    if args.train_rows < 1 or args.val_rows < 1:
        parser.error("Row counts must be positive.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prompt = [{"role": "user", "content": "Play the game."}]
    for split, rows in (("train", args.train_rows), ("val", args.val_rows)):
        table = pa.table({
            "prompt": [prompt] * rows,
            "data_source": ["mage"] * rows,
            "extra_info": [{"index": i} for i in range(rows)],
        })
        pq.write_table(table, args.output_dir / f"{split}.parquet")


if __name__ == "__main__":
    main()
