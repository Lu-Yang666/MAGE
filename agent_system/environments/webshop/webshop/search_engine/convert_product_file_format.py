"""Convert a WebShop catalog into Lucene documents."""

import argparse
import json
import sys
from pathlib import Path

WEBSHOP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEBSHOP_DIR))

from web_agent_site.engine.engine import load_products


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", choices=("small", "all"))
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()

    suffix = "_1000" if args.catalog == "small" else ""
    data_dir = WEBSHOP_DIR / "data"
    products, *_ = load_products(
        filepath=data_dir / f"items_shuffle{suffix}.json",
        attrpath=data_dir / f"items_ins_v2{suffix}.json",
        human_goals=False,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "documents.jsonl").open("w", encoding="utf-8") as out:
        for product in products:
            options = ", and ".join(
                f"{name}: {', '.join(values)}" for name, values in product["options"].items()
            )
            contents = " ".join([
                product["Title"],
                product["Description"],
                next(iter(product["BulletPoints"]), ""),
                options,
            ]).lower()
            out.write(json.dumps({"id": product["asin"], "contents": contents, "product": product}) + "\n")


if __name__ == "__main__":
    main()
