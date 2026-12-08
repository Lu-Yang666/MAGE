#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 || $1 != -d || ( $2 != small && $2 != all ) ]]; then
    echo "Usage: bash setup.sh -d small|all" >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mkdir -p data
catalog_url=https://huggingface.co/datasets/YWZBrandon/webshop-data/resolve/ce990fff5aee388db2706f07820c578ab68e0453

download() {
    local target="data/$1"
    if [[ ! -s $target ]]; then
        curl -fsSL --retry 2 "$catalog_url/$1" -o "$target.part"
        mv -- "$target.part" "$target"
    fi
}

if [[ $2 == small ]]; then
    download items_shuffle_1000.json
    download items_ins_v2_1000.json
    resources=search_engine/resources_1k
    index=search_engine/indexes_1k
else
    download items_shuffle.json
    download items_ins_v2.json
    resources=search_engine/resources
    index=search_engine/indexes
fi
download items_human_ins.json

if [[ ! -d $index ]]; then
    python search_engine/convert_product_file_format.py "$2" "$resources"
    index_tmp=$(mktemp -d "$index.XXXXXX")
    trap 'rm -rf -- "$index_tmp"' EXIT
    python -m pyserini.index.lucene \
        --collection JsonCollection \
        --input "$resources" \
        --index "$index_tmp" \
        --generator DefaultLuceneDocumentGenerator \
        --threads 1 --storePositions --storeDocvectors --storeRaw
    mv -T -- "$index_tmp" "$index"
fi
