#!/bin/bash
set -eu -o pipefail
cd "$(dirname "$0")"
tar cf - adapter.py fixture.py layout.json.gz input/config.json | ssh -o BatchMode=yes "${HEAD:?set HEAD=user@head-node}" 'set -eu; work=$(mktemp -d); cd "$work"; trap '\''rm -rf -- "$work"'\'' EXIT; tar xf -; python3 fixture.py fixture; du -sh fixture; for rank in 0 1; do
  docker run --rm --network none --memory 2g --user "$(id -u):$(id -g)" -v "$work/fixture:/fixture:ro" --entrypoint tf-dsv41-rank-cache ${IMAGE:-tensorfold-dsv41:exl3-tp2-8a98ae503d85} /fixture /tmp/index "$rank" 2 --index-only > "index-$rank"
  sha256sum "index-$rank"
done'
