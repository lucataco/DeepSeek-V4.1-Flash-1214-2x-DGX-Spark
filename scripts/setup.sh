#!/usr/bin/env bash
# setup.sh — fetch the serving recipe at its pinned commit, apply this repo's patches, point it at the 1214 pack and
# Engram tables. Run on the head node (rank 0). Changes nothing outside ./recipe. The chat template is the recipe's own
# model/chat_template.jinja: TensorFold's native engine cannot compile 1214's (tests/check_served_template.py shows the two
# render the same prompt for every request the API accepts).
#   WORKER=user@10.0.0.1 scripts/setup.sh      # the worker as ssh reaches it over the ConnectX-7 link (key-based)
# Then: cd recipe && ./start.sh                  # first start downloads ~400 GB and writes the weight caches
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
RECIPE_REPO=https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks.git
RECIPE_REF=c7f2b85100f0a7b099c92a4e21825e30d93c9c51
DIR="$ROOT/recipe"
: "${WORKER:?set WORKER=user@address (the worker as ssh reaches it over the ConnectX-7 link)}"

if [[ ! -d "$DIR/.git" ]]; then
  git clone -q "$RECIPE_REPO" "$DIR"
fi
cd "$DIR"
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || { echo "error: $DIR has local changes; move them aside first" >&2; exit 1; }
git fetch -q origin "$RECIPE_REF" 2>/dev/null || true
git checkout -q --detach "$RECIPE_REF"
for p in "$ROOT"/patches/*.patch; do
  git apply --check "$p" && git apply "$p"
  echo "applied $(basename "$p")"
done

# Settings: scripts/local.sh is git-ignored by the recipe and read before its defaults (scripts/config.sh).
if [[ -f scripts/local.sh ]] && ! grep -q '^# ds41-1214 settings' scripts/local.sh; then
  cp scripts/local.sh "scripts/local.sh.bak.$(date +%s)"
fi
cat > scripts/local.sh <<EOF
# ds41-1214 settings (written by scripts/setup.sh; edit freely, setup.sh overwrites only this file)
WORKER=$WORKER
CONTEXT=\${CONTEXT:-262144}
POOL=\${POOL:-1048576}
PARALLEL=\${PARALLEL:-4}
REASONING_EFFORT=\${REASONING_EFFORT:-high}
# The 1214 EXL3 2.9 bpw pack (convert/ in this repo made it) and the official 1214 Engram tables
MODEL_ID=lucataco/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw
MODEL_REVISION=9aef1ff65d9b135f8e2772e315f40fde03566c87
ENGRAM_ID=deepseek-ai/DeepSeek-V4.1-Flash-1214
ENGRAM_REVISION=1589ebaad349c28fa53ee02584ff0b48c1728522
SERVED_NAME=DeepSeek-V4.1-Flash-1214
CONTAINER_NAME=dsv41-1214-exl3-tf
STATE_DIR=\$HOME/.local/state/dsv41-1214
# The Keys overlay is 1017-only
ABLIT=0
export MODEL=DeepSeek-V4.1-Flash-1214
EOF
DRY_RUN=1 ./start.sh >/dev/null 2>&1 && echo "DRY_RUN start passed" || echo "note: DRY_RUN=1 ./start.sh did not pass yet (run it in $DIR to see why; see docs/requirements.md there)"
echo "Ready: cd $DIR && ./start.sh"
