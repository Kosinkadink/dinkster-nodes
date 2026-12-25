# Paths of one lane's checkouts for the Wan 2.2 TI2V 5B comparison with stock ComfyUI.
# Source it with LANE set to a directory that holds: Dinkster (engine checkout), harness
# (Dinkster at the workflow benchmark revision), dinkster-nodes, stock/ComfyUI with
# stock/venv, the runtime wheel under wheels/, and dk/ for the isolated installation.
# Reports and the inputs prepare_inputs.py writes go under EVIDENCE. INSTALLATION and
# WHEELS name another installation root under dk/ and the folder of the wheel it is built
# with, for a second runtime revision beside the first. NODES and MANAGED name another
# checkout of the packs and the folder its managed Wan pack source is built in.
: "${LANE:?set LANE to the lane directory}"
: "${GPU_UUID:?set GPU_UUID to the device to run on}"
EVIDENCE=${EVIDENCE:-$LANE/evidence/wan22-ti2v-5b}
INPUTS=$EVIDENCE/inputs
INSTALLATION=${INSTALLATION:-$LANE/dk/i}
WHEELS=${WHEELS:-$LANE/wheels}
NODES=${NODES:-$LANE/dinkster-nodes}
MANAGED=${MANAGED:-$LANE/managed}
MODELS=$LANE/dk/home/Dinkster/Models
STOCK_COMMIT=$(git -C "$LANE/stock/ComfyUI" rev-parse HEAD)
SEED=2374

# Supervisor commands on the isolated installation. Its home is inside the isolated root,
# so the engine grants no folder of the real account.
dkenv() {
  env -u VIRTUAL_ENV -u PYTHONPATH -u PYTHONHOME UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/.cache/uv}" \
    HOME="$LANE/dk/home" DINKSTER_HOME="$LANE/dk/home/.dinkster" \
    UV_PROJECT_ENVIRONMENT="$LANE/Dinkster/.run/bootstrap" UV_PYTHON_PREFERENCE=only-managed \
    uv run --project "$LANE/Dinkster" --locked --package dinkster-supervisor --no-dev --python 3.12 \
    python -m dinkster_supervisor.environment --root "$INSTALLATION" "$@"
}
