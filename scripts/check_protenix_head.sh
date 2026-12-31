#!/usr/bin/env bash
# Run the Stage 0 source audit on CPU without installing Protenix into igv.
set -euo pipefail
cd "$(dirname "$0")/.."

work=$(mktemp -d "${TMPDIR:-/tmp}/igv-protenix.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
source_dir="$work/Protenix"
revision=d3b4db6a121dd4584edd85e93744239325a2b72e
git clone --quiet --depth 1 --branch v1.1.0 https://github.com/bytedance/Protenix.git "$source_dir"
if [[ "$(git -C "$source_dir" rev-parse HEAD)" != "$revision" ]]; then
    echo "Protenix v1.1.0 differs from audited commit $revision" >&2
    exit 1
fi

uv venv --python 3.12 "$work/env"
python="$work/env/bin/python"
uv pip install --python "$python" --torch-backend cpu \
    torch==2.7.1 numpy==2.4.1 scipy==1.18.1 optree==0.17.0 \
    rdkit==2025.9.3 ml_collections==1.1.0 pytest==9.2.0
export IGV_TEST_PROTENIX=1 PYTHONPATH="$PWD/src:$source_dir" LAYERNORM_TYPE=torch
"$python" -m pytest -q tests/test_protenix_*.py
if [[ "${1:-}" == "--prepare" || "${1:-}" == "--dimers" ]]; then
    uv pip install --python "$python" biotite==1.4.0 biopython==1.85 pandas==2.3.1 \
        pyyaml==6.0.2 modelcif==1.4 gemmi==0.6.7 pdbeccdutils==1.0.0 tqdm==4.67.1 \
        fair-esm==2.0.0 scikit-learn==1.7.1 requests
    if [[ "$1" == "--dimers" ]]; then
        "$python" scripts/19_capture_dimers.py
        "$python" scripts/20_dimer_ig.py
        "$python" scripts/22_verify_dimers.py
    else
        "$python" scripts/prepare_protenix_gate.py "${@:2}"
    fi
elif [[ "${1:-}" == "--subspace-smoke" ]]; then
    "$python" scripts/18_subspace_ig.py "${@:2}"
elif (( $# )); then
    "$python" scripts/protenix_gate_a.py --device cpu "$@"
fi
