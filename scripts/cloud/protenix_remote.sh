#!/usr/bin/env bash
# Run only inside a fresh, unpacked Gate A job directory on the Linux GPU host.
set -euo pipefail
cases=(1vfb egfr)
if [[ $# -eq 1 && $1 == --adaptive ]]; then
    cases+=(3hfm)
elif [[ $# -eq 1 && $1 == --frame-aware ]]; then
    cases=(1vfb egfr 3hfm 4fqi_hl)
elif [[ $# -eq 1 && $1 == --iptm-diagnostic ]]; then
    cases=(egfr 3hfm)
    cp results/igv-gate-83b109ceef52/reports/{egfr,3hfm}.json data/protenix/
elif (( $# )); then
    echo "Expected no arguments, --adaptive, --frame-aware or --iptm-diagnostic" >&2
    exit 3
fi
umask 077
mkdir reports
exec > >(tee reports/run.log) 2>&1
sha256sum -c SHA256SUMS
cp SHA256SUMS reports/
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
image="igv-protenix:$(sha256sum SHA256SUMS | cut -c1-16)"
engine=(docker)
if ! docker info >/dev/null 2>&1; then
    sudo -n docker info >/dev/null
    engine=(sudo -n docker)
fi
"${engine[@]}" build -f docker/Dockerfile.protenix -t "$image" .
run=("${engine[@]}" run --rm --gpus all --network none --user "$(id -u):$(id -g)" -e HOME=/tmp
    -v "$PWD/data/protenix:/inputs:ro" -v "$PWD/reports:/reports" "$image")
"${run[@]}" python -m pytest -q -p no:cacheprovider tests/

# A numerical failure is a reportable outcome. Infrastructure failures have no report.
status=0
for case_id in "${cases[@]}"; do
    options=(--device cuda --seed 0 "$@")
    if [[ ${1:-} == --iptm-diagnostic ]]; then
        options+=(/inputs/"$case_id.json")
    elif [[ ${1:-} == --frame-aware && $case_id != 4fqi_hl ]]; then
        options+=(--iptm-only)
    fi
    # EX_TEMPFAIL is reserved for CUDA preflight, before loading the model.
    # Never retry a validation, numerical failure or a partial report.
    for attempt in 1 2 3; do
        code=0
        "${run[@]}" python scripts/protenix_gate_a.py "${options[@]}" \
            --checkpoint /inputs/protenix_base_default_v1.0.0.pt \
            --features "/inputs/gate_a/$case_id.pt" --output "/reports/$case_id.json" || code=$?
        if (( code != 75 || attempt == 3 )) || [[ -e "reports/$case_id.json" || -e "reports/$case_id.json.partial.jsonl" ]]; then
            break
        fi
        nvidia-smi || true
        sleep 10
    done
    if [[ ! -s "reports/$case_id.json" || ! -s "reports/$case_id.json.prov.json" || $code -gt 2 ]]; then
        echo "$case_id failed to produce a complete report" >&2
        exit 3
    fi
    if (( code == 1 || status == 0 )); then status=$code; fi
done
exit "$status"
