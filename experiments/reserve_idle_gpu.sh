# Source from the ICL checkout root. Keep fd 5 open for the life of the job.
gpu_is_idle() {
    local usage
    usage=$(nvidia-smi -i "$1" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits) || return 1
    awk -F', *' '$1 ~ /^[0-9]+$/ && $2 ~ /^[0-9]+$/ && $1 < 128 && $2 == 0 {ok=1} END {exit !ok}' <<<"$usage"
}

reserve_idle_gpu() {
    local uuid bus
    while read -r uuid bus; do
        exec 5>".local/teacher-${uuid}.lock"
        if flock -n 5 && gpu_is_idle "$uuid"; then
            ICL_GPU_UUID=$uuid
            ICL_GPU_BUS=$bus
            return 0
        fi
        exec 5>&-
    done < <(nvidia-smi --query-gpu=uuid,pci.bus_id,memory.used,utilization.gpu --format=csv,noheader,nounits |
        awk -F', *' '$1 ~ /^GPU-/ && $3 ~ /^[0-9]+$/ && $4 ~ /^[0-9]+$/ && $3 < 128 && $4 == 0 {print $1, $2}' | tac)
    return 1
}
