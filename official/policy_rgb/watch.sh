#!/usr/bin/env bash
# Periodic local telemetry for the lifetime of this run, no external services.
set -eu
L=logs/rgbsel_1225
O=outputs/rgbsel_1225/run
exec 8>"$L/telemetry.lock"
flock -n 8 || exit 0
end=$(cat "$L/day.deadline")
while true; do
    date -u +%FT%TZ
    tail -n 3 "$L/day.log"
    nvidia-smi | grep -E 'MiB /|[p]ython' || true
    cat /sys/fs/cgroup/memory.events
    for f in "$L"/fit*.log; do echo "$f"; tail -1 "$f"; done
    find "$O" -name 'resume.pt' -printf '%p %s %T+\n'
    find "$O" -name '*.jsonl' -printf '%T@ %p\n' | sort -rn | head -4 | cut -d' ' -f2- | xargs -r wc -l
    if [[ -e "$L/day.error" ]]; then cat "$L/day.error"; fi
    if [[ -e "$O/summary_3.json" ]] || grep -q 'QUEUE COMPLETE' "$L/day.log"; then break; fi
    left=$((end-$(date +%s)))
    ((left>0)) || break
    sleep $((left<1200 ? left : 1200))
done
