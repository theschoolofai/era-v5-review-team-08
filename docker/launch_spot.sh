#!/usr/bin/env bash
# v5prod spot launcher for an 8-GPU node (the lead 30 Nov, item 4). NOT RUN. Adapted from $V5_NOTES/Exp/v5-growth/launch/launch_spot.sh (28 Nov X13 recipe, TIME_BUDGET.md).
# Goal: "instance up" to "first training step" in 2 to 3 minutes (AMI path: driver, image and warm Triton cache baked in). Logs "T+<s> <phase>" to /var/log/v5_launch.log.
# Settings come from the launch template's environment; no ids, names or secrets are in this file:
#   V5_IMAGE      image (pre-pulled in the AMI; pulled here only as a fallback)
#   V5_BUCKET     s3 prefix holding shards/ (corpus shard-v1 files) and ckpt/<RUN_ID>/ (the v5/ckpt library layout: latest.json, commits.jsonl, step folders)
#   V5_RUN_ID     run name;  V5_NGPU  GPUs (default 8);  V5_SHARDS_FIRST  shard files needed before step 1 (default: all .json + .idx.npy + 2 payloads per group)
#   V5_TRAIN_CMD  the v5prod entry inside the container (OPEN ITEM: v5/run.py). Contract: torchrun-launched; resumes by itself through Checkpointer.restore (newest committed
#                 checkpoint under /ckpt, any world size: X38 logical view); prints FIRST_STEP_DONE after step 1; on SIGTERM saves and exits 75 (EXIT_RETRY).
set -uo pipefail
LOG=/var/log/v5_launch.log; T0=$(date +%s.%N)
ph() { printf 'T+%6.1fs %s\n' "$(echo "$(date +%s.%N) - $T0" | bc)" "$*" | tee -a "$LOG"; }
: "${V5_IMAGE:?}" "${V5_BUCKET:?}" "${V5_RUN_ID:?}" "${V5_TRAIN_CMD:?}"; NGPU=${V5_NGPU:-8}
NV=/mnt/nvme; [ -d "$NV" ] || NV=/var/lib/v5; mkdir -p "$NV/shards" "$NV/ckpt" "$NV/run"
ph "start (instance up)"
nvidia-smi -L >/dev/null 2>&1 && ph "gpus: $(nvidia-smi -L | wc -l) x $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)" || { ph "NO GPU / driver missing"; exit 3; }
if docker image inspect "$V5_IMAGE" >/dev/null 2>&1; then ph "image present (pre-pulled)"; else ph "image missing, pulling in background"; docker pull -q "$V5_IMAGE" >"$NV/run/pull.log" 2>&1 & PULL=$!; fi
# checkpoint: the v5 library reads latest.json + commits.jsonl and the committed step folder itself; we mirror the run prefix's pointer files first, then the newest step folder.
( s5cmd cp "$V5_BUCKET/ckpt/$V5_RUN_ID/latest.json" "$V5_BUCKET/ckpt/$V5_RUN_ID/commits.jsonl" "$NV/ckpt/$V5_RUN_ID/" >/dev/null 2>&1 \
  && P=$(python3 -c "import json;print(json.load(open('$NV/ckpt/$V5_RUN_ID/latest.json'))['path'])") \
  && s5cmd --numworkers 64 cp "$V5_BUCKET/ckpt/$V5_RUN_ID/$P/*" "$NV/ckpt/$V5_RUN_ID/$P/" >/dev/null \
  && ph "checkpoint ready ($P)" || ph "no checkpoint: fresh start"; touch "$NV/run/ckpt.done" ) &
# shards: every manifest and index first (small; the loader needs all groups), then the payloads in the background (memmap reads only what each step touches)
( s5cmd --numworkers 64 cp "$V5_BUCKET/shards/*.json" "$V5_BUCKET/shards/*.idx.npy" "$V5_BUCKET/shards/*.docs.parquet" "$NV/shards/" >/dev/null && ph "manifests + indexes ready"
  s5cmd --numworkers 64 cp "$V5_BUCKET/shards/*.bin" "$NV/shards/" >/dev/null && ph "all shard payloads ready"; touch "$NV/run/shards.done" ) &
[ -n "${PULL:-}" ] && wait "$PULL" && ph "image pulled"
docker run --rm --gpus all "$V5_IMAGE" python -m v5.selfcheck --gpu >"$NV/run/selfcheck.log" 2>&1 && ph "selfcheck ok" || { ph "SELFCHECK FAILED"; tee -a "$LOG" < "$NV/run/selfcheck.log"; exit 4; }
while [ ! -f "$NV/run/ckpt.done" ] || [ ! -f "$NV/run/shards.done" ]; do sleep 0.5; done; ph "inputs ready, starting trainer"
docker rm -f v5train >/dev/null 2>&1; rmdir "$NV/run/term.sent" 2>/dev/null
docker run -d --name v5train --gpus all --ipc=host --shm-size=16g --ulimit memlock=-1 -e V5_CORPUS_V1=/data/shards -e V5_EVENTS_DIR=/workspace/run/events -e V5_SIGTERM_BUDGET_S=90 -e V5_FINAL_CHECKPOINT_TIMEOUT_S=90 -e V5_VERIFY_MODE="${V5_VERIFY_MODE:-head}" \
  -v "$NV/shards:/data/shards:ro" -v "$NV/ckpt:/ckpt" -v "$NV/run:/workspace/run" \
  "$V5_IMAGE" torchrun --standalone --shutdown-timeout 100 --nproc_per_node "$NGPU" $V5_TRAIN_CMD --ckpt-local /ckpt --ckpt-remote "$V5_BUCKET/ckpt" --run-id "$V5_RUN_ID" >/dev/null
# spot notice (2 min): SIGTERM -> the trainer saves (SigtermFlag) and the library uploads before exit; then stop
# CRITIQUE3-infra P0.4 (H3): torchrun waits 100 s (was the 30 s default) before SIGKILL; the trainer waits at most V5_SIGTERM_BUDGET_S = 90 s for the upload
# (head verify; the full byte check happens at restore). A SIGTERM save is still best effort at Stage 1 size: keep interval saves frequent.
# V5_VERIFY_MODE=head (#2049, lab PR #2273): each commit compares the SHA-256 S3 kept at upload instead of downloading the whole
# checkpoint again; restore still downloads and hashes every file. The node sends head; an operator's full is kept.
# Both stop budgets are 90 s: V5_SIGTERM_BUDGET_S for the production trainer, V5_FINAL_CHECKPOINT_TIMEOUT_S for the lab's train_week2.py
# (its default is 600 s, longer than the Spot notice).
# All of it fits in the ~120 s Spot notice: up to 5 s to see it, 100 s here, node_agent.py SIGKILL at V5_STOP_DEADLINE_S=102, then the record upload.
# The container is not in this script's process group, so a SIGTERM to the script (node_agent.py) is forwarded to it. Both watchers may see the
# notice: mkdir is atomic, so the trainer gets SIGTERM once.
term_trainer() { mkdir "$NV/run/term.sent" 2>/dev/null || return 0; ph "$1: SIGTERM to trainer"; docker kill -s TERM v5train >/dev/null 2>&1; }
trap 'term_trainer "SIGTERM to launcher"' TERM
( while sleep 5; do
    TOK=$(curl -s -X PUT "http://169.254.169.254/latest/api/token" -H "X-aws-ec2-metadata-token-ttl-seconds: 60")
    curl -sf -H "X-aws-ec2-metadata-token: $TOK" http://169.254.169.254/latest/meta-data/spot/instance-action >/dev/null && { term_trainer "SPOT NOTICE"; break; }
  done ) &
# first-step report in the background: timeout runs in its own process group, so a SIGTERM to this script's group would not end it,
# and the trap above would wait for it (up to 900 s) before the trainer heard of a notice before step 1
( timeout 900 bash -c "docker logs -f v5train 2>&1 | grep -m1 FIRST_STEP_DONE" >/dev/null && ph "first step at T+$(printf '%.0f' "$(echo "$(date +%s.%N) - $T0" | bc)") s" || ph "NO FIRST STEP within 900 s" ) &
# exit with the trainer's code (75 retry, 78 hold, ...), which spot_launch.py supervise reads; a SIGTERM ends a wait early, so wait again
docker logs -f v5train 2>&1 | tee -a "$NV/run/train.log" &
for _ in 1 2 3; do CODE=$(docker wait v5train 2>/dev/null); [ -n "$CODE" ] && break; sleep 1; done
exit "${CODE:-1}"
