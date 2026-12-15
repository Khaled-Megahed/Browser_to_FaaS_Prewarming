#!/usr/bin/env bash
# ينشر الدوال الثماني على Knative المحلي (kind). يحتاج docker وkind وkn.
# الاستخدام: bash deploy-knative.sh
set -euo pipefail
cd "$(dirname "$0")"
docker build -t dev.local/bookstore-fn:1 .
kind load docker-image dev.local/bookstore-fn:1
declare -A INIT=( [fn-home]=300 [fn-catalog]=500 [fn-search]=900 [fn-book]=400 [fn-reviews]=400 [fn-cart]=300 [fn-checkout]=600 [fn-invoice]=1000 )
# Note: cluster autoscaling scale-to-zero-grace-period is expected at 30s alongside the 60s window + 30s retention.
for fn in "${!INIT[@]}"; do
  kn service apply "$fn" --image dev.local/bookstore-fn:1 --env "FN=$fn" --env "INIT_MS=${INIT[$fn]}" \
    --annotation autoscaling.knative.dev/window=60s \
    --annotation autoscaling.knative.dev/scale-to-zero-pod-retention-period=30s \
    --scale-min 0 --scale-max 2 --concurrency-limit 10 --force
done
kn service list
