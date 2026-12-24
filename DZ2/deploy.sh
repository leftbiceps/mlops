#!/bin/sh
# Deploy into the requested namespace in the current kubectl context.
set -eu
cd "$(dirname "$0")"
ns=${1:?Usage: ./deploy.sh namespace}
ctx=$(kubectl config current-context)
kube() { kubectl --context "$ctx" -n "$ns" "$@"; }

printf 'Context %s, namespace %s\n' "$ctx" "$ns"
namespace=$(kube get namespace "$ns" --ignore-not-found -o name)
if [ -z "$namespace" ]; then
    kube create namespace "$ns"
fi
# Keep the password out of Git, command line arguments and last-applied annotations.
kube apply -f k8s/00-config.yaml
has_password=$(kube get secret inference-db -o go-template='{{if .data.password}}yes{{end}}')
if [ -z "$has_password" ]; then
    python3 -c '
import json, secrets
print(json.dumps({"stringData": {"password": secrets.token_urlsafe(32)}}))
' | kube patch secret inference-db --type=merge --patch-file=/dev/stdin
fi
kube apply -f k8s/
kube wait --for=condition=complete job/model-download --timeout=200s
kube rollout status deployment/feature-store --timeout=180s
kube rollout status deployment/inference --timeout=180s
kube get pods,svc,pvc,jobs,hpa
