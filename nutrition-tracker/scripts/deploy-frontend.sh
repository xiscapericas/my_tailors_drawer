#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   API_URL=https://xxxx.execute-api.eu-west-1.amazonaws.com \
#   BUCKET=... DISTRIBUTION_ID=... \
#   ./scripts/deploy-frontend.sh

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
API_URL="${API_URL:?Set API_URL to the API Gateway endpoint}"
BUCKET="${BUCKET:?Set BUCKET to the website bucket name}"
DISTRIBUTION_ID="${DISTRIBUTION_ID:-}"

cd "$ROOT"
VITE_API_BASE_URL="$API_URL" npm run build -w @nutrition/frontend
aws s3 sync packages/frontend/dist "s3://${BUCKET}" --delete

if [[ -n "$DISTRIBUTION_ID" ]]; then
  aws cloudfront create-invalidation --distribution-id "$DISTRIBUTION_ID" --paths '/*'
fi

echo "Frontend deployed to s3://${BUCKET}"
