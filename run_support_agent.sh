#!/bin/zsh

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"

if ! "$PYTHON_BIN" -c "import googleapiclient, google_auth_oauthlib, google.auth.transport.requests" >/dev/null 2>&1; then
  echo "Installing required Python packages..."
  pip3 install google-api-python-client google-auth-httplib2 google-auth-oauthlib
fi

if [[ ! -f "$PROJECT_DIR/credentials.json" && -z "${GMAIL_CREDENTIALS_PATH:-}" ]]; then
  echo "Missing credentials.json in: $PROJECT_DIR"
  echo "Run ./setup_gmail_credentials.sh or set GMAIL_CREDENTIALS_PATH to your OAuth JSON file."
  exit 1
fi

"$PYTHON_BIN" support_agent.py
