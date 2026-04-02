#!/bin/zsh

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
TARGET_FILE="$PROJECT_DIR/credentials.json"
DOWNLOADS_DIR="$HOME/Downloads"

if [[ ! -d "$DOWNLOADS_DIR" ]]; then
  echo "Downloads folder not found: $DOWNLOADS_DIR"
  exit 1
fi

MATCHES=()
while IFS= read -r file; do
  MATCHES+=("$file")
done < <(
  find "$DOWNLOADS_DIR" -maxdepth 1 -type f \
    \( -iname "*client*secret*.json" -o -iname "*oauth*.json" -o -iname "*credentials*.json" \) \
    | head -n 5
)

if [[ ${#MATCHES[@]} -eq 0 ]]; then
  echo "No likely OAuth JSON file found in $DOWNLOADS_DIR"
  echo "Download the Desktop app OAuth credentials JSON from Google Cloud Console, then run this script again."
  exit 1
fi

SOURCE_FILE="${MATCHES[1]}"

if [[ -f "$TARGET_FILE" ]]; then
  echo "credentials.json already exists at: $TARGET_FILE"
  echo "Not overwriting it automatically."
  echo "If you want to overwrite it, run:"
  echo "cp \"$SOURCE_FILE\" \"$TARGET_FILE\""
  exit 0
fi

cp "$SOURCE_FILE" "$TARGET_FILE"
echo "Copied Gmail OAuth credentials:"
echo "From: $SOURCE_FILE"
echo "To:   $TARGET_FILE"
