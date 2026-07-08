#!/usr/bin/env bash
set -euo pipefail

JETSON_HOST="${JETSON_HOST:-100.69.93.80}"
JETSON_USER="${JETSON_USER:-luke}"
JETSON_KEY="${JETSON_KEY:-$HOME/.ssh/freuid_jetson}"
JETSON_REMOTE_DIR="${JETSON_REMOTE_DIR:-/home/$JETSON_USER/FREUID}"

SSH_BASE=(
  ssh
  -i "$JETSON_KEY"
  -o IdentitiesOnly=yes
  -o StrictHostKeyChecking=accept-new
)

target() {
  printf '%s@%s' "$JETSON_USER" "$JETSON_HOST"
}

usage() {
  cat <<EOF
Usage: $0 <command> [args...]

Environment:
  JETSON_HOST        Default: $JETSON_HOST
  JETSON_USER        Default: $JETSON_USER
  JETSON_KEY         Default: $JETSON_KEY
  JETSON_REMOTE_DIR  Default: $JETSON_REMOTE_DIR

Commands:
  init-key       Create the local SSH key if it does not exist
  print-key      Print the public key to authorize on the Jetson
  test           Check noninteractive SSH access
  shell          Open an interactive shell on the Jetson
  run <cmd...>   Run a command on the Jetson
  sync-code      Rsync repo code to the Jetson without local datasets/outputs
  sync-data      Rsync Kaggle archive to the Jetson and extract it there
  sync-results   Pull runs/ and submissions/ artifacts back from the Jetson

One-time Jetson setup:
  mkdir -p ~/.ssh
  chmod 700 ~/.ssh
  echo '<output of print-key>' >> ~/.ssh/authorized_keys
  chmod 600 ~/.ssh/authorized_keys
EOF
}

ensure_key() {
  if [[ -f "$JETSON_KEY" ]]; then
    return
  fi

  mkdir -p "$(dirname "$JETSON_KEY")"
  chmod 700 "$(dirname "$JETSON_KEY")"
  ssh-keygen -t ed25519 -f "$JETSON_KEY" -C "freuid-jetson-$(hostname)-$(date +%Y%m%d)" -N ""
}

command="${1:-}"
case "$command" in
  init-key)
    ensure_key
    printf 'Key ready: %s\n' "$JETSON_KEY"
    ;;
  print-key)
    ensure_key
    cat "$JETSON_KEY.pub"
    ;;
  test)
    ensure_key
    "${SSH_BASE[@]}" -o BatchMode=yes -o ConnectTimeout=8 "$(target)" \
      'printf "user=%s\nhost=%s\nkernel=%s\n" "$(id -un)" "$(hostname)" "$(uname -r)"'
    ;;
  shell)
    ensure_key
    "${SSH_BASE[@]}" "$(target)"
    ;;
  run)
    shift
    if [[ "$#" -eq 0 ]]; then
      usage
      exit 2
    fi
    ensure_key
    "${SSH_BASE[@]}" "$(target)" "$@"
    ;;
  sync-code)
    ensure_key
    "${SSH_BASE[@]}" "$(target)" mkdir -p "$JETSON_REMOTE_DIR"
    rsync -az --delete \
      -e "ssh -i $JETSON_KEY -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new" \
      --exclude '.git/' \
      --exclude '.env' \
      --exclude '.env.*' \
      --exclude '.kaggle/' \
      --exclude 'kaggle.json' \
      --exclude '.venv/' \
      --exclude '__pycache__/' \
      --exclude '*.pyc' \
      --exclude '*.pem' \
      --exclude '*.key' \
      --exclude '*.p8' \
      --exclude '*.p12' \
      --exclude 'id_*' \
      --exclude '*.pub' \
      --exclude 'data/' \
      --exclude 'demo/' \
      --exclude 'demo-captures/' \
      --exclude 'submissions/' \
      --exclude 'the-freuid-challenge-2026-ijcai-ecai/' \
      --exclude 'the-freuid-challenge-2026-ijcai-ecai.zip' \
      ./ "$(target):$JETSON_REMOTE_DIR/"
    ;;
  sync-data)
    ensure_key
    "${SSH_BASE[@]}" "$(target)" mkdir -p "$JETSON_REMOTE_DIR"
    rsync -ah --partial --append-verify --info=progress2 \
      -e "ssh -i $JETSON_KEY -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new" \
      the-freuid-challenge-2026-ijcai-ecai.zip \
      "$(target):$JETSON_REMOTE_DIR/"
    "${SSH_BASE[@]}" "$(target)" "cd '$JETSON_REMOTE_DIR' && python3 - <<'PY'
from pathlib import Path
from zipfile import ZipFile

archive = Path('the-freuid-challenge-2026-ijcai-ecai.zip')
out_dir = Path('the-freuid-challenge-2026-ijcai-ecai')
sentinel = out_dir / '.extract_complete'

if sentinel.exists():
    print(f'{out_dir} already extracted')
else:
    out_dir.mkdir(exist_ok=True)
    with ZipFile(archive) as zf:
        zf.extractall(out_dir)
    sentinel.write_text('ok\n', encoding='utf-8')
    print(f'extracted {archive} to {out_dir}')
PY"
    ;;
  sync-results)
    ensure_key
    mkdir -p runs submissions
    rsync -ah --partial --info=progress2 \
      -e "ssh -i $JETSON_KEY -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new" \
      "$(target):$JETSON_REMOTE_DIR/runs/" \
      runs/
    rsync -ah --partial --info=progress2 \
      -e "ssh -i $JETSON_KEY -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new" \
      "$(target):$JETSON_REMOTE_DIR/submissions/" \
      submissions/
    ;;
  -h|--help|help|"")
    usage
    ;;
  *)
    printf 'Unknown command: %s\n\n' "$command" >&2
    usage >&2
    exit 2
    ;;
esac
