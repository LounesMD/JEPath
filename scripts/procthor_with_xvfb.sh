#!/usr/bin/env bash
# Run a command under a private headless X server, as the AI2-THOR Linux player needs one.
#
#   scripts/procthor_with_xvfb.sh <command> [args...]
#   scripts/procthor_with_xvfb.sh python eval_planning.py --benchmark procthor ...
#
# Starts `Xvfb :<n> -screen 0 1280x1024x24 -nolisten tcp` (the X server behind the released
# ProcTHOR frames), runs the command with DISPLAY=:<n>, and stops the X server when the command
# ends; the command's exit status is returned. Rendering is done by Mesa's software rasteriser
# (llvmpipe) through the X server's GLX: no GPU is used (docs/PROCTHOR.md).
#
# Environment:
#   XVFB_DISPLAY  display number (default: the first free one from 99 up)
#   XVFB          the Xvfb executable (default: Xvfb on PATH)
set -euo pipefail

if [ "$#" -eq 0 ]; then
  echo "usage: $0 <command> [args...]" >&2
  exit 64
fi
xvfb=${XVFB:-Xvfb}
if ! command -v "$xvfb" > /dev/null; then
  echo "$xvfb not found: install Xvfb (Debian / Ubuntu: apt install xvfb) or set XVFB" >&2
  exit 127
fi

taken() { [ -e "/tmp/.X11-unix/X$1" ] || [ -e "/tmp/.X$1-lock" ]; }
display=${XVFB_DISPLAY:-}
if [ -z "$display" ]; then
  display=99
  while taken "$display"; do
    display=$((display + 1))
    if [ "$display" -gt 999 ]; then
      echo "no free X display between :99 and :999" >&2
      exit 2
    fi
  done
elif taken "$display"; then
  echo "display :$display is taken (or stale: /tmp/.X$display-lock); pick another XVFB_DISPLAY" >&2
  exit 2
fi
if [ ! -d /tmp/.X11-unix ]; then
  mkdir -p /tmp/.X11-unix
  chmod 1777 /tmp/.X11-unix
fi

log=$(mktemp "${TMPDIR:-/tmp}/xvfb_${display}_XXXXXX.log")
"$xvfb" ":$display" -screen 0 1280x1024x24 -nolisten tcp > "$log" 2>&1 &
xvfb_pid=$!
cleanup() {
  kill "$xvfb_pid" 2> /dev/null || true
  wait "$xvfb_pid" 2> /dev/null || true
  rm -f "$log"
}
trap cleanup EXIT

for _ in $(seq 1 100); do
  [ -S "/tmp/.X11-unix/X$display" ] && break
  if ! kill -0 "$xvfb_pid" 2> /dev/null; then
    break
  fi
  sleep 0.1
done
if [ ! -S "/tmp/.X11-unix/X$display" ]; then
  echo "Xvfb did not start on :$display:" >&2
  cat "$log" >&2
  exit 3
fi

set +e
DISPLAY=":$display" "$@"
status=$?
set -e
exit "$status"
