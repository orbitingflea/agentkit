"""Portable POSIX sh thin git wrapper delegating git push to agentkit review git-push-gate."""

from __future__ import annotations

import shlex
from pathlib import Path

_WRAPPER_TEMPLATE = """#!/bin/sh
# Portable git wrapper enforcing agentkit review git-push-gate on git push.
set -eu

_canon_path() {
  if command -v readlink >/dev/null 2>&1; then
    if out=$(readlink -f -- "$1" 2>/dev/null); then
      printf '%s' "$out"
      return 0
    fi
  fi
  _dir=$(CDPATH= cd -- "$(dirname -- "$1")" 2>/dev/null && pwd -P) || return 1
  printf '%s/%s' "$_dir" "$(basename -- "$1")"
}

_find_real_git() {
  _self=$(_canon_path "$0") || _self="$0"
  _old_ifs=$IFS
  IFS=:
  for _dir in ${PATH:-}; do
    IFS=$_old_ifs
    [ -n "$_dir" ] || _dir=.
    _cand="$_dir/git"
    if [ -x "$_cand" ] && [ ! -d "$_cand" ]; then
      _cand_real=$(_canon_path "$_cand" 2>/dev/null || printf '%s' "$_cand")
      if [ "$_cand_real" != "$_self" ]; then
        printf '%s' "$_cand"
        return 0
      fi
    fi
  done
  IFS=$_old_ifs
  if [ -x /usr/bin/git ]; then
    _usr_real=$(_canon_path /usr/bin/git 2>/dev/null || printf '/usr/bin/git')
    if [ "$_usr_real" != "$_self" ]; then
      printf '/usr/bin/git'
      return 0
    fi
  fi
  return 1
}

_find_subcmd() {
  while [ "$#" -gt 0 ]; do
    case "$1" in
      -C|-c|--git-dir|--work-tree|--namespace|--exec-path|--config-env|--super-prefix|--list-cmds|--attr-source)
        shift
        [ "$#" -gt 0 ] && shift
        ;;
      --)
        shift
        [ "$#" -gt 0 ] && printf '%s' "$1"
        return 0
        ;;
      -*)
        shift
        ;;
      *)
        printf '%s' "$1"
        return 0
        ;;
    esac
  done
  return 0
}

REAL_GIT=$(_find_real_git) || {
  printf 'error: git wrapper could not locate real git binary\\n' >&2
  exit 127
}

SUBCMD=$(_find_subcmd "$@")
if [ "$SUBCMD" = "push" ]; then
  if ! command -v agentkit >/dev/null 2>&1; then
    printf 'error: git push blocked: agentkit binary not found in PATH\\n' >&2
    exit 1
  fi
  exec agentkit review git-push-gate__HOST_ARG__ --real-git "$REAL_GIT" --exec -- "$@"
fi

exec "$REAL_GIT" "$@"
"""


def render_git_wrapper(*, host_config: Path | None = None) -> str:
    """Render the portable POSIX sh thin git wrapper script."""
    host_arg = (
        ""
        if host_config is None
        else f" --host {shlex.quote(str(host_config.expanduser().resolve()))}"
    )
    return _WRAPPER_TEMPLATE.replace("__HOST_ARG__", host_arg)
