"""Host-namespaced permanent v3 item IDs (Crockford base32) and channel slugs."""

from __future__ import annotations

import datetime
import json
import re
import time
from collections.abc import Collection
from pathlib import Path

from agentkit.memory._locks import (
    atomic_write_json,
    ensure_real_state_dir,
    file_lock,
    read_regular_bytes,
)
from agentkit.memory._types import (
    _CROCKFORD_ID_BODY,
    CHANNEL_SLUG_RE,
    HOST_TAG_RE,
    LOCAL_ITEM_ID_RE,
    SYNCED_ITEM_ID_RE,
    Item,
    Pool,
    ValidationError,
)
from agentkit.memory._yaml import parse_iso_epoch

CROCKFORD_ALPHABET: str = "0123456789abcdefghjkmnpqrstvwxyz"
_CHAR_TO_VAL: dict[str, int] = {ch: idx for idx, ch in enumerate(CROCKFORD_ALPHABET)}
_EPOCH_2020_UTC: int = int(
    datetime.datetime(2020, 1, 1, tzinfo=datetime.UTC).timestamp()
)
_MAX_MINUTE_VAL: int = 32**5 - 1
_MAX_SEQ_VAL: int = 32**4 - 1
_POOL_ORDER: dict[Pool, int] = {Pool.SYNCED: 0, Pool.LOCAL: 1}
LOCAL_ITEM_REF_RE: re.Pattern[str] = re.compile(rf"l-(?<!\wl-){_CROCKFORD_ID_BODY}\b")


def encode_base32(value: int, width: int) -> str:
    """Encode a non-negative integer into fixed-width lowercase Crockford base32."""
    if value < 0 or value >= 32**width:
        raise ValidationError(f"value {value} out of range for base32 width {width}")
    chars = ["0"] * width
    rem = value
    for idx in range(width - 1, -1, -1):
        chars[idx] = CROCKFORD_ALPHABET[rem & 31]
        rem >>= 5
    return "".join(chars)


def decode_base32(text: str) -> int:
    """Decode lowercase Crockford base32 string into a non-negative integer."""
    if not text:
        raise ValidationError("empty base32 string")
    value = 0
    for ch in text:
        digit = _CHAR_TO_VAL.get(ch)
        if digit is None:
            raise ValidationError(
                f"invalid Crockford base32 character {ch!r} in {text!r}"
            )
        value = (value << 5) | digit
    return value


def validate_host_tag(tag: str) -> str:
    """Validate a 2-char Crockford base32 host tag containing at least one letter."""
    if not isinstance(tag, str) or not HOST_TAG_RE.match(tag):
        raise ValidationError(
            f"invalid host tag {tag!r}: expected 2 lowercase Crockford base32 chars "
            "with at least one letter"
        )
    return tag


def validate_channel_slug(slug: str) -> str:
    """Validate a v3 channel slug (`^[a-z][a-z0-9-]{0,31}$`)."""
    if not isinstance(slug, str) or not CHANNEL_SLUG_RE.match(slug):
        raise ValidationError(f"invalid channel slug: {slug!r}")
    return slug


def pool_for_item_id(item_id: str) -> Pool:
    """Return the pool owning `item_id` (`s-<11b32>` -> synced, `l-<11b32>` -> local)."""
    if SYNCED_ITEM_ID_RE.match(item_id):
        return Pool.SYNCED
    if LOCAL_ITEM_ID_RE.match(item_id):
        return Pool.LOCAL
    raise ValidationError(f"invalid v3 item id: {item_id!r}")


def validate_item_id(item_id: str, *, pool: Pool | None = None) -> str:
    """Validate a host-namespaced permanent v3 item identifier."""
    detected = pool_for_item_id(item_id)
    if pool is not None and detected is not pool:
        prefix = "s-" if pool is Pool.SYNCED else "l-"
        raise ValidationError(
            f"{pool.value} item id must start with {prefix!r}: {item_id!r}"
        )
    return item_id


def item_sort_key(item_id: str) -> tuple[int, str]:
    """Deterministic sort key: synced before local, then lexicographical chronological ID."""
    try:
        pool = pool_for_item_id(item_id)
    except ValidationError:
        return (2, item_id)
    return (_POOL_ORDER[pool], item_id)


def _format_id(pool: Pool, minute: int, host_tag: str, seq: int) -> str:
    prefix = "s" if pool is Pool.SYNCED else "l"
    return f"{prefix}-{encode_base32(minute, 5)}{host_tag}{encode_base32(seq, 4)}"


def _load_seq_state(seq_path: Path) -> tuple[int, int] | None:
    if not seq_path.exists():
        return None
    raw = read_regular_bytes(seq_path)
    if raw is None:
        raise ValidationError(f"id sequence file is not a regular file: {seq_path}")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValidationError(f"corrupt id sequence file {seq_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValidationError(f"corrupt id sequence file {seq_path}")
    minute = data.get("minute")
    seq = data.get("seq")
    if (
        isinstance(minute, bool)
        or not isinstance(minute, int)
        or isinstance(seq, bool)
        or not isinstance(seq, int)
        or minute < 0
        or seq < 0
    ):
        raise ValidationError(f"invalid id sequence values in {seq_path}")
    return minute, seq


def mint_item_id(
    pool: Pool,
    *,
    host_tag: str,
    state_dir: Path,
    now_epoch: float | None = None,
    existing_ids: Collection[str] = (),
) -> str:
    """Mint the next monotonic host-namespaced ID, persisted in `<state_dir>/id-seq-<pool>`."""
    validate_host_tag(host_tag)
    real_state = ensure_real_state_dir(state_dir)
    seq_path = real_state / f"id-seq-{pool.value}"
    lock_path = real_state / "locks" / f"id-seq-{pool.value}.lock"
    now = time.time() if now_epoch is None else now_epoch
    wall_minute = max(0, int((now - _EPOCH_2020_UTC) // 60))
    if wall_minute > _MAX_MINUTE_VAL:
        raise ValidationError("timestamp exceeds 5-char Crockford base32 minute range")

    with file_lock(lock_path):
        saved = _load_seq_state(seq_path)
        if saved is None:
            minute, seq = wall_minute, 0
        else:
            saved_minute, saved_seq = saved
            if wall_minute > saved_minute:
                minute, seq = wall_minute, 0
            else:
                minute, seq = saved_minute, saved_seq + 1
        while True:
            if seq > _MAX_SEQ_VAL:
                minute += 1
                seq = 0
            if minute > _MAX_MINUTE_VAL:
                raise ValidationError("exhausted 5-char minute counter")
            candidate = _format_id(pool, minute, host_tag, seq)
            if candidate not in existing_ids:
                break
            seq += 1
        atomic_write_json(seq_path, {"minute": minute, "seq": seq})
        return candidate


def item_id_created_epoch(item_id: str) -> float:
    """Decode the UTC epoch timestamp embedded in a v3 item ID's 5-char minute prefix."""
    try:
        minutes = decode_base32(item_id[2:7])
    except (IndexError, ValidationError):
        return 0.0
    return float(_EPOCH_2020_UTC + minutes * 60)


def item_created_epoch(item_id: str, item: Item | None) -> float:
    """Return creation epoch for `item_id` from `item.recorded_at` or ID timestamp."""
    ts = parse_iso_epoch(item.recorded_at) if item is not None else None
    return ts if ts is not None else item_id_created_epoch(item_id)


def extract_local_item_id_refs(text: str) -> set[str]:
    """Return local v3 item IDs (`l-...`) referenced as bare IDs in `text`."""
    return set(LOCAL_ITEM_REF_RE.findall(text))
