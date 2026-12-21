"""v3 channel index codec, derived L0 buffer, corrupt-index guard, and pool overlay merge."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast, get_args

from agentkit._markdown import render
from agentkit.memory import (
    ITEM_ID_RE,
    MAX_CHANNEL_LABEL_CHARS,
    Pool,
    RevisionMarker,
    StoreLayout,
    ValidationError,
)
from agentkit.memory._conflicts import (
    ConflictRecord,
    RedirectEntry,
    parse_conflicts_json,
    parse_redirects_text,
    reconcile_cross_pool_conflict,
    resolve_redirect,
)
from agentkit.memory._ids import item_sort_key, validate_channel_slug, validate_item_id
from agentkit.memory._journal import read_locked_pools
from agentkit.memory._locks import read_regular_bytes
from agentkit.memory._store import (
    format_channel_header,
    pool_channels_dir,
    pool_conflicts_path,
    pool_items_dir,
    pool_redirects_path,
    pool_store_toml_path,
    read_markdown_with_revision,
    resolve_target_pools,
    verify_v3_store,
)
from agentkit.memory._yaml import (
    parse_frontmatter_fields,
    split_frontmatter,
    validate_iso_date,
)

ChannelScan = Literal["always", "matched"]
_REQUIRED_CHANNEL_KEYS: frozenset[str] = frozenset(
    {"channel", "label", "scan", "checked"}
)
_VALID_SCANS: frozenset[str] = frozenset(get_args(ChannelScan))
_CHILD_CHANNEL_PREFIX = "@channel:"


def channel_sort_key(slug: str) -> tuple[int, str]:
    """Canonical channel sort key placing `global` first, then lexicographical slug."""
    return (0 if slug == "global" else 1, slug)


def is_channel_oversized(member_count: int, drawer_soft_max: int) -> bool:
    """Return True when a channel exceeds the soft drawer maximum."""
    return member_count > drawer_soft_max


def is_channel_undersized(slug: str, member_count: int, drawer_soft_min: int) -> bool:
    """Return True when a non-`global` channel falls below the soft drawer minimum."""
    return slug != "global" and member_count < drawer_soft_min


@dataclass(frozen=True, slots=True)
class Channel:
    """One pool-local channel index parsed from `<pool>/v3/channels/<slug>.md`."""

    slug: str
    pool: Pool
    label: str
    scan: ChannelScan
    checked: str
    members: tuple[str, ...]
    child_channels: tuple[str, ...] = ()
    path: Path | None = None
    revision: RevisionMarker | None = None


@dataclass(frozen=True, slots=True)
class MergedChannel:
    """Overlay-merged channel across `synced` and `local` pools."""

    slug: str
    label: str
    scan: ChannelScan
    checked_synced: str | None
    checked_local: str | None
    synced_members: tuple[str, ...]
    local_members: tuple[str, ...]

    @property
    def all_members(self) -> tuple[str, ...]:
        return (*self.synced_members, *self.local_members)


@dataclass(frozen=True, slots=True)
class PoolRouting:
    """Consistent read snapshot of one pool's routing metadata and derived L0 buffer."""

    pool: Pool
    root: Path
    item_ids: tuple[str, ...]
    channels: Mapping[str, Channel]
    buffer_ids: tuple[str, ...]
    conflicts: tuple[ConflictRecord, ...]
    redirects: tuple[RedirectEntry, ...]


@dataclass(frozen=True, slots=True)
class RoutingSnapshot:
    """Consistent overlay-merged routing snapshot across configured v3 pools."""

    pools: Mapping[Pool, PoolRouting]
    channels: Mapping[str, MergedChannel]
    buffer_ids: tuple[str, ...]
    item_channels: Mapping[str, tuple[str, ...]]
    conflicts: tuple[ConflictRecord, ...]
    redirects: Mapping[str, RedirectEntry]


def _validate_channel_meta(
    slug: str, label: str, scan: str, checked: str | None = None
) -> ChannelScan:
    if not label.strip() or "\n" in label or "\r" in label:
        raise ValidationError("channel label must be a non-empty single line")
    if len(label) > MAX_CHANNEL_LABEL_CHARS:
        raise ValidationError(
            f"channel label length {len(label)} exceeds {MAX_CHANNEL_LABEL_CHARS}-char limit"
        )
    if scan not in _VALID_SCANS:
        raise ValidationError(
            f"invalid channel scan {scan!r}; expected 'always' or 'matched'"
        )
    if slug == "global" and scan != "always":
        raise ValidationError(render("memory/feedback#global"))
    if checked is not None:
        validate_iso_date(checked, field="checked")
    return cast(ChannelScan, scan)


def parse_channel_text(
    raw: str,
    *,
    pool: Pool,
    expected_slug: str,
    path: Path | None = None,
    revision: RevisionMarker | None = None,
) -> Channel:
    """Parse and validate a `<pool>/v3/channels/<slug>.md` file."""
    validate_channel_slug(expected_slug)
    fm_text, body_raw = split_frontmatter(raw)
    fields = parse_frontmatter_fields(fm_text, allowed_keys=_REQUIRED_CHANNEL_KEYS)
    missing = sorted(_REQUIRED_CHANNEL_KEYS - set(fields.keys()))
    if missing:
        raise ValidationError(
            f"channel missing required frontmatter keys: {', '.join(missing)}"
        )

    slug = fields["channel"]
    label = fields["label"]
    scan = fields["scan"]
    checked = fields["checked"]
    assert (
        isinstance(slug, str)
        and isinstance(label, str)
        and isinstance(scan, str)
        and isinstance(checked, str)
    )
    validate_channel_slug(slug)
    if slug != expected_slug:
        raise ValidationError(
            f"channel frontmatter {slug!r} != filename stem {expected_slug!r}"
        )
    scan_lit = _validate_channel_meta(slug, label, scan, checked)

    members: list[str] = []
    children: list[str] = []
    seen_members: set[str] = set()
    for line_no, raw_line in enumerate(body_raw.splitlines(), start=1):
        entry = raw_line.strip()
        if not entry:
            continue
        if entry.startswith(_CHILD_CHANNEL_PREFIX):
            child_slug = entry[len(_CHILD_CHANNEL_PREFIX) :].strip()
            validate_channel_slug(child_slug)
            children.append(child_slug)
            continue
        validate_item_id(entry, pool=pool)
        if entry in seen_members:
            raise ValidationError(
                f"duplicate member {entry!r} in channel {slug!r} (line {line_no})"
            )
        seen_members.add(entry)
        members.append(entry)

    return Channel(
        slug=slug,
        pool=pool,
        label=label,
        scan=scan_lit,
        checked=checked,
        members=tuple(members),
        child_channels=tuple(children),
        path=path,
        revision=revision,
    )


def load_channel(path: Path, *, pool: Pool) -> Channel:
    """Read and parse one `<pool>/v3/channels/<slug>.md` file."""
    text, revision = read_markdown_with_revision(path, kind="channel")
    return parse_channel_text(
        text, pool=pool, expected_slug=path.stem, path=path, revision=revision
    )


def format_channel(
    slug: str,
    label: str,
    scan: ChannelScan,
    checked: str,
    members: Sequence[str],
    *,
    pool: Pool | None = None,
) -> str:
    """Serialize one v3 channel index with sorted deduplicated member IDs."""
    validate_channel_slug(slug)
    _validate_channel_meta(slug, label, scan, checked)
    validated = sorted(
        {validate_item_id(m, pool=pool) for m in members}, key=item_sort_key
    )
    header = format_channel_header(slug, label, scan, checked)
    return header + "".join(mid + "\n" for mid in validated)


def _scan_valid_item_ids(items_dir: Path, pool: Pool) -> tuple[str, ...]:
    if not items_dir.is_dir():
        return ()
    ids: list[str] = []
    prefix = "s-" if pool is Pool.SYNCED else "l-"
    with os.scandir(items_dir) as it:
        for entry in it:
            if not entry.name.endswith(".md"):
                continue
            if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                continue
            stem = entry.name[:-3]
            if stem.startswith(prefix) and ITEM_ID_RE.match(stem):
                ids.append(stem)
    ids.sort(key=item_sort_key)
    return tuple(ids)


def derive_buffer_ids(
    item_ids: Sequence[str], channels: Mapping[str, Channel]
) -> tuple[str, ...]:
    """Derive L0 buffer IDs: valid item IDs not assigned to any channel."""
    filed: set[str] = set()
    for ch in channels.values():
        filed.update(ch.members)
    return tuple(sorted((i for i in item_ids if i not in filed), key=item_sort_key))


def _read_optional_utf8(path: Path, label: str) -> str | None:
    if not path.exists():
        return None
    raw = read_regular_bytes(path)
    if raw is None:
        raise ValidationError(f"{label} must be a regular file")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValidationError(f"{label} is not valid UTF-8: {exc}") from exc


def _load_pool_routing_unlocked(pool_root: Path, pool: Pool) -> PoolRouting:
    verify_v3_store(pool_root, pool)
    items_dir = pool_items_dir(pool_root, pool)
    channels_dir = pool_channels_dir(pool_root, pool)
    item_ids = _scan_valid_item_ids(items_dir, pool)

    channels: dict[str, Channel] = {}
    if channels_dir.is_dir():
        for entry in sorted(channels_dir.iterdir(), key=lambda p: p.name):
            if entry.suffix != ".md" or entry.is_symlink() or not entry.is_file():
                continue
            ch = load_channel(entry, pool=pool)
            channels[ch.slug] = ch
    elif item_ids:
        raise ValidationError(
            f"{pool.value} pool has {len(item_ids)} items but missing channels/ directory"
        )

    if item_ids and "global" not in channels:
        raise ValidationError(
            f"corrupt-index guard: non-empty {pool.value} pool missing v3/channels/global.md"
        )

    c_text = _read_optional_utf8(
        pool_conflicts_path(pool_root, pool), f"{pool.value} conflicts.json"
    )
    conflicts = parse_conflicts_json(c_text, pool=pool) if c_text is not None else ()

    r_text = _read_optional_utf8(
        pool_redirects_path(pool_root, pool), f"{pool.value} redirects.tsv"
    )
    redirects = parse_redirects_text(r_text, pool=pool) if r_text is not None else ()

    return PoolRouting(
        pool=pool,
        root=pool_root,
        item_ids=item_ids,
        channels=channels,
        buffer_ids=derive_buffer_ids(item_ids, channels),
        conflicts=conflicts,
        redirects=redirects,
    )


def load_pool_redirect_targets(
    root: Path, pool: Pool
) -> dict[str, tuple[tuple[str, ...], tuple[str, ...]]]:
    """Resolve `redirects.tsv` for `pool` to `{old_id: (all_targets, live_targets)}`."""
    try:
        text = _read_optional_utf8(
            pool_redirects_path(root, pool), f"{pool.value} redirects.tsv"
        )
        entries = parse_redirects_text(text, pool=pool) if text is not None else ()
    except ValidationError:
        return {}
    if not entries:
        return {}
    by_old = {e.old_id: e for e in entries}
    items_dir = pool_items_dir(root, pool)
    out: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
    for old_id in by_old:
        try:
            targets = resolve_redirect(old_id, by_old)
        except ValidationError:
            continue
        live = tuple(
            t
            for t in targets
            if (items_dir / f"{t}.md").is_file()
            and not (items_dir / f"{t}.md").is_symlink()
        )
        out[old_id] = (targets, live)
    return out


def _merge_channel_labels(s_ch: Channel | None, l_ch: Channel | None) -> str:
    if s_ch is None:
        return l_ch.label if l_ch is not None else ""
    if l_ch is None:
        return s_ch.label
    if bool(s_ch.members) != bool(l_ch.members):
        return s_ch.label if s_ch.members else l_ch.label
    s_label = s_ch.label.strip()
    l_label = l_ch.label.strip()
    if s_label == l_label:
        return s_label
    return f"{s_label} | {l_label}"


def _routing_needs_synced(layout: StoreLayout, target_pools: tuple[Pool, ...]) -> bool:
    return Pool.SYNCED in target_pools or (
        Pool.LOCAL in target_pools and layout.synced is not None
    )


def _load_routing_unlocked(
    layout: StoreLayout,
    target_pools: tuple[Pool, ...],
    *,
    skip_uninitialized: bool = False,
) -> RoutingSnapshot:
    need_synced = _routing_needs_synced(layout, target_pools)
    loaded: dict[Pool, PoolRouting] = {}
    synced_ctx: PoolRouting | None = None
    if layout.synced is not None and need_synced:
        if Pool.SYNCED in target_pools:
            if (
                not skip_uninitialized
                or pool_store_toml_path(layout.synced, Pool.SYNCED).exists()
            ):
                synced_ctx = _load_pool_routing_unlocked(layout.synced, Pool.SYNCED)
                loaded[Pool.SYNCED] = synced_ctx
        else:
            try:
                synced_ctx = _load_pool_routing_unlocked(layout.synced, Pool.SYNCED)
            except (ValidationError, OSError):
                synced_ctx = None
    if (
        layout.local is not None
        and Pool.LOCAL in target_pools
        and (
            not skip_uninitialized
            or pool_store_toml_path(layout.local, Pool.LOCAL).exists()
        )
    ):
        loaded[Pool.LOCAL] = _load_pool_routing_unlocked(layout.local, Pool.LOCAL)

    if not loaded:
        raise ValidationError("no initialized v3 memory pools found")

    synced_item_set = set(synced_ctx.item_ids) if synced_ctx is not None else set()
    synced_redir_map = (
        {e.old_id: e for e in synced_ctx.redirects} if synced_ctx is not None else {}
    )

    merged_channels: dict[str, MergedChannel] = {}
    all_slugs: set[str] = set()
    for pr in loaded.values():
        all_slugs.update(pr.channels.keys())
    for slug in sorted(all_slugs):
        s_ch = loaded[Pool.SYNCED].channels.get(slug) if Pool.SYNCED in loaded else None
        l_ch = loaded[Pool.LOCAL].channels.get(slug) if Pool.LOCAL in loaded else None
        label = _merge_channel_labels(s_ch, l_ch)
        scan: ChannelScan = (
            s_ch.scan
            if s_ch is not None
            else (l_ch.scan if l_ch is not None else "matched")
        )
        merged_channels[slug] = MergedChannel(
            slug=slug,
            label=label,
            scan=scan,
            checked_synced=s_ch.checked if s_ch is not None else None,
            checked_local=l_ch.checked if l_ch is not None else None,
            synced_members=s_ch.members if s_ch is not None else (),
            local_members=l_ch.members if l_ch is not None else (),
        )

    item_ch_map: dict[str, list[str]] = {}
    for pr in loaded.values():
        for item_id in pr.item_ids:
            item_ch_map.setdefault(item_id, [])
        for slug, ch in pr.channels.items():
            for mid in ch.members:
                item_ch_map.setdefault(mid, []).append(slug)

    buffer_ids = sorted(
        (i for pr in loaded.values() for i in pr.buffer_ids), key=item_sort_key
    )
    all_conflicts: list[ConflictRecord] = []
    if Pool.SYNCED in loaded:
        all_conflicts.extend(loaded[Pool.SYNCED].conflicts)
    if Pool.LOCAL in loaded:
        for rec in loaded[Pool.LOCAL].conflicts:
            all_conflicts.append(
                reconcile_cross_pool_conflict(
                    rec,
                    synced_root=layout.synced,
                    synced_item_ids=synced_item_set,
                    synced_redirects=synced_redir_map,
                )
            )

    all_redirects: dict[str, RedirectEntry] = {}
    for pr in loaded.values():
        for redir in pr.redirects:
            all_redirects[redir.old_id] = redir

    return RoutingSnapshot(
        pools=loaded,
        channels=merged_channels,
        buffer_ids=tuple(buffer_ids),
        item_channels={k: tuple(sorted(v)) for k, v in item_ch_map.items()},
        conflicts=tuple(all_conflicts),
        redirects=all_redirects,
    )


@contextlib.contextmanager
def open_routing_locked(
    synced: Path | None,
    local: Path | None,
    *,
    state_dir: Path,
    pools: Sequence[Pool] = (),
    require_configured: bool = True,
) -> Generator[RoutingSnapshot | None]:
    """Hold `LOCK_SH` over target pools and yield a snapshot-consistent `RoutingSnapshot`."""
    layout = StoreLayout(synced=synced, local=local)
    target_pools = resolve_target_pools(
        layout, pools, require_configured=require_configured
    )
    if not target_pools:
        yield None
        return
    need_synced = _routing_needs_synced(layout, target_pools)
    need_local = Pool.LOCAL in target_pools
    with read_locked_pools(state_dir, synced=need_synced, local=need_local):
        yield _load_routing_unlocked(
            layout,
            target_pools,
            skip_uninitialized=(not pools and len(target_pools) > 1),
        )


def load_routing(
    synced: Path | None,
    local: Path | None,
    *,
    state_dir: Path,
    pools: Sequence[Pool] = (),
) -> RoutingSnapshot:
    """Load a snapshot-consistent overlay-merged routing view under `LOCK_SH`."""
    with open_routing_locked(
        synced, local, state_dir=state_dir, pools=pools, require_configured=True
    ) as routing:
        assert routing is not None
        return routing


__all__ = [
    "Channel",
    "ChannelScan",
    "MergedChannel",
    "PoolRouting",
    "RoutingSnapshot",
    "derive_buffer_ids",
    "format_channel",
    "load_channel",
    "load_routing",
    "parse_channel_text",
]
