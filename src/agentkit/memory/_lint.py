"""Deterministic H1–H5 v3 store linter over live disks and virtual post-op snapshots."""

from __future__ import annotations

import itertools
import os
import re
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

from agentkit.memory._conflicts import (
    parse_conflicts_json,
    parse_redirects_text,
    resolve_redirect,
)
from agentkit.memory._ids import (
    extract_local_item_id_refs,
    item_sort_key,
    pool_for_item_id,
)
from agentkit.memory._journal import read_locked_pools
from agentkit.memory._locks import read_regular_bytes
from agentkit.memory._routing import Channel, parse_channel_text
from agentkit.memory._source import parse_source_ref
from agentkit.memory._store import (
    parse_item_text,
    parse_store_toml_bytes,
    pool_v3_dir,
    resolve_target_pools,
    verify_v3_store,
)
from agentkit.memory._types import (
    CHANNELS_DIRNAME,
    CONFLICTS_FILENAME,
    ITEMS_DIRNAME,
    REDIRECTS_FILENAME,
    STORE_TOML_FILENAME,
    V3_DIRNAME,
    LintIssue,
    LintReport,
    Pool,
    RevisionMarker,
    StoreLayout,
    ValidationError,
)

_RELATIVE_MD_LINK_RE: re.Pattern[str] = re.compile(
    r"\[[^\]]+\]\(\s*<?(?![A-Za-z][A-Za-z0-9+.-]*:|//|#)[^)\s#?<>]+(?i:\.md)(?:\?[^)\s#<>]*)?(?:#[^)\s#<>]*)?>?(?:\s+[^)]*)?\)"
)


def _home_path_branch(prefix: str) -> str:
    n = len(prefix)
    return (
        rf"(?<={prefix})"
        rf"(?:(?<=^.{{{n}}})|(?<=[\s`\"'(:].{{{n}}})"
        rf"|(?<=(?i:file://).{{{n}}})|(?<=(?i:file://localhost).{{{n}}}))"
    )


_DEFAULT_FORBIDDEN_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            rf"/(?:{'|'.join(_home_path_branch(p) for p in ('/Users/', '/home/', '~/'))})[^\s`\"')]+"
        ),
        "machine-local home path",
    ),
    (
        re.compile(r":\\Users\\(?<=[A-Za-z]:\\Users\\)[^\s`\"')]+"),
        "Windows user profile path",
    ),
)


_VIRTUAL_PATH: Path = Path()
_VIRTUAL_REVISION: RevisionMarker = RevisionMarker("")
_RAW_LOCAL_REF_RE: re.Pattern[bytes] = re.compile(rb"l-[0-9a-hjkmnp-tv-z]{11}")

_ItemLintCacheEntry = tuple[str | None, tuple[LintIssue, ...], tuple[LintIssue, ...]]
_ChannelLintCacheEntry = tuple[Channel | None, tuple[LintIssue, ...]]


def _raw_bytes_may_have_synced_h5(raw: bytes) -> bool:
    if b"/home/" in raw or b"/Users/" in raw or b"~/" in raw or b"\\" in raw:
        return True
    return b"l-" in raw and _RAW_LOCAL_REF_RE.search(raw) is not None


def find_forbidden_patterns(
    texts: Sequence[str],
    *,
    patterns: Sequence[tuple[re.Pattern[str], str]] = _DEFAULT_FORBIDDEN_PATTERNS,
) -> list[str]:
    if not patterns:
        return []
    if patterns is _DEFAULT_FORBIDDEN_PATTERNS:
        found: list[str] = []
        home_pat, home_desc = _DEFAULT_FORBIDDEN_PATTERNS[0]
        win_pat, win_desc = _DEFAULT_FORBIDDEN_PATTERNS[1]
        for text in texts:
            if (
                "/home/" in text or "/Users/" in text or "~/" in text
            ) and home_pat.search(text):
                found.append(home_desc)
                break
        for text in texts:
            if ":\\Users\\" in text and win_pat.search(text):
                found.append(win_desc)
                break
        return found
    return [
        desc
        for pattern, desc in patterns
        if any(pattern.search(text) for text in texts)
    ]


def find_local_item_refs(texts: Sequence[str]) -> tuple[str, ...]:
    refs: set[str] = set()
    for text in texts:
        if "l-" in text:
            refs.update(extract_local_item_id_refs(text))
    return tuple(sorted(refs, key=item_sort_key)) if refs else ()


def _lint_single_item(
    pool: Pool,
    rel: str,
    sub: str,
    raw: bytes,
    *,
    allow_legacy_sources: bool,
    forbidden: Sequence[tuple[re.Pattern[str], str]],
) -> _ItemLintCacheEntry:
    label = f"{pool.value}/{rel}"
    try:
        item = parse_item_text(
            raw.decode("utf-8"),
            pool=pool,
            expected_id=sub[:-3],
            path=_VIRTUAL_PATH,
            revision=_VIRTUAL_REVISION,
        )
    except (UnicodeDecodeError, ValidationError) as exc:
        return None, (LintIssue(label, str(exc)),), ()

    item_issues: list[LintIssue] = []
    for src in item.sources:
        try:
            parsed_src = parse_source_ref(src)
        except ValidationError as exc:
            item_issues.append(LintIssue(label, f"H1 invalid source: {exc}"))
            continue
        if parsed_src.is_legacy and not allow_legacy_sources:
            item_issues.append(
                LintIssue(label, f"H1 legacy source forbidden on new writes: {src!r}")
            )
    if "](" in item.body and _RELATIVE_MD_LINK_RE.search(item.body):
        item_issues.append(
            LintIssue(
                label,
                "H3 relative Markdown prose link found; use bare v3 item IDs instead",
            )
        )
    h5_local: list[LintIssue] = []
    if pool is Pool.SYNCED:
        checked_texts = (item.keywords, item.summary, item.body, *item.sources)
        for desc in find_forbidden_patterns(checked_texts, patterns=forbidden):
            item_issues.append(LintIssue(label, f"H5 forbidden {desc} in item text"))
        for ref in find_local_item_refs(checked_texts):
            h5_local.append(
                LintIssue(
                    label,
                    f"H5 synced item cannot reference local item: {ref}",
                )
            )
    return item.id, tuple(item_issues), tuple(h5_local)


def _lint_single_channel(
    pool: Pool,
    rel: str,
    sub: str,
    raw: bytes,
    *,
    forbidden: Sequence[tuple[re.Pattern[str], str]],
) -> _ChannelLintCacheEntry:
    label = f"{pool.value}/{rel}"
    try:
        ch = parse_channel_text(
            raw.decode("utf-8"),
            pool=pool,
            expected_slug=sub[:-3],
        )
    except (UnicodeDecodeError, ValidationError) as exc:
        return None, (LintIssue(label, str(exc)),)

    ch_issues: list[LintIssue] = []
    if ch.child_channels:
        ch_issues.append(
            LintIssue(label, "H4 '@channel:' depth-3 pointers are rejected in v1")
        )
    if any(a > b for a, b in itertools.pairwise(ch.members)):
        ch_issues.append(
            LintIssue(label, "H4 channel member IDs must be sorted canonically")
        )
    if forbidden:
        for desc in find_forbidden_patterns((ch.label,), patterns=forbidden):
            ch_issues.append(LintIssue(label, f"H5 forbidden {desc} in channel label"))
    if pool is Pool.SYNCED:
        for ref in find_local_item_refs((ch.label,)):
            ch_issues.append(
                LintIssue(
                    label,
                    f"H5 synced channel label cannot reference local item: {ref}",
                )
            )
    return ch, tuple(ch_issues)


def _item_rel_sort_key(rel: str) -> tuple[int, str]:
    base = rel.rpartition("/")[2]
    stem = (
        base[:-3]
        if base.endswith(".md") and not base.startswith(".")
        else Path(rel).stem
    )
    return item_sort_key(stem)


def _lint_virtual_pool_impl(
    pool: Pool,
    files: Mapping[str, bytes],
    *,
    allow_legacy_sources: bool = True,
    legacy_forbidden_rels: Collection[str] | None = None,
    skip_item_rels: Collection[str] = (),
    item_memo: dict[tuple[str, bytes, bool], _ItemLintCacheEntry] | None = None,
    channel_memo: dict[tuple[str, bytes], _ChannelLintCacheEntry] | None = None,
) -> tuple[int, list[LintIssue]]:
    issues: list[LintIssue] = []
    prefix_items = f"{V3_DIRNAME}/{ITEMS_DIRNAME}/"
    prefix_channels = f"{V3_DIRNAME}/{CHANNELS_DIRNAME}/"
    store_toml_rel = f"{V3_DIRNAME}/{STORE_TOML_FILENAME}"
    conflicts_rel = f"{V3_DIRNAME}/{CONFLICTS_FILENAME}"
    redirects_rel = f"{V3_DIRNAME}/{REDIRECTS_FILENAME}"

    raw_toml = files.get(store_toml_rel)
    if raw_toml is None:
        issues.append(
            LintIssue(f"{pool.value}/{store_toml_rel}", "missing v3 store.toml")
        )
    else:
        try:
            parse_store_toml_bytes(raw_toml, label=f"{pool.value}/{store_toml_rel}")
        except ValidationError as exc:
            issues.append(LintIssue(f"{pool.value}/{store_toml_rel}", str(exc)))

    forbidden = _DEFAULT_FORBIDDEN_PATTERNS if pool is Pool.SYNCED else ()
    legacy_forbidden: frozenset[str] | None = (
        None
        if allow_legacy_sources or legacy_forbidden_rels is None
        else frozenset(legacy_forbidden_rels)
    )
    skip_items: frozenset[str] = (
        skip_item_rels
        if isinstance(skip_item_rels, frozenset)
        else frozenset(skip_item_rels)
    )

    raw_item_rels: list[str] = []
    channel_rels: list[str] = []
    own_ids: set[str] = set()
    items_checked = 0
    prefix_items_len = len(prefix_items)
    for rel in files:
        if rel.startswith(prefix_items):
            if rel in skip_items:
                sub = rel[prefix_items_len:]
                if "/" not in sub and sub.endswith(".md"):
                    own_ids.add(sub[:-3])
                    items_checked += 1
            else:
                raw_item_rels.append(rel)
        elif rel.startswith(prefix_channels):
            channel_rels.append(rel)
    item_rels = sorted(raw_item_rels, key=_item_rel_sort_key)
    channel_rels.sort()

    h5_local_issues: list[LintIssue] = []
    for rel in item_rels:
        sub = rel[prefix_items_len:]
        label = f"{pool.value}/{rel}"
        if "/" in sub:
            issues.append(
                LintIssue(label, "H3 subdirectories are forbidden inside v3/items/")
            )
            continue
        if not sub.endswith(".md"):
            issues.append(
                LintIssue(label, "H3 only '.md' files belong inside v3/items/")
            )
            continue
        items_checked += 1
        raw = files[rel]
        item_allow_legacy = allow_legacy_sources or (
            legacy_forbidden is not None and rel not in legacy_forbidden
        )
        memo_key = (rel, raw, item_allow_legacy)
        cached = None if item_memo is None else item_memo.get(memo_key)
        if cached is None:
            cached = _lint_single_item(
                pool,
                rel,
                sub,
                raw,
                allow_legacy_sources=item_allow_legacy,
                forbidden=forbidden,
            )
            if item_memo is not None:
                item_memo[memo_key] = cached
        parsed_id, item_issues, item_h5_local = cached
        if parsed_id is not None:
            own_ids.add(parsed_id)
        if item_issues:
            issues.extend(item_issues)
        if item_h5_local:
            h5_local_issues.extend(item_h5_local)

    if h5_local_issues:
        issues.extend(h5_local_issues)

    channels: dict[str, Channel] = {}
    membership_counts: dict[str, list[str]] = {}
    prefix_channels_len = len(prefix_channels)
    for rel in channel_rels:
        sub = rel[prefix_channels_len:]
        label = f"{pool.value}/{rel}"
        if "/" in sub:
            issues.append(
                LintIssue(label, "H4 subdirectories are forbidden inside v3/channels/")
            )
            continue
        if not sub.endswith(".md"):
            issues.append(
                LintIssue(label, "H4 only '.md' files belong inside v3/channels/")
            )
            continue
        raw = files[rel]
        ch_key = (rel, raw)
        ch_cached = None if channel_memo is None else channel_memo.get(ch_key)
        if ch_cached is None:
            ch_cached = _lint_single_channel(pool, rel, sub, raw, forbidden=forbidden)
            if channel_memo is not None:
                channel_memo[ch_key] = ch_cached
        ch, ch_issues = ch_cached
        if ch_issues:
            issues.extend(ch_issues)
        if ch is None:
            continue
        channels[ch.slug] = ch
        for member in ch.members:
            if member not in own_ids:
                issues.append(
                    LintIssue(label, f"H4 dangling channel member pointer: {member}")
                )
            else:
                slugs = membership_counts.get(member)
                if slugs is None:
                    membership_counts[member] = [ch.slug]
                else:
                    slugs.append(ch.slug)

    if "global" not in channels:
        issues.append(
            LintIssue(
                f"{pool.value}/{prefix_channels}global.md",
                "H4 v3 pool must contain channels/global.md",
            )
        )
    over_limit = [
        (iid, slugs) for iid, slugs in membership_counts.items() if len(slugs) > 2
    ]
    if over_limit:
        for iid, slugs in sorted(over_limit, key=lambda kv: item_sort_key(kv[0])):
            issues.append(
                LintIssue(
                    f"{pool.value}/{prefix_items}{iid}.md",
                    f"H4 item belongs to {len(slugs)} channels ({', '.join(sorted(slugs))}); max is 2",
                )
            )

    if conflicts_rel in files:
        label = f"{pool.value}/{conflicts_rel}"
        try:
            conflicts = parse_conflicts_json(
                files[conflicts_rel].decode("utf-8"), pool=pool
            )
        except (UnicodeDecodeError, ValidationError) as exc:
            issues.append(LintIssue(label, str(exc)))
        else:
            for rec in conflicts:
                for iid in (rec.id_a, rec.id_b):
                    if pool_for_item_id(iid) is pool and iid not in own_ids:
                        issues.append(
                            LintIssue(label, f"conflict references missing item: {iid}")
                        )

    if redirects_rel in files:
        label = f"{pool.value}/{redirects_rel}"
        try:
            redirects = parse_redirects_text(
                files[redirects_rel].decode("utf-8"), pool=pool
            )
        except (UnicodeDecodeError, ValidationError) as exc:
            issues.append(LintIssue(label, str(exc)))
        else:
            redir_map = {e.old_id: e for e in redirects}
            for entry in redirects:
                if entry.old_id in own_ids:
                    issues.append(
                        LintIssue(
                            label,
                            f"redirect source {entry.old_id} still exists in v3/items/",
                        )
                    )
                try:
                    resolve_redirect(entry.old_id, redir_map)
                except ValidationError as exc:
                    issues.append(LintIssue(label, str(exc)))

    return items_checked, issues


def lint_virtual_pool(
    pool: Pool,
    files: Mapping[str, bytes],
    *,
    allow_legacy_sources: bool = True,
    legacy_forbidden_rels: Collection[str] | None = None,
) -> tuple[int, list[LintIssue]]:
    """Run deterministic H1–H5 validation over an in-memory `v3/` file snapshot.

    When `allow_legacy_sources` is False and `legacy_forbidden_rels` is given,
    legacy sources are forbidden only on item paths in `legacy_forbidden_rels`.
    """
    return _lint_virtual_pool_impl(
        pool,
        files,
        allow_legacy_sources=allow_legacy_sources,
        legacy_forbidden_rels=legacy_forbidden_rels,
    )


def snapshot_pool_v3_files(
    pool_root: Path, pool: Pool
) -> tuple[dict[str, bytes], list[LintIssue]]:
    """Snapshot all regular files under `<pool_root>/v3/` and flag filesystem hazards."""
    files: dict[str, bytes] = {}
    fs_issues: list[LintIssue] = []
    v3_dir = pool_v3_dir(pool_root, pool)

    for filename in (STORE_TOML_FILENAME, CONFLICTS_FILENAME, REDIRECTS_FILENAME):
        rel = f"{V3_DIRNAME}/{filename}"
        fpath = v3_dir / filename
        if fpath.is_symlink():
            fs_issues.append(LintIssue(f"{pool.value}/{rel}", "symlink forbidden"))
        elif fpath.exists():
            raw = read_regular_bytes(fpath)
            if raw is None:
                fs_issues.append(
                    LintIssue(f"{pool.value}/{rel}", "must be a regular file")
                )
            else:
                files[rel] = raw

    for dirname in (ITEMS_DIRNAME, CHANNELS_DIRNAME):
        dir_path = v3_dir / dirname
        if dir_path.is_symlink():
            fs_issues.append(
                LintIssue(f"{pool.value}/{V3_DIRNAME}/{dirname}", "symlink forbidden")
            )
            continue
        if not dir_path.is_dir():
            if dir_path.exists():
                fs_issues.append(
                    LintIssue(
                        f"{pool.value}/{V3_DIRNAME}/{dirname}",
                        f"v3/{dirname} must be a directory",
                    )
                )
            continue
        rel_prefix = f"{V3_DIRNAME}/{dirname}/"
        label_prefix = f"{pool.value}/{rel_prefix}"
        with os.scandir(dir_path) as it:
            entries = sorted(it, key=lambda e: e.name)
        for entry in entries:
            name = entry.name
            rel = f"{rel_prefix}{name}"
            if entry.is_symlink():
                fs_issues.append(
                    LintIssue(
                        f"{label_prefix}{name}",
                        f"symlinks are not allowed inside v3/{dirname}/",
                    )
                )
                continue
            if entry.is_dir(follow_symlinks=False):
                fs_issues.append(
                    LintIssue(
                        f"{label_prefix}{name}",
                        f"subdirectories are not allowed inside v3/{dirname}/",
                    )
                )
                continue
            raw = read_regular_bytes(entry.path)
            if raw is None:
                fs_issues.append(
                    LintIssue(f"{label_prefix}{name}", "must be a regular file")
                )
                continue
            files[rel] = raw

    return files, fs_issues


def lint_store(
    synced: Path | None,
    local: Path | None,
    *,
    pools: Sequence[Pool] = (),
    state_dir: Path | None = None,
    allow_legacy_sources: bool = True,
) -> LintReport:
    """Validate v3 H1–H5 invariants across one or both configured memory pools."""
    layout = StoreLayout(synced=synced, local=local)
    target_pools = resolve_target_pools(layout, pools)

    def _run() -> LintReport:
        issues: list[LintIssue] = []
        total_checked = 0
        for pool in target_pools:
            root = layout.pool_root(pool)
            assert root is not None
            if not root.is_dir():
                raise ValidationError(
                    f"{pool.value} pool directory does not exist: {root}"
                )
            verify_v3_store(root, pool)
            snap, fs_issues = snapshot_pool_v3_files(root, pool)
            issues.extend(fs_issues)
            checked, pool_issues = lint_virtual_pool(
                pool,
                snap,
                allow_legacy_sources=allow_legacy_sources,
            )
            total_checked += checked
            issues.extend(pool_issues)
        return LintReport(
            pools=target_pools,
            items_checked=total_checked,
            issues=tuple(issues),
        )

    if state_dir is not None:
        need_synced = Pool.SYNCED in target_pools
        need_local = Pool.LOCAL in target_pools
        with read_locked_pools(state_dir, synced=need_synced, local=need_local):
            return _run()
    return _run()
