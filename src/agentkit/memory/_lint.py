"""Deterministic H1–H5 v3 store linter over live disks and virtual post-op snapshots."""

from __future__ import annotations

import hashlib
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
    Item,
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


def find_forbidden_patterns(
    texts: Sequence[str],
    *,
    patterns: Sequence[tuple[re.Pattern[str], str]] = _DEFAULT_FORBIDDEN_PATTERNS,
) -> list[str]:
    return [
        desc
        for pattern, desc in patterns
        if any(pattern.search(text) for text in texts)
    ]


def find_local_item_refs(texts: Sequence[str]) -> tuple[str, ...]:
    refs: set[str] = set()
    for text in texts:
        refs.update(extract_local_item_id_refs(text))
    return tuple(sorted(refs, key=item_sort_key))


def _lint_item_content(
    item: Item,
    *,
    pool: Pool,
    label: str,
    allow_legacy_sources: bool,
    forbidden: Sequence[tuple[re.Pattern[str], str]],
    issues: list[LintIssue],
) -> None:
    for src in item.sources:
        try:
            parsed_src = parse_source_ref(src)
        except ValidationError as exc:
            issues.append(LintIssue(label, f"H1 invalid source: {exc}"))
            continue
        if parsed_src.is_legacy and not allow_legacy_sources:
            issues.append(
                LintIssue(label, f"H1 legacy source forbidden on new writes: {src!r}")
            )
    if _RELATIVE_MD_LINK_RE.search(item.body):
        issues.append(
            LintIssue(
                label,
                "H3 relative Markdown prose link found; use bare v3 item IDs instead",
            )
        )
    checked_texts = (
        item.keywords,
        item.summary,
        item.body,
        *(item.sources if pool is Pool.SYNCED else ()),
    )
    for desc in find_forbidden_patterns(checked_texts, patterns=forbidden):
        issues.append(LintIssue(label, f"H5 forbidden {desc} in item text"))


def _item_rel_sort_key(rel: str) -> tuple[int, str]:
    base = rel.rpartition("/")[2]
    stem = (
        base[:-3]
        if base.endswith(".md") and not base.startswith(".")
        else Path(rel).stem
    )
    return item_sort_key(stem)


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

    item_rels = sorted(
        (rel for rel in files if rel.startswith(prefix_items)),
        key=_item_rel_sort_key,
    )
    own_ids: set[str] = set()
    h5_local_issues: list[LintIssue] = []
    items_checked = 0
    for rel in item_rels:
        sub = rel[len(prefix_items) :]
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
        try:
            item = parse_item_text(
                raw.decode("utf-8"),
                pool=pool,
                expected_id=sub[:-3],
                path=Path(rel),
                revision=RevisionMarker(hashlib.sha256(raw).hexdigest()),
            )
        except (UnicodeDecodeError, ValidationError) as exc:
            issues.append(LintIssue(label, str(exc)))
            continue
        own_ids.add(item.id)
        item_allow_legacy = allow_legacy_sources or (
            legacy_forbidden is not None and rel not in legacy_forbidden
        )
        _lint_item_content(
            item,
            pool=pool,
            label=label,
            allow_legacy_sources=item_allow_legacy,
            forbidden=forbidden,
            issues=issues,
        )
        if pool is Pool.SYNCED:
            for ref in find_local_item_refs(
                (item.body, item.keywords, item.summary, *item.sources)
            ):
                h5_local_issues.append(
                    LintIssue(
                        label,
                        f"H5 synced item cannot reference local item: {ref}",
                    )
                )

    if h5_local_issues:
        issues.extend(h5_local_issues)

    channel_rels = sorted(rel for rel in files if rel.startswith(prefix_channels))
    channels: dict[str, Channel] = {}
    membership_counts: dict[str, list[str]] = {iid: [] for iid in own_ids}
    for rel in channel_rels:
        sub = rel[len(prefix_channels) :]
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
        try:
            ch = parse_channel_text(
                raw.decode("utf-8"),
                pool=pool,
                expected_slug=sub[:-3],
                path=Path(rel),
                revision=RevisionMarker(hashlib.sha256(raw).hexdigest()),
            )
        except (UnicodeDecodeError, ValidationError) as exc:
            issues.append(LintIssue(label, str(exc)))
            continue
        if ch.child_channels:
            issues.append(
                LintIssue(label, "H4 '@channel:' depth-3 pointers are rejected in v1")
            )
        if list(ch.members) != sorted(ch.members, key=item_sort_key):
            issues.append(
                LintIssue(label, "H4 channel member IDs must be sorted canonically")
            )
        for desc in find_forbidden_patterns((ch.label,), patterns=forbidden):
            issues.append(LintIssue(label, f"H5 forbidden {desc} in channel label"))
        if pool is Pool.SYNCED:
            for ref in find_local_item_refs((ch.label,)):
                issues.append(
                    LintIssue(
                        label,
                        f"H5 synced channel label cannot reference local item: {ref}",
                    )
                )
        channels[ch.slug] = ch
        for member in ch.members:
            if member not in own_ids:
                issues.append(
                    LintIssue(label, f"H4 dangling channel member pointer: {member}")
                )
            else:
                membership_counts[member].append(ch.slug)

    if "global" not in channels:
        issues.append(
            LintIssue(
                f"{pool.value}/{prefix_channels}global.md",
                "H4 v3 pool must contain channels/global.md",
            )
        )
    for iid, slugs in sorted(
        membership_counts.items(), key=lambda kv: item_sort_key(kv[0])
    ):
        if len(slugs) > 2:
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
