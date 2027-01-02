"""v3 pool layout paths, `store.toml` version fence, and atomic Item codec."""

from __future__ import annotations

import errno
import hashlib
import os
import tomllib
from collections.abc import Sequence
from pathlib import Path

from agentkit.memory._ids import item_sort_key, validate_item_id
from agentkit.memory._locks import (
    atomic_write_bytes,
    ensure_safe_dir,
    read_regular_bytes,
)
from agentkit.memory._types import (
    CHANNELS_DIRNAME,
    CONFLICTS_FILENAME,
    ITEMS_DIRNAME,
    MAX_BODY_CHARS,
    MAX_KEYWORDS_CHARS,
    MAX_SUMMARY_CHARS,
    REDIRECTS_FILENAME,
    STORE_TOML_FILENAME,
    STORE_VERSION,
    TMP_DIRNAME,
    V3_DIRNAME,
    Item,
    Pool,
    RevisionMarker,
    StoreLayout,
    ValidationError,
)
from agentkit.memory._yaml import (
    format_yaml_scalar,
    parse_frontmatter_fields,
    split_frontmatter,
    utc_now_rfc3339,
    validate_as_of,
    validate_iso_date,
    validate_recorded_at,
)

_REQUIRED_ITEM_KEYS: frozenset[str] = frozenset(
    {"id", "keywords", "summary", "as_of", "recorded_at", "sources"}
)
DEFAULT_GLOBAL_LABEL: str = (
    "Cross-cutting standing rules, preferences, and conventions that apply across tasks."
)


def _checked_subpath(pool_root: Path, pool: Pool, *parts: str) -> Path:
    if pool_root.is_symlink():
        raise ValidationError(
            f"{pool.value} pool directory cannot be a symlink: {pool_root}"
        )
    resolved_root = Path(os.path.realpath(pool_root))
    cur = pool_root
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValidationError(f"{pool.value} path cannot be a symlink: {cur}")
    resolved_target = Path(os.path.realpath(cur))
    if not resolved_target.is_relative_to(resolved_root):
        raise ValidationError(f"{pool.value} path escapes pool root: {cur}")
    return cur


def pool_v3_dir(pool_root: Path, pool: Pool) -> Path:
    return _checked_subpath(pool_root, pool, V3_DIRNAME)


def pool_store_toml_path(pool_root: Path, pool: Pool) -> Path:
    return _checked_subpath(pool_root, pool, V3_DIRNAME, STORE_TOML_FILENAME)


def pool_items_dir(pool_root: Path, pool: Pool) -> Path:
    return _checked_subpath(pool_root, pool, V3_DIRNAME, ITEMS_DIRNAME)


def item_rel_path(item_id: str) -> str:
    return f"{V3_DIRNAME}/{ITEMS_DIRNAME}/{item_id}.md"


def pool_channels_dir(pool_root: Path, pool: Pool) -> Path:
    return _checked_subpath(pool_root, pool, V3_DIRNAME, CHANNELS_DIRNAME)


def channel_rel_path(slug: str) -> str:
    return f"{V3_DIRNAME}/{CHANNELS_DIRNAME}/{slug}.md"


def pool_conflicts_path(pool_root: Path, pool: Pool) -> Path:
    return _checked_subpath(pool_root, pool, V3_DIRNAME, CONFLICTS_FILENAME)


def pool_redirects_path(pool_root: Path, pool: Pool) -> Path:
    return _checked_subpath(pool_root, pool, V3_DIRNAME, REDIRECTS_FILENAME)


def pool_tmp_dir(pool_root: Path, pool: Pool) -> Path:
    return _checked_subpath(pool_root, pool, TMP_DIRNAME)


def validate_layout(layout: StoreLayout) -> StoreLayout:
    """Validate that configured synced and local pool roots are distinct."""
    if layout.has_duplicate_roots():
        raise ValidationError("synced and local pool paths must be distinct")
    return layout


def validate_pool_roots(synced: Path | None, local: Path | None) -> StoreLayout:
    """Validate optional synced and local pool roots and return a `StoreLayout`."""
    return validate_layout(StoreLayout(synced=synced, local=local))


def resolve_target_pools(
    layout: StoreLayout,
    pools: Sequence[Pool] = (),
    *,
    require_configured: bool = True,
) -> tuple[Pool, ...]:
    """Validate `layout` and return target pools in canonical order."""
    validate_layout(layout)
    explicit = tuple(dict.fromkeys(pools))
    if not layout.is_configured:
        if require_configured:
            raise ValidationError(
                "at least one memory pool (synced or local) is required"
            )
        if explicit:
            raise ValidationError(f"{explicit[0].value} pool path is not configured")
        return ()
    if explicit:
        for pool in explicit:
            if layout.pool_root(pool) is None:
                raise ValidationError(f"{pool.value} pool path is not configured")
        return explicit
    return tuple(
        p for p in (Pool.SYNCED, Pool.LOCAL) if layout.pool_root(p) is not None
    )


def parse_store_toml_bytes(raw: bytes, *, label: str = "store.toml") -> None:
    """Parse `v3/store.toml` bytes and verify `version = 3`."""
    try:
        data = tomllib.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ValidationError(f"invalid {label}: {exc}") from exc
    if set(data) != {"version"}:
        from agentkit._markdown import render

        raise ValidationError(
            render("memory/feedback#version", label=label, version=STORE_VERSION)
        )
    ver = data["version"]
    if ver != STORE_VERSION:
        raise ValidationError(
            f"unsupported store version in {label}: {ver!r} (expected {STORE_VERSION})"
        )


def verify_v3_store(pool_root: Path, pool: Pool) -> None:
    """Enforce the v3 version fence: `<pool>/v3/store.toml` must declare `version = 3`."""
    store_toml = pool_store_toml_path(pool_root, pool)
    if not store_toml.exists():
        raise ValidationError(
            f"{pool.value} pool missing v3 version fence: {store_toml}"
        )
    raw = read_regular_bytes(store_toml)
    if raw is None:
        raise ValidationError(f"{pool.value} store.toml must be a regular file")
    parse_store_toml_bytes(raw, label=f"{pool.value}/v3/store.toml")
    items_dir = pool_items_dir(pool_root, pool)
    if items_dir.exists() and not items_dir.is_dir():
        raise ValidationError(
            f"{pool.value} items path is not a directory: {items_dir}"
        )
    channels_dir = pool_channels_dir(pool_root, pool)
    if channels_dir.exists() and not channels_dir.is_dir():
        raise ValidationError(
            f"{pool.value} channels path is not a directory: {channels_dir}"
        )


def initialized_pools(layout: StoreLayout) -> tuple[Pool, ...]:
    """Return configured pools that have a valid v3 version fence in canonical order."""
    out: list[Pool] = []
    for pool in (Pool.SYNCED, Pool.LOCAL):
        root = layout.pool_root(pool)
        if root is None:
            continue
        try:
            verify_v3_store(root, pool)
            out.append(pool)
        except (ValidationError, OSError):
            continue
    return tuple(out)


def ensure_local_pool_git_repo(pool_root: Path) -> bool:
    """Ensure a local pool has a git repo, importing `_git_commit` lazily."""
    from agentkit.memory._git_commit import (
        ensure_local_pool_git_repo as _ensure_local_pool_git_repo,
    )

    return _ensure_local_pool_git_repo(pool_root)


def init_v3_pool(
    pool_root: Path,
    pool: Pool,
    *,
    checked_date: str = "1970-01-01",
) -> None:
    """Initialize an empty v3 pool layout (`v3/store.toml`, `items/`, `channels/global.md`)."""
    from agentkit.memory._journal import check_pool_owned

    validate_iso_date(checked_date, field="checked")
    check_pool_owned(pool_root)
    ensure_safe_dir(pool_root)
    if pool is Pool.LOCAL and (pool_root / ".git").is_symlink():
        raise ValidationError(
            f"local pool .git cannot be a symlink: {pool_root / '.git'}"
        )
    ensure_safe_dir(pool_v3_dir(pool_root, pool))
    ensure_safe_dir(pool_items_dir(pool_root, pool))
    ensure_safe_dir(pool_channels_dir(pool_root, pool))
    tmp_dir = pool_tmp_dir(pool_root, pool)
    ensure_safe_dir(tmp_dir)

    store_toml = pool_store_toml_path(pool_root, pool)
    if store_toml.exists():
        verify_v3_store(pool_root, pool)
    else:
        atomic_write_bytes(
            store_toml,
            f"version = {STORE_VERSION}\n".encode(),
            tmp_dir=tmp_dir,
            mode=0o644,
        )
    global_md = pool_channels_dir(pool_root, pool) / "global.md"
    if not global_md.exists():
        global_text = format_channel_header(
            "global", DEFAULT_GLOBAL_LABEL, "always", checked_date
        )
        atomic_write_bytes(global_md, global_text.encode(), tmp_dir=tmp_dir, mode=0o644)
    conflicts = pool_conflicts_path(pool_root, pool)
    if not conflicts.exists():
        atomic_write_bytes(conflicts, b"[]\n", tmp_dir=tmp_dir, mode=0o644)
    redirects = pool_redirects_path(pool_root, pool)
    if not redirects.exists():
        atomic_write_bytes(redirects, b"", tmp_dir=tmp_dir, mode=0o644)
    if pool is Pool.LOCAL:
        ensure_local_pool_git_repo(pool_root)


def validate_single_line_field(
    name: str, value: object, max_chars: int, *, strip: bool = False
) -> str:
    if not isinstance(value, str):
        raise ValidationError(f"{name} must be a non-empty single-line string")
    if "\n" in value or "\r" in value:
        raise ValidationError(f"{name} must be a single line")
    checked = value.strip() if strip else value
    if not checked.strip():
        raise ValidationError(f"{name} cannot be empty")
    if len(checked) > max_chars:
        raise ValidationError(
            f"{name} length {len(checked)} exceeds {max_chars}-char limit"
        )
    return checked


def validate_card_body(body: object, *, body_limit_suffix: str = "") -> str:
    if not isinstance(body, str) or not body.strip():
        raise ValidationError("item body cannot be empty")
    clean_body = body.strip()
    if len(clean_body) > MAX_BODY_CHARS:
        raise ValidationError(
            f"body length {len(clean_body)} exceeds {MAX_BODY_CHARS}-char limit"
            f"{body_limit_suffix}"
        )
    return clean_body


def validate_card_text_fields(
    keywords: object,
    summary: object,
    body: object,
    *,
    strip_single_line: bool = False,
    body_limit_suffix: str = "",
) -> tuple[str, str, str]:
    clean_kw = validate_single_line_field(
        "keywords", keywords, MAX_KEYWORDS_CHARS, strip=strip_single_line
    )
    clean_sum = validate_single_line_field(
        "summary", summary, MAX_SUMMARY_CHARS, strip=strip_single_line
    )
    clean_body = validate_card_body(body, body_limit_suffix=body_limit_suffix)
    return clean_kw, clean_sum, clean_body


def _validate_card(
    keywords: str, summary: str, as_of: str, sources: Sequence[str], body: str
) -> str:
    """Check the fields of a card and return its body without outer blank space."""
    _, _, clean_body = validate_card_text_fields(keywords, summary, body)
    validate_as_of(as_of)
    if not sources:
        raise ValidationError(
            "'sources' must contain at least one upstream Source reference"
        )
    for src in sources:
        if not src.strip() or "\n" in src or "\r" in src:
            raise ValidationError(
                "each 'sources' entry must be a non-empty single line"
            )
    return clean_body


def parse_item_text(
    raw: str,
    *,
    pool: Pool,
    expected_id: str,
    path: Path,
    revision: RevisionMarker,
) -> Item:
    """Parse and validate a raw Markdown item file against the v3 schema."""
    validate_item_id(expected_id, pool=pool)
    fm_text, body_raw = split_frontmatter(raw)
    fields = parse_frontmatter_fields(
        fm_text, allowed_keys=_REQUIRED_ITEM_KEYS, list_keys=frozenset({"sources"})
    )
    missing = sorted(_REQUIRED_ITEM_KEYS - set(fields.keys()))
    if missing:
        raise ValidationError(
            f"missing required frontmatter keys: {', '.join(missing)}"
        )

    item_id = fields["id"]
    assert isinstance(item_id, str)
    if item_id != expected_id:
        raise ValidationError(
            f"frontmatter id {item_id!r} != filename stem {expected_id!r}"
        )

    keywords = fields["keywords"]
    summary = fields["summary"]
    as_of = fields["as_of"]
    recorded_at = fields["recorded_at"]
    sources_list = fields["sources"]
    assert (
        isinstance(keywords, str)
        and isinstance(summary, str)
        and isinstance(as_of, str)
        and isinstance(recorded_at, str)
        and isinstance(sources_list, list)
    )
    validate_recorded_at(recorded_at)
    body = _validate_card(keywords, summary, as_of, sources_list, body_raw)

    return Item(
        id=item_id,
        pool=pool,
        keywords=keywords,
        summary=summary,
        as_of=as_of,
        recorded_at=recorded_at,
        sources=tuple(sources_list),
        body=body,
        path=path,
        revision=revision,
    )


def _read_markdown_bytes(path: Path, *, kind: str) -> bytes:
    if path.suffix != ".md":
        if path.is_symlink():
            raise ValidationError(f"{kind} file cannot be a symlink: {path.name}")
        raise ValidationError(f"{kind} file must end with '.md': {path.name}")
    try:
        data = read_regular_bytes(path)
    except OSError as exc:
        if exc.errno == errno.ELOOP and path.is_symlink():
            raise ValidationError(
                f"{kind} file cannot be a symlink: {path.name}"
            ) from exc
        raise ValidationError(f"cannot read {kind} file {path.name}: {exc}") from exc
    if data is None:
        raise ValidationError(f"{kind} file must be a regular file: {path.name}")
    return data


def _decode_markdown_with_revision(
    data: bytes, *, kind: str
) -> tuple[str, RevisionMarker]:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValidationError(f"{kind} file is not valid UTF-8: {exc}") from exc
    return text, RevisionMarker(sha256=hashlib.sha256(data).hexdigest())


def read_markdown_with_revision(path: Path, *, kind: str) -> tuple[str, RevisionMarker]:
    """Read one non-symlink regular `.md` file as UTF-8 and compute its `RevisionMarker`."""
    return _decode_markdown_with_revision(
        _read_markdown_bytes(path, kind=kind), kind=kind
    )


def parse_item_bytes(
    data: bytes,
    *,
    path: Path,
    pool: Pool,
    expected_id: str | None = None,
) -> Item:
    """Decode raw bytes as UTF-8, compute RevisionMarker, and parse a v3 Item."""
    text, revision = _decode_markdown_with_revision(data, kind="item")
    return parse_item_text(
        text,
        pool=pool,
        expected_id=path.stem if expected_id is None else expected_id,
        path=path,
        revision=revision,
    )


def load_item(path: Path, *, pool: Pool, expected_id: str | None = None) -> Item:
    """Read raw bytes once from disk, compute RevisionMarker, and parse a v3 Item."""
    return parse_item_bytes(
        _read_markdown_bytes(path, kind="item"),
        path=path,
        pool=pool,
        expected_id=expected_id,
    )


def load_pool_items(pool_root: Path, pool: Pool) -> tuple[Item, ...]:
    """Load all valid `*.md` items from `<pool_root>/v3/items/`, sorted by ID."""
    verify_v3_store(pool_root, pool)
    directory = pool_items_dir(pool_root, pool)
    if not directory.is_dir():
        return ()
    with os.scandir(directory) as entries:
        md_entries = [
            (entry.name[:-3] if entry.name != ".md" else ".md", entry.path)
            for entry in entries
            if entry.name.endswith(".md")
        ]
    md_entries.sort(key=lambda pair: item_sort_key(pair[0]))
    return tuple(
        load_item(Path(raw_path), pool=pool, expected_id=stem)
        for stem, raw_path in md_entries
    )


def format_item(
    item_id: str,
    keywords: str,
    summary: str,
    sources: Sequence[str],
    body: str,
    *,
    as_of: str = "unknown",
    recorded_at: str | None = None,
) -> str:
    """Serialize a validated v3 atomic item to canonical Markdown + YAML frontmatter."""
    from agentkit._markdown import render

    validate_item_id(item_id)
    clean_body = _validate_card(keywords, summary, as_of, sources, body)
    stamped_at = (
        utc_now_rfc3339() if recorded_at is None else validate_recorded_at(recorded_at)
    )
    sources_yaml = "\n".join(
        render("memory/documents#source", value=format_yaml_scalar(src))
        for src in sources
    )
    return (
        render(
            "memory/documents#item",
            id=item_id,
            keywords=format_yaml_scalar(keywords),
            summary=format_yaml_scalar(summary),
            as_of=format_yaml_scalar(as_of),
            recorded_at=format_yaml_scalar(stamped_at),
            sources=sources_yaml,
            body=clean_body,
        )
        + "\n"
    )


def format_channel_header(slug: str, label: str, scan: str, checked: str) -> str:
    from agentkit._markdown import render

    return (
        render(
            "memory/documents#channel",
            slug=slug,
            label=format_yaml_scalar(label),
            scan=scan,
            checked=format_yaml_scalar(checked),
        )
        + "\n"
    )
