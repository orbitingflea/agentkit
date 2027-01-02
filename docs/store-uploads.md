---
type: Reference
title: "Uploads"
description: "How the artifact store sends only changes, compresses content, and answers a bad upload."
tags: [store]
sources:
  - id: delta
    resource: "../src/agentkit/_store_access/_delta.py"
    title: "Delta uploads"
  - id: librsync-news
    resource: "https://github.com/librsync/librsync/blob/master/NEWS.md"
    title: "librsync release notes, 2.2.0"
  - id: librsync-runs
    resource: "Local runs on 2026-12-25 with librsync 2.1.0, 2.2.1 and 2.3.4"
    title: "Local runs with librsync 2.1.0, 2.2.1 and 2.3.4"
  - id: client
    resource: "../src/agentkit/_store_access/_client.py"
    title: "Store client"
  - id: server
    resource: "../src/agentkit/store/_server.py"
    title: "Store HTTP server"
generated:
  by: claude-code/claude-opus-5-6
  at: 2026-12-25T15:43:40+00:00
status: stable
---

# Uploads

An upload that replaces content sends only the parts that changed. An upload of new content sends all of it. Both are compressed, except new content that gzip does not make smaller.

## Changes only

This needs [`rdiff`](https://librsync.github.io/page_rdiff.html) on `PATH`, on the client and on the server. Debian and Ubuntu have it in the package `rdiff`.

If the server has `rdiff` 2.2.0 or later, the client needs 2.2.0 or later too. Version 2.2.0 changed the default signature format,[^librsync-news] and an older client cannot read it. A newer client works with an older server.[^librsync-runs]

1. The client asks for the signature of the old version, a list of checksums of its blocks, with `GET /v1/encoded/artifacts/<id>/signature`, `GET /v1/encoded/aliases/signature` (same query parameters as `PUT /v1/aliases`), or `POST /v1/encoded/aliases/signature` with a JSON body `{"aliases": [...]}` for large alias lists.
2. The client compares the new version with the signature. It sends the changes with `PUT /v1/encoded/artifacts/<id>`, `PUT /v1/encoded/aliases`, or `POST /v1/encoded/aliases`, and with the headers `Content-Encoding: rdiff, gzip` and `Content-SHA256`, the SHA-256 of the whole new version in hexadecimal.
3. The server builds the new version from its old version and the changes. It replaces the old version only if the SHA-256 is right, and stores the whole new version.[^delta]

The client sends the whole content instead if `rdiff` is missing on one side, if the client's `rdiff` cannot read the signature, or if the server is too old to know these requests or gives no signature. It also does so if the server answers 404 or 415 because an older server received the encoded upload during a mixed-version rollout, 422 because the changes do not give the declared content or the old version is gone, or 413 because changes can be a little larger than the content itself. The server does not get an old version back from [cold storage](store-cold-archive.md) for an upload.[^client]

## Whole content

`agentkit store put` and the Python client compress whole content with gzip if the server accepts encoded uploads and the result is smaller. Each `StoreClient` asks `GET /healthz` once and reuses that answer for later uploads (retrying after non-404 HTTP errors) to avoid compressing against older servers. A server that accepts encoded uploads answers with the header `Store-Encoded-Uploads: /v1/encoded` (and keeps `Accept-Encoding: gzip` for older clients). The client sends compressed content only to `/v1/encoded/artifacts`, `/v1/encoded/artifacts/<id>`, or `/v1/encoded/aliases`. An older server that does not know `Content-Encoding` answers 404 to `/v1/encoded/...` instead of storing compressed bytes as the content, and the client retries uncompressed on `/v1/...`.

Both `/v1/...` and `/v1/encoded/...` upload endpoints (`POST` on `artifacts` and `aliases`, `PUT` on `artifacts/<id>` and `aliases`) accept content without `Content-Encoding`, or with `Content-Encoding: identity`, `gzip`, or `rdiff, gzip`. The server also keeps `GET /v1/artifacts/<id>/signature`, `GET /v1/aliases/signature`, and `POST /v1/aliases/signature` for older clients. The server stores the uncompressed content. The size, the SHA-256 and all downloads refer to that content. The `--max-bytes` limit of `agentkit store serve` applies to the request body and to the uncompressed content, and also to changes and the version built from them (with a separate 4 MiB metadata budget for the leading JSON line on `POST /v1/aliases`).

The server returns 413 for content over the limit, 400 for damaged gzip data and 415 for any other encoding.[^server]

[^delta]: Delta uploads
[^librsync-news]: librsync release notes, 2.2.0
[^librsync-runs]: Local runs with librsync 2.1.0, 2.2.1 and 2.3.4
[^client]: Store client
[^server]: Store HTTP server
