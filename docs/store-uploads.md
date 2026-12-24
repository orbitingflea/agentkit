# Compressed uploads

`agentkit store put` and the Python client compress each upload with gzip if the server accepts it. The client asks `GET /healthz` before every upload. A server that accepts gzip answers with the header `Accept-Encoding: gzip`. The client sends uncompressed content to any other server, because a server that does not know `Content-Encoding` would store the compressed bytes as the content.

`POST /v1/artifacts`, `PUT /v1/artifacts/<id>` and `PUT /v1/aliases` accept content without `Content-Encoding` or with `Content-Encoding: gzip`. The server stores the uncompressed content. The size, the SHA-256 and all downloads refer to that content. The `--max-bytes` limit of `agentkit store serve` applies to the request body and to the uncompressed content.

The server returns 413 for content over the limit, 400 for damaged gzip data and 415 for any other encoding.
