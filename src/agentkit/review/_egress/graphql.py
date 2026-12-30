"""GraphQL document lexing for outbound GitHub privacy proxy inspection."""

from __future__ import annotations


def _skip_ws(query: str, pos: int) -> int:
    n = len(query)
    while pos < n:
        ch = query[pos]
        if ch in " \t\r\n,\ufeff":
            pos += 1
        elif ch == "#":
            nl = query.find("\n", pos)
            pos = n if nl == -1 else nl + 1
        else:
            break
    return pos


def _skip_string(query: str, pos: int) -> int:
    n = len(query)
    if query.startswith('"""', pos):
        pos += 3
        while pos < n:
            if query.startswith('\\"""', pos):
                pos += 4
            elif query.startswith('"""', pos):
                return pos + 3
            else:
                pos += 1
        return -1
    pos += 1
    while pos < n:
        ch = query[pos]
        if ch == "\\":
            pos += 2
        elif ch == '"':
            return pos + 1
        elif ch in "\r\n":
            return -1
        else:
            pos += 1
    return -1


def _skip_balanced(query: str, pos: int, open_ch: str, close_ch: str) -> int:
    n = len(query)
    depth = 0
    while pos < n:
        pos = _skip_ws(query, pos)
        if pos >= n:
            return -1
        ch = query[pos]
        if ch == '"':
            pos = _skip_string(query, pos)
            if pos == -1:
                return -1
        elif ch == open_ch:
            depth += 1
            pos += 1
        elif ch == close_ch:
            depth -= 1
            pos += 1
            if depth == 0:
                return pos
        else:
            pos += 1
    return -1


def _read_name(query: str, pos: int) -> tuple[str, int] | None:
    n = len(query)
    if pos >= n or not (query[pos].isalpha() or query[pos] == "_"):
        return None
    end = pos + 1
    while end < n and (query[end].isalnum() or query[end] == "_"):
        end += 1
    return query[pos:end], end


def _contains_var(query: str, start: int, end: int, var_name: str) -> bool:
    pos = start
    while pos < end:
        pos = _skip_ws(query, pos)
        if pos >= end:
            return False
        ch = query[pos]
        if ch == '"':
            nxt = _skip_string(query, pos)
            if nxt == -1 or nxt > end:
                return True
            pos = nxt
        elif ch == "$":
            ident = _read_name(query, pos + 1)
            if ident is None:
                return True
            name, pos = ident
            if name == var_name:
                return True
        else:
            pos += 1
    return False


def is_graphql_mutation(query: str) -> bool:
    """Return True if a GraphQL document contains any mutation/subscription or invalid syntax."""
    n = len(query)
    i = 0
    saw_operation = False
    while True:
        i = _skip_ws(query, i)
        if i >= n:
            return not saw_operation
        ch = query[i]
        if ch == "{":
            saw_operation = True
            i = _skip_balanced(query, i, "{", "}")
            if i == -1:
                return True
            continue
        ident = _read_name(query, i)
        if ident is None:
            return True
        kw, i = ident
        if kw not in ("query", "fragment"):
            return True
        if kw == "query":
            saw_operation = True
        while True:
            i = _skip_ws(query, i)
            if i >= n:
                return True
            cur = query[i]
            if cur == "{":
                i = _skip_balanced(query, i, "{", "}")
                if i == -1:
                    return True
                break
            if cur == "(":
                i = _skip_balanced(query, i, "(", ")")
                if i == -1:
                    return True
            elif cur == '"':
                i = _skip_string(query, i)
                if i == -1:
                    return True
            elif cur in "}])":
                return True
            else:
                i += 1


def single_create_pr_input_var(query: str) -> str | None:
    """Return the variable name for a lone createPullRequest(input: $var) mutation, or None."""
    n = len(query)
    i = 0
    input_var: str | None = None
    var_check_spans: list[tuple[int, int]] = []

    while True:
        i = _skip_ws(query, i)
        if i >= n:
            break
        ident = _read_name(query, i)
        if ident is None:
            return None
        kw, i = ident
        if kw == "fragment":
            frag_start = i
            while True:
                i = _skip_ws(query, i)
                if i >= n:
                    return None
                cur = query[i]
                if cur == "{":
                    end = _skip_balanced(query, i, "{", "}")
                    if end == -1:
                        return None
                    var_check_spans.append((frag_start, end))
                    i = end
                    break
                if cur == "(":
                    i = _skip_balanced(query, i, "(", ")")
                elif cur == '"':
                    i = _skip_string(query, i)
                elif cur in "}])":
                    return None
                else:
                    i += 1
                if i == -1:
                    return None
            continue
        if kw != "mutation" or input_var is not None:
            return None

        i = _skip_ws(query, i)
        op_name = _read_name(query, i)
        if op_name is not None:
            _, i = op_name
            i = _skip_ws(query, i)
        if i < n and query[i] == "(":
            i = _skip_balanced(query, i, "(", ")")
            if i == -1:
                return None
            i = _skip_ws(query, i)
        if i >= n or query[i] != "{":
            return None

        body_end = _skip_balanced(query, i, "{", "}")
        if body_end == -1:
            return None
        pos = _skip_ws(query, i + 1)
        first = _read_name(query, pos)
        if first is None:
            return None
        field_name, pos = first
        pos = _skip_ws(query, pos)
        if pos < body_end - 1 and query[pos] == ":":
            pos = _skip_ws(query, pos + 1)
            aliased = _read_name(query, pos)
            if aliased is None:
                return None
            field_name, pos = aliased
            pos = _skip_ws(query, pos)
        if (
            field_name != "createPullRequest"
            or pos >= body_end - 1
            or query[pos] != "("
        ):
            return None
        args_end = _skip_balanced(query, pos, "(", ")")
        if args_end == -1 or args_end >= body_end:
            return None
        arg_pos = _skip_ws(query, pos + 1)
        arg_name_tok = _read_name(query, arg_pos)
        if arg_name_tok is None or arg_name_tok[0] != "input":
            return None
        arg_pos = _skip_ws(query, arg_name_tok[1])
        if arg_pos >= args_end - 1 or query[arg_pos] != ":":
            return None
        arg_pos = _skip_ws(query, arg_pos + 1)
        if arg_pos >= args_end - 1 or query[arg_pos] != "$":
            return None
        var_tok = _read_name(query, arg_pos + 1)
        if var_tok is None:
            return None
        var_name, arg_pos = var_tok
        if _skip_ws(query, arg_pos) != args_end - 1:
            return None

        pos = _skip_ws(query, args_end)
        if pos >= body_end - 1 or query[pos] != "{":
            return None
        sel_end = _skip_balanced(query, pos, "{", "}")
        if sel_end == -1 or sel_end >= body_end:
            return None
        if _skip_ws(query, sel_end) != body_end - 1:
            return None

        input_var = var_name
        var_check_spans.append((pos, sel_end))
        i = body_end

    if input_var is None:
        return None
    if any(_contains_var(query, s, e, input_var) for s, e in var_check_spans):
        return None
    return input_var
