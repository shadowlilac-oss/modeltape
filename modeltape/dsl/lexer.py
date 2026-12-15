"""Indentation-aware lexer for .tape source files."""

from __future__ import annotations

from modeltape.dsl.tokens import KEYWORDS, TokKind, Token


class LexError(SyntaxError):
    def __init__(self, msg: str, line: int, col: int, filename: str = "<tape>") -> None:
        super().__init__(f"{filename}:{line}:{col}: {msg}")
        self.line = line
        self.col = col


_TWO_CHAR: dict[str, TokKind] = {
    "..": TokKind.DOTDOT,
    "->": TokKind.ARROW,
    "+=": TokKind.PLUSEQ,
    "-=": TokKind.MINUSEQ,
    "*=": TokKind.STAREQ,
    "**": TokKind.STARSTAR,
    "//": TokKind.SLASHSLASH,
    "==": TokKind.EQEQ,
    "!=": TokKind.NEQ,
    "<=": TokKind.LTE,
    ">=": TokKind.GTE,
}

_ONE_CHAR: dict[str, TokKind] = {
    "(": TokKind.LPAREN,
    ")": TokKind.RPAREN,
    "[": TokKind.LBRACK,
    "]": TokKind.RBRACK,
    ":": TokKind.COLON,
    ",": TokKind.COMMA,
    ".": TokKind.DOT,
    "@": TokKind.AT,
    "=": TokKind.EQ,
    "+": TokKind.PLUS,
    "-": TokKind.MINUS,
    "*": TokKind.STAR,
    "/": TokKind.SLASH,
    "%": TokKind.PERCENT,
    "<": TokKind.LT,
    ">": TokKind.GT,
}


def tokenize(source: str, filename: str = "<tape>") -> list[Token]:
    """Convert .tape source text into a stream of Tokens with INDENT/DEDENT."""
    tokens: list[Token] = []
    indent_stack: list[int] = [0]
    paren_depth = 0
    lines = source.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    for line_no, raw in enumerate(lines, start=1):
        # Strip comment-only or blank lines outside brackets
        stripped = raw.lstrip(" \t")
        if not stripped or stripped.startswith("#") or stripped.startswith("//"):
            continue

        # Handle indentation at start of logical line
        if paren_depth == 0:
            indent = 0
            for ch in raw:
                if ch == " ":
                    indent += 1
                elif ch == "\t":
                    indent += 4
                else:
                    break
            if indent > indent_stack[-1]:
                indent_stack.append(indent)
                tokens.append(Token(TokKind.INDENT, "", line_no, 1))
            elif indent < indent_stack[-1]:
                while indent < indent_stack[-1]:
                    indent_stack.pop()
                    tokens.append(Token(TokKind.DEDENT, "", line_no, 1))
                if indent != indent_stack[-1]:
                    raise LexError("inconsistent dedent level", line_no, indent + 1, filename)

        i = 0
        n = len(raw)
        while i < n:
            ch = raw[i]
            if ch in " \t":
                i += 1
                continue
            if ch == "#" or (ch == "/" and i + 1 < n and raw[i + 1] == "/"):
                break

            col = i + 1
            # String literal
            if ch in ('"', "'"):
                quote = ch
                j = i + 1
                chars: list[str] = []
                while j < n and raw[j] != quote:
                    if raw[j] == "\\" and j + 1 < n:
                        j += 1
                        esc = {"n": "\n", "t": "\t", "\\": "\\", '"': '"', "'": "'"}.get(raw[j], raw[j])
                        chars.append(esc)
                    else:
                        chars.append(raw[j])
                    j += 1
                if j >= n:
                    raise LexError("unterminated string literal", line_no, col, filename)
                tokens.append(Token(TokKind.STRING, "".join(chars), line_no, col))
                i = j + 1
                continue

            # Number literal (int or float; careful not to eat '..' range operator!)
            if ch.isdigit():
                j = i
                is_float = False
                while j < n and (raw[j].isdigit() or raw[j] == "_"):
                    j += 1
                if j < n and raw[j] == "." and not (j + 1 < n and raw[j + 1] == "."):
                    is_float = True
                    j += 1
                    while j < n and (raw[j].isdigit() or raw[j] == "_"):
                        j += 1
                if j < n and raw[j] in ("e", "E"):
                    is_float = True
                    j += 1
                    if j < n and raw[j] in ("+", "-"):
                        j += 1
                    while j < n and raw[j].isdigit():
                        j += 1
                text = raw[i:j].replace("_", "")
                tokens.append(Token(TokKind.FLOAT if is_float else TokKind.INT, text, line_no, col))
                i = j
                continue

            # Identifier or keyword
            if ch.isalpha() or ch == "_":
                j = i + 1
                while j < n and (raw[j].isalnum() or raw[j] == "_"):
                    j += 1
                text = raw[i:j]
                kind = KEYWORDS.get(text, TokKind.IDENT)
                tokens.append(Token(kind, text, line_no, col))
                i = j
                continue

            # Two-char operators
            if i + 1 < n and raw[i : i + 2] in _TWO_CHAR:
                two = raw[i : i + 2]
                tokens.append(Token(_TWO_CHAR[two], two, line_no, col))
                i += 2
                continue

            # Single-char operators & brackets
            if ch in _ONE_CHAR:
                kind = _ONE_CHAR[ch]
                if kind in (TokKind.LPAREN, TokKind.LBRACK):
                    paren_depth += 1
                elif kind in (TokKind.RPAREN, TokKind.RBRACK):
                    paren_depth = max(0, paren_depth - 1)
                tokens.append(Token(kind, ch, line_no, col))
                i += 1
                continue

            raise LexError(f"unexpected character {ch!r}", line_no, col, filename)

        if paren_depth == 0:
            tokens.append(Token(TokKind.NEWLINE, "\n", line_no, n + 1))

    if paren_depth != 0:
        raise LexError("unclosed '(' or '[' at end of file", len(lines), 1, filename)

    while len(indent_stack) > 1:
        indent_stack.pop()
        tokens.append(Token(TokKind.DEDENT, "", len(lines) + 1, 1))

    tokens.append(Token(TokKind.EOF, "", len(lines) + 1, 1))
    return tokens
