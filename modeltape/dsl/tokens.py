"""Token definitions for the .tape model DSL."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto


class TokKind(Enum):
    # Structure
    EOF = auto()
    NEWLINE = auto()
    INDENT = auto()
    DEDENT = auto()

    # Identifiers & literals
    IDENT = auto()
    INT = auto()
    FLOAT = auto()
    STRING = auto()

    # Keywords
    MODEL = auto()
    BLOCK = auto()
    FN = auto()
    DEF = auto()
    PARAM = auto()
    BUFFER = auto()
    CONST = auto()
    FOR = auto()
    IN = auto()
    IF = auto()
    ELIF = auto()
    ELSE = auto()
    RETURN = auto()
    AS = auto()
    AND = auto()
    OR = auto()
    NOT = auto()
    TRUE = auto()
    FALSE = auto()
    NONE = auto()

    # Punctuation & operators
    LPAREN = auto()     # (
    RPAREN = auto()     # )
    LBRACK = auto()     # [
    RBRACK = auto()     # ]
    COLON = auto()      # :
    COMMA = auto()      # ,
    DOT = auto()        # .
    DOTDOT = auto()     # ..
    ARROW = auto()      # ->
    AT = auto()         # @
    EQ = auto()         # =
    PLUSEQ = auto()     # +=
    MINUSEQ = auto()    # -=
    STAREQ = auto()     # *=
    PLUS = auto()       # +
    MINUS = auto()      # -
    STAR = auto()       # *
    STARSTAR = auto()   # **
    SLASH = auto()      # /
    SLASHSLASH = auto() # //
    PERCENT = auto()    # %
    EQEQ = auto()       # ==
    NEQ = auto()        # !=
    LT = auto()         # <
    LTE = auto()        # <=
    GT = auto()         # >
    GTE = auto()        # >=


KEYWORDS: dict[str, TokKind] = {
    "model": TokKind.MODEL,
    "block": TokKind.BLOCK,
    "fn": TokKind.FN,
    "def": TokKind.DEF,
    "param": TokKind.PARAM,
    "buffer": TokKind.BUFFER,
    "const": TokKind.CONST,
    "for": TokKind.FOR,
    "in": TokKind.IN,
    "if": TokKind.IF,
    "elif": TokKind.ELIF,
    "else": TokKind.ELSE,
    "return": TokKind.RETURN,
    "as": TokKind.AS,
    "and": TokKind.AND,
    "or": TokKind.OR,
    "not": TokKind.NOT,
    "true": TokKind.TRUE,
    "True": TokKind.TRUE,
    "false": TokKind.FALSE,
    "False": TokKind.FALSE,
    "none": TokKind.NONE,
    "None": TokKind.NONE,
}


@dataclass(frozen=True)
class Token:
    kind: TokKind
    text: str
    line: int
    col: int

    def __repr__(self) -> str:
        return f"Token({self.kind.name}, {self.text!r}, {self.line}:{self.col})"
