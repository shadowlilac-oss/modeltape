"""Expression parser and token-cursor base for .tape source files."""

from __future__ import annotations

from modeltape.dsl.ast_nodes import (
    Attr,
    BinOp,
    BoolLit,
    Call,
    Expr,
    FloatLit,
    Index,
    IntLit,
    ListComp,
    ListLit,
    NoneLit,
    RangeExpr,
    SliceExpr,
    StrLit,
    Ternary,
    TupleLit,
    UnaryOp,
    Var,
)
from modeltape.dsl.tokens import TokKind, Token


class ParseError(SyntaxError):
    def __init__(self, msg: str, tok: Token, filename: str = "<tape>") -> None:
        super().__init__(f"{filename}:{tok.line}:{tok.col}: {msg} (got {tok.kind.name} {tok.text!r})")
        self.tok = tok


class ExprParser:
    """Recursive-descent expression parser with lookahead token cursor."""

    def __init__(self, tokens: list[Token], filename: str = "<tape>") -> None:
        self.tokens = tokens
        self.pos = 0
        self.filename = filename

    def peek(self, offset: int = 0) -> Token:
        idx = min(self.pos + offset, len(self.tokens) - 1)
        return self.tokens[idx]

    def advance(self) -> Token:
        tok = self.tokens[self.pos]
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def match(self, *kinds: TokKind) -> Token | None:
        if self.peek().kind in kinds:
            return self.advance()
        return None

    def expect(self, kind: TokKind, msg: str = "") -> Token:
        tok = self.peek()
        if tok.kind != kind:
            raise ParseError(msg or f"expected {kind.name}", tok, self.filename)
        return self.advance()

    def skip_newlines(self) -> None:
        while self.match(TokKind.NEWLINE):
            pass

    # --- Expressions ---

    def parse_tuple_or_expr(self) -> Expr:
        first = self.parse_expr()
        if self.peek().kind != TokKind.COMMA:
            return first
        items = [first]
        while self.match(TokKind.COMMA):
            if self.peek().kind in (TokKind.NEWLINE, TokKind.RPAREN):
                break
            items.append(self.parse_expr())
        return TupleLit(tuple(items))

    def parse_range_or_expr(self) -> Expr:
        start = self.parse_expr()
        if self.match(TokKind.DOTDOT):
            stop = self.parse_expr()
            return RangeExpr(start, stop)
        return start

    def parse_expr(self) -> Expr:
        expr = self.parse_or()
        if self.match(TokKind.IF):
            cond = self.parse_or()
            self.expect(TokKind.ELSE, "expected 'else' in ternary expression")
            else_expr = self.parse_expr()
            return Ternary(cond, expr, else_expr)
        return expr

    def parse_or(self) -> Expr:
        left = self.parse_and()
        while self.match(TokKind.OR):
            left = BinOp("or", left, self.parse_and())
        return left

    def parse_and(self) -> Expr:
        left = self.parse_not()
        while self.match(TokKind.AND):
            left = BinOp("and", left, self.parse_not())
        return left

    def parse_not(self) -> Expr:
        if self.match(TokKind.NOT):
            return UnaryOp("not", self.parse_not())
        return self.parse_compare()

    def parse_compare(self) -> Expr:
        left = self.parse_add()
        while True:
            tok = self.peek()
            if tok.kind in (TokKind.EQEQ, TokKind.NEQ, TokKind.LT, TokKind.LTE, TokKind.GT, TokKind.GTE, TokKind.IN):
                op = self.advance().text
                left = BinOp(op, left, self.parse_add())
            elif tok.kind == TokKind.NOT and self.peek(1).kind == TokKind.IN:
                self.advance()
                self.advance()
                left = BinOp("not_in", left, self.parse_add())
            else:
                break
        return left

    def parse_add(self) -> Expr:
        left = self.parse_mul()
        while self.peek().kind in (TokKind.PLUS, TokKind.MINUS):
            op = self.advance().text
            left = BinOp(op, left, self.parse_mul())
        return left

    def parse_mul(self) -> Expr:
        left = self.parse_unary()
        while self.peek().kind in (TokKind.STAR, TokKind.SLASH, TokKind.SLASHSLASH, TokKind.PERCENT):
            op = self.advance().text
            left = BinOp(op, left, self.parse_unary())
        return left

    def parse_unary(self) -> Expr:
        if self.peek().kind in (TokKind.MINUS, TokKind.PLUS):
            op = self.advance().text
            return UnaryOp(op, self.parse_unary())
        return self.parse_power()

    def parse_power(self) -> Expr:
        base = self.parse_postfix()
        if self.match(TokKind.STARSTAR):
            return BinOp("**", base, self.parse_unary())
        return base

    def parse_postfix(self) -> Expr:
        expr = self.parse_primary()
        while True:
            if self.match(TokKind.DOT):
                name = self.expect(TokKind.IDENT).text
                expr = Attr(expr, name)
            elif self.peek().kind == TokKind.LT and self._looks_like_template_call():
                targs = self.parse_template_args()
                self.expect(TokKind.LPAREN)
                args, kwargs = self.parse_call_args()
                expr = Call(expr, targs, tuple(args), tuple(kwargs))
            elif self.match(TokKind.LPAREN):
                args, kwargs = self.parse_call_args()
                expr = Call(expr, (), tuple(args), tuple(kwargs))
            elif self.match(TokKind.LBRACK):
                indices = self.parse_index_args()
                expr = Index(expr, tuple(indices))
            else:
                break
        return expr

    def _looks_like_template_call(self) -> bool:
        # Lookahead: matching `< ... >(` with balanced parens/brackets and no newline
        depth = 0
        i = 0
        while True:
            tok = self.peek(i)
            if tok.kind in (TokKind.EOF, TokKind.NEWLINE):
                return False
            if tok.kind == TokKind.LT:
                depth += 1
            elif tok.kind == TokKind.GT:
                depth -= 1
                if depth == 0:
                    return self.peek(i + 1).kind == TokKind.LPAREN
            i += 1

    def parse_template_args(self) -> tuple[tuple[str | None, Expr], ...]:
        self.expect(TokKind.LT)
        targs: list[tuple[str | None, Expr]] = []
        while self.peek().kind != TokKind.GT:
            if self.peek().kind == TokKind.IDENT and self.peek(1).kind == TokKind.EQ:
                k = self.advance().text
                self.advance()
                targs.append((k, self.parse_add()))
            else:
                targs.append((None, self.parse_add()))
            if not self.match(TokKind.COMMA):
                break
        self.expect(TokKind.GT)
        return tuple(targs)

    def parse_call_args(self) -> tuple[list[Expr], list[tuple[str, Expr]]]:
        args: list[Expr] = []
        kwargs: list[tuple[str, Expr]] = []
        while self.peek().kind != TokKind.RPAREN:
            if self.peek().kind == TokKind.IDENT and self.peek(1).kind == TokKind.EQ:
                k = self.advance().text
                self.advance()
                kwargs.append((k, self.parse_expr()))
            else:
                args.append(self.parse_expr())
            if not self.match(TokKind.COMMA):
                break
        self.expect(TokKind.RPAREN)
        return args, kwargs

    def parse_index_args(self) -> list[Expr]:
        indices: list[Expr] = []
        while self.peek().kind != TokKind.RBRACK:
            if self.peek().kind == TokKind.COLON:
                self.advance()
                stop = None if self.peek().kind in (TokKind.COMMA, TokKind.RBRACK, TokKind.COLON) else self.parse_expr()
                step = None
                if self.match(TokKind.COLON):
                    step = None if self.peek().kind in (TokKind.COMMA, TokKind.RBRACK) else self.parse_expr()
                indices.append(SliceExpr(None, stop, step))
            else:
                first = self.parse_expr()
                if self.match(TokKind.COLON):
                    stop = None if self.peek().kind in (TokKind.COMMA, TokKind.RBRACK, TokKind.COLON) else self.parse_expr()
                    step = None
                    if self.match(TokKind.COLON):
                        step = None if self.peek().kind in (TokKind.COMMA, TokKind.RBRACK) else self.parse_expr()
                    indices.append(SliceExpr(first, stop, step))
                else:
                    indices.append(first)
            if not self.match(TokKind.COMMA):
                break
        self.expect(TokKind.RBRACK)
        return indices

    def parse_primary(self) -> Expr:
        tok = self.peek()
        if tok.kind == TokKind.INT:
            self.advance()
            return IntLit(int(tok.text))
        if tok.kind == TokKind.FLOAT:
            self.advance()
            return FloatLit(float(tok.text))
        if tok.kind == TokKind.TRUE:
            self.advance()
            return BoolLit(True)
        if tok.kind == TokKind.FALSE:
            self.advance()
            return BoolLit(False)
        if tok.kind == TokKind.NONE:
            self.advance()
            return NoneLit()
        if tok.kind == TokKind.STRING:
            self.advance()
            return StrLit(tok.text)
        if tok.kind == TokKind.IDENT:
            self.advance()
            return Var(tok.text)
        if tok.kind == TokKind.LPAREN:
            self.advance()
            if self.match(TokKind.RPAREN):
                return TupleLit(())
            expr = self.parse_tuple_or_expr()
            self.expect(TokKind.RPAREN)
            return expr
        if tok.kind == TokKind.LBRACK:
            self.advance()
            if self.match(TokKind.RBRACK):
                return ListLit(())
            first = self.parse_expr()
            if self.match(TokKind.FOR):
                vname = self.expect(TokKind.IDENT).text
                self.expect(TokKind.IN)
                iterable = self.parse_range_or_expr()
                self.expect(TokKind.RBRACK)
                return ListComp(first, vname, iterable)
            items = [first]
            while self.match(TokKind.COMMA):
                if self.peek().kind == TokKind.RBRACK:
                    break
                items.append(self.parse_expr())
            self.expect(TokKind.RBRACK)
            return ListLit(tuple(items))
        raise ParseError("unexpected token in expression", tok, self.filename)
