"""Statement and decorator parser for .tape source files."""

from __future__ import annotations

from modeltape.dsl.ast_nodes import (
    AssignStmt,
    Decorator,
    Expr,
    ExprStmt,
    ForStmt,
    IfStmt,
    ReturnStmt,
    Stmt,
)
from modeltape.dsl.parse_expr import ExprParser, ParseError
from modeltape.dsl.tokens import TokKind, Token


class StmtParser(ExprParser):
    """Recursive-descent statement and decorator parser building on ExprParser."""

    def parse_decorators(self) -> tuple[Decorator, ...]:
        decs: list[Decorator] = []
        while self.match(TokKind.AT):
            name = self.expect(TokKind.IDENT, "expected decorator name").text
            args: list[Expr] = []
            kwargs: list[tuple[str, Expr]] = []
            if self.match(TokKind.LPAREN):
                args, kwargs = self.parse_call_args()
            self.expect(TokKind.NEWLINE)
            decs.append(Decorator(name, tuple(args), tuple(kwargs)))
            self.skip_newlines()
        return tuple(decs)

    def parse_suite(self) -> tuple[Stmt, ...]:
        self.expect(TokKind.NEWLINE)
        self.expect(TokKind.INDENT)
        stmts: list[Stmt] = []
        while self.peek().kind not in (TokKind.DEDENT, TokKind.EOF):
            self.skip_newlines()
            if self.peek().kind in (TokKind.DEDENT, TokKind.EOF):
                break
            stmts.append(self.parse_stmt())
            self.skip_newlines()
        self.expect(TokKind.DEDENT)
        return tuple(stmts)

    def parse_stmt(self) -> Stmt:
        decs = self.parse_decorators()
        k = self.peek().kind
        if k == TokKind.FOR:
            return self.parse_for(decs)
        if decs:
            raise ParseError("decorators inside functions are only valid on 'for' loops", self.peek(), self.filename)
        if k == TokKind.IF:
            return self.parse_if()
        if k == TokKind.RETURN:
            self.advance()
            if self.peek().kind == TokKind.NEWLINE:
                self.advance()
                return ReturnStmt(None)
            val = self.parse_tuple_or_expr()
            self.expect(TokKind.NEWLINE)
            return ReturnStmt(val)

        # Assignment (single or tuple target) or expression statement
        saved = self.pos
        if self._looks_like_assign():
            targets: list[str] = [self.expect(TokKind.IDENT).text]
            while self.match(TokKind.COMMA):
                targets.append(self.expect(TokKind.IDENT).text)
            op_tok = self.expect_assign_op()
            val = self.parse_tuple_or_expr()
            self.expect(TokKind.NEWLINE)
            return AssignStmt(tuple(targets), val, op_tok.text)

        self.pos = saved
        expr = self.parse_expr()
        self.expect(TokKind.NEWLINE)
        return ExprStmt(expr)

    def _looks_like_assign(self) -> bool:
        i = 0
        if self.peek(i).kind != TokKind.IDENT:
            return False
        i += 1
        while self.peek(i).kind == TokKind.COMMA:
            if self.peek(i + 1).kind != TokKind.IDENT:
                return False
            i += 2
        return self.peek(i).kind in (TokKind.EQ, TokKind.PLUSEQ, TokKind.MINUSEQ, TokKind.STAREQ)

    def expect_assign_op(self) -> Token:
        tok = self.peek()
        if tok.kind in (TokKind.EQ, TokKind.PLUSEQ, TokKind.MINUSEQ, TokKind.STAREQ):
            return self.advance()
        raise ParseError("expected assignment operator", tok, self.filename)

    def parse_for(self, decorators: tuple[Decorator, ...]) -> ForStmt:
        self.expect(TokKind.FOR)
        vars_: list[str] = [self.expect(TokKind.IDENT).text]
        while self.match(TokKind.COMMA):
            vars_.append(self.expect(TokKind.IDENT).text)
        self.expect(TokKind.IN)
        iterable = self.parse_range_or_expr()
        self.expect(TokKind.COLON)
        body = self.parse_suite()
        return ForStmt(tuple(vars_), iterable, body, decorators)

    def parse_if(self) -> IfStmt:
        branches: list[tuple[Expr, tuple[Stmt, ...]]] = []
        self.expect(TokKind.IF)
        cond = self.parse_expr()
        self.expect(TokKind.COLON)
        branches.append((cond, self.parse_suite()))
        while self.match(TokKind.ELIF):
            c = self.parse_expr()
            self.expect(TokKind.COLON)
            branches.append((c, self.parse_suite()))
        else_body: tuple[Stmt, ...] = ()
        if self.match(TokKind.ELSE):
            self.expect(TokKind.COLON)
            else_body = self.parse_suite()
        return IfStmt(tuple(branches), else_body)
