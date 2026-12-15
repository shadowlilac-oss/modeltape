"""Recursive-descent parser for .tape source files (Python indentation + C++ templates/types)."""

from __future__ import annotations

from modeltape.dsl.ast_nodes import (
    AssignStmt,
    Attr,
    BinOp,
    BlockDef,
    BoolLit,
    Call,
    ConstDecl,
    Decorator,
    Expr,
    ExprStmt,
    FieldDecl,
    FloatLit,
    ForStmt,
    IfStmt,
    Index,
    IntLit,
    ListComp,
    ListLit,
    MethodDef,
    NoneLit,
    ParamArg,
    Program,
    RangeExpr,
    ReturnStmt,
    SliceExpr,
    Stmt,
    StrLit,
    TemplateParam,
    TensorType,
    Ternary,
    TupleLit,
    TupleType,
    TypeSpec,
    UnaryOp,
    Var,
    WeightDecl,
)
from modeltape.dsl.lexer import tokenize
from modeltape.dsl.tokens import TokKind, Token

_DTYPES = {"bf16", "f16", "f32", "i32", "i64", "fp8", "fp6", "fp4", "u8", "bool"}


class ParseError(SyntaxError):
    def __init__(self, msg: str, tok: Token, filename: str = "<tape>") -> None:
        super().__init__(f"{filename}:{tok.line}:{tok.col}: {msg} (got {tok.kind.name} {tok.text!r})")
        self.tok = tok


class Parser:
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

    # --- Top level ---

    def parse_program(self) -> Program:
        consts: list[ConstDecl] = []
        funcs: list[MethodDef] = []
        blocks: list[BlockDef] = []
        models: list[BlockDef] = []
        self.skip_newlines()
        while self.peek().kind != TokKind.EOF:
            decs = self.parse_decorators()
            k = self.peek().kind
            if k == TokKind.CONST:
                consts.append(self.parse_const())
            elif k in (TokKind.FN, TokKind.DEF):
                funcs.append(self.parse_method(decs))
            elif k == TokKind.BLOCK:
                blocks.append(self.parse_block(is_model=False, decorators=decs))
            elif k == TokKind.MODEL:
                models.append(self.parse_block(is_model=True, decorators=decs))
            else:
                raise ParseError("expected 'model', 'block', 'fn', 'def', or 'const'", self.peek(), self.filename)
            self.skip_newlines()
        return Program(self.filename, tuple(consts), tuple(funcs), tuple(blocks), tuple(models))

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

    def parse_const(self) -> ConstDecl:
        self.expect(TokKind.CONST)
        name = self.expect(TokKind.IDENT).text
        self.expect(TokKind.EQ)
        val = self.parse_expr()
        self.expect(TokKind.NEWLINE)
        return ConstDecl(name, val)

    def parse_template_params(self) -> tuple[TemplateParam, ...]:
        if not self.match(TokKind.LT):
            return ()
        params: list[TemplateParam] = []
        while self.peek().kind != TokKind.GT:
            name = self.expect(TokKind.IDENT, "expected template parameter name").text
            default = self.parse_add() if self.match(TokKind.EQ) else None
            params.append(TemplateParam(name, default))
            if not self.match(TokKind.COMMA):
                break
        self.expect(TokKind.GT, "expected '>' closing template parameters")
        return tuple(params)

    def parse_block(self, is_model: bool, decorators: tuple[Decorator, ...]) -> BlockDef:
        self.advance()  # block / model
        name = self.expect(TokKind.IDENT, "expected block/model name").text
        tparams = self.parse_template_params()
        self.expect(TokKind.COLON)
        self.expect(TokKind.NEWLINE)
        self.expect(TokKind.INDENT)

        weights: list[WeightDecl] = []
        fields: list[FieldDecl] = []
        methods: list[MethodDef] = []

        while self.peek().kind not in (TokKind.DEDENT, TokKind.EOF):
            self.skip_newlines()
            if self.peek().kind in (TokKind.DEDENT, TokKind.EOF):
                break
            decs = self.parse_decorators()
            k = self.peek().kind
            if k == TokKind.PARAM:
                weights.extend(self.parse_param_decl())
            elif k in (TokKind.DEF, TokKind.FN):
                methods.append(self.parse_method(decs))
            elif k == TokKind.IDENT and self.peek(1).kind == TokKind.EQ:
                fname = self.advance().text
                self.advance()  # =
                val = self.parse_expr()
                self.expect(TokKind.NEWLINE)
                fields.append(FieldDecl(fname, val))
            else:
                raise ParseError("expected 'param', field assignment, or 'def' inside block", self.peek(), self.filename)
            self.skip_newlines()

        self.expect(TokKind.DEDENT)
        return BlockDef(name, is_model, tparams, tuple(weights), tuple(fields), tuple(methods), decorators)

    def parse_param_decl(self) -> list[WeightDecl]:
        self.expect(TokKind.PARAM)
        decls: list[WeightDecl] = []
        while True:
            name = self.expect(TokKind.IDENT, "expected weight name").text
            self.expect(TokKind.COLON, "expected ':' after weight name")
            tspec = self.parse_tensor_type()
            alias = None
            init = None
            if self.match(TokKind.AS):
                alias = self.expect(TokKind.STRING, "expected safetensors alias string").text
            if self.peek().kind == TokKind.IDENT and self.peek().text == "init":
                self.advance()
                self.expect(TokKind.EQ)
                init = self.expect(TokKind.STRING).text
            decls.append(WeightDecl(name, tspec, alias=alias, init=init))
            if not self.match(TokKind.COMMA):
                break
        self.expect(TokKind.NEWLINE)
        return decls

    def parse_method(self, decorators: tuple[Decorator, ...]) -> MethodDef:
        self.advance()  # def or fn
        name = self.expect(TokKind.IDENT).text
        tparams = self.parse_template_params()
        self.expect(TokKind.LPAREN)
        args: list[ParamArg] = []
        while self.peek().kind != TokKind.RPAREN:
            aname = self.expect(TokKind.IDENT).text
            tspec = self.parse_type_spec() if self.match(TokKind.COLON) else None
            default = self.parse_expr() if self.match(TokKind.EQ) else None
            args.append(ParamArg(aname, tspec, default))
            if not self.match(TokKind.COMMA):
                break
        self.expect(TokKind.RPAREN)
        ret = self.parse_type_spec() if self.match(TokKind.ARROW) else None
        self.expect(TokKind.COLON)
        body = self.parse_suite()
        return MethodDef(name, tparams, tuple(args), ret, body, decorators)

    # --- Types ---

    def parse_type_spec(self) -> TypeSpec:
        if self.match(TokKind.LPAREN):
            items: list[TensorType] = []
            while self.peek().kind != TokKind.RPAREN:
                items.append(self.parse_tensor_type())
                if not self.match(TokKind.COMMA):
                    break
            self.expect(TokKind.RPAREN)
            return TupleType(tuple(items))
        return self.parse_tensor_type()

    def parse_tensor_type(self) -> TensorType:
        dtype = "bf16"
        if self.peek().kind == TokKind.IDENT and self.peek().text in _DTYPES:
            dtype = self.advance().text
        self.expect(TokKind.LBRACK, "expected '[' in tensor shape")
        dims: list[Expr] = []
        while self.peek().kind != TokKind.RBRACK:
            dims.append(self.parse_expr())
            if not self.match(TokKind.COMMA):
                break
        self.expect(TokKind.RBRACK, "expected ']' closing tensor shape")
        return TensorType(dtype, tuple(dims))

    # --- Statements ---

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
                self.advance(); self.advance()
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
            self.advance(); return IntLit(int(tok.text))
        if tok.kind == TokKind.FLOAT:
            self.advance(); return FloatLit(float(tok.text))
        if tok.kind == TokKind.TRUE:
            self.advance(); return BoolLit(True)
        if tok.kind == TokKind.FALSE:
            self.advance(); return BoolLit(False)
        if tok.kind == TokKind.NONE:
            self.advance(); return NoneLit()
        if tok.kind == TokKind.STRING:
            self.advance(); return StrLit(tok.text)
        if tok.kind == TokKind.IDENT:
            self.advance(); return Var(tok.text)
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


def parse_tape(source: str, filename: str = "<tape>") -> Program:
    """Parse .tape source code into an AST Program."""
    return Parser(tokenize(source, filename), filename).parse_program()
