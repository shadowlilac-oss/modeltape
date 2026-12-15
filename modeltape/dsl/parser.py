"""Recursive-descent parser for .tape source files (top-level declarations, blocks, types)."""

from __future__ import annotations

from modeltape.dsl.ast_nodes import (
    BlockDef,
    ConstDecl,
    Decorator,
    Expr,
    FieldDecl,
    MethodDef,
    ParamArg,
    Program,
    TemplateParam,
    TensorType,
    TupleType,
    TypeSpec,
    WeightDecl,
)
from modeltape.dsl.lexer import tokenize
from modeltape.dsl.parse_expr import ParseError
from modeltape.dsl.parse_stmt import StmtParser
from modeltape.dsl.tokens import TokKind

_DTYPES = {"bf16", "f16", "f32", "i32", "i64", "fp8", "fp6", "fp4", "u8", "bool"}


class Parser(StmtParser):
    """Full .tape recursive-descent parser (top-level declarations + statements + expressions)."""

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
            if k in (TokKind.PARAM, TokKind.BUFFER):
                weights.extend(self.parse_param_decl(is_buffer=(k == TokKind.BUFFER)))
            elif k in (TokKind.DEF, TokKind.FN):
                methods.append(self.parse_method(decs))
            elif k == TokKind.IDENT and self.peek(1).kind == TokKind.EQ:
                fname = self.advance().text
                self.advance()  # =
                val = self.parse_expr()
                self.expect(TokKind.NEWLINE)
                fields.append(FieldDecl(fname, val))
            else:
                raise ParseError(
                    "expected 'param', 'buffer', field assignment, or 'def' inside block", self.peek(), self.filename
                )
            self.skip_newlines()

        self.expect(TokKind.DEDENT)
        return BlockDef(name, is_model, tparams, tuple(weights), tuple(fields), tuple(methods), decorators)

    def parse_param_decl(self, is_buffer: bool = False) -> list[WeightDecl]:
        self.expect(TokKind.BUFFER if is_buffer else TokKind.PARAM)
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
            decls.append(WeightDecl(name, tspec, alias=alias, init=init, requires_grad=not is_buffer))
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


def parse_tape(source: str, filename: str = "<tape>") -> Program:
    """Parse .tape source code into an AST Program."""
    return Parser(tokenize(source, filename), filename).parse_program()


__all__ = ["ParseError", "Parser", "parse_tape", "_DTYPES"]
