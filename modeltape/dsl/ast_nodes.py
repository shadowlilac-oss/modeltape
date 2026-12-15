"""AST node definitions for the .tape model DSL."""

from __future__ import annotations

from dataclasses import dataclass, field


# --- Types ---

@dataclass(frozen=True)
class TensorType:
    dtype: str  # "bf16" | "f32" | "i32" | "i64" | "fp8" | "fp4"
    dims: tuple[Expr, ...]


@dataclass(frozen=True)
class TupleType:
    items: tuple[TensorType, ...]


TypeSpec = TensorType | TupleType


# --- Expressions ---

class Expr:
    pass


@dataclass(frozen=True)
class IntLit(Expr):
    value: int


@dataclass(frozen=True)
class FloatLit(Expr):
    value: float


@dataclass(frozen=True)
class BoolLit(Expr):
    value: bool


@dataclass(frozen=True)
class StrLit(Expr):
    value: str


@dataclass(frozen=True)
class NoneLit(Expr):
    pass


@dataclass(frozen=True)
class Var(Expr):
    name: str


@dataclass(frozen=True)
class UnaryOp(Expr):
    op: str  # "-" | "+" | "not"
    operand: Expr


@dataclass(frozen=True)
class BinOp(Expr):
    op: str  # + - * / // % ** == != < <= > >= and or in not_in
    left: Expr
    right: Expr


@dataclass(frozen=True)
class Ternary(Expr):
    cond: Expr
    then_expr: Expr
    else_expr: Expr


@dataclass(frozen=True)
class Call(Expr):
    callee: Expr
    type_args: tuple[tuple[str | None, Expr], ...]  # C++-style <D=4096, H=32>
    args: tuple[Expr, ...]
    kwargs: tuple[tuple[str, Expr], ...]


@dataclass(frozen=True)
class Attr(Expr):
    obj: Expr
    name: str


@dataclass(frozen=True)
class Index(Expr):
    obj: Expr
    indices: tuple[Expr, ...]


@dataclass(frozen=True)
class SliceExpr(Expr):
    start: Expr | None
    stop: Expr | None
    step: Expr | None = None


@dataclass(frozen=True)
class ListLit(Expr):
    items: tuple[Expr, ...]


@dataclass(frozen=True)
class TupleLit(Expr):
    items: tuple[Expr, ...]


@dataclass(frozen=True)
class RangeExpr(Expr):
    start: Expr
    stop: Expr


@dataclass(frozen=True)
class ListComp(Expr):
    elem: Expr
    var: str
    iterable: Expr


# --- Decorators & Declarations ---

@dataclass(frozen=True)
class Decorator:
    name: str
    args: tuple[Expr, ...] = ()
    kwargs: tuple[tuple[str, Expr], ...] = ()


@dataclass(frozen=True)
class TemplateParam:
    name: str
    default: Expr | None = None


@dataclass(frozen=True)
class ParamArg:
    name: str
    type_spec: TypeSpec | None = None
    default: Expr | None = None


@dataclass(frozen=True)
class WeightDecl:
    name: str
    type_spec: TensorType
    alias: str | None = None
    init: str | None = None
    requires_grad: bool = True


# --- Statements ---

class Stmt:
    pass


@dataclass(frozen=True)
class AssignStmt(Stmt):
    targets: tuple[str, ...]
    value: Expr
    op: str = "="  # "=" | "+=" | "-=" | "*="


@dataclass(frozen=True)
class ForStmt(Stmt):
    vars: tuple[str, ...]
    iterable: Expr
    body: tuple[Stmt, ...]
    decorators: tuple[Decorator, ...] = ()


@dataclass(frozen=True)
class IfStmt(Stmt):
    branches: tuple[tuple[Expr, tuple[Stmt, ...]], ...]  # (cond, body) for if + elifs
    else_body: tuple[Stmt, ...] = ()


@dataclass(frozen=True)
class ReturnStmt(Stmt):
    value: Expr | None


@dataclass(frozen=True)
class ExprStmt(Stmt):
    expr: Expr


# --- Top-level items ---

@dataclass(frozen=True)
class ConstDecl:
    name: str
    value: Expr


@dataclass(frozen=True)
class MethodDef:
    name: str
    template_params: tuple[TemplateParam, ...]
    args: tuple[ParamArg, ...]
    ret_type: TypeSpec | None
    body: tuple[Stmt, ...]
    decorators: tuple[Decorator, ...] = ()


@dataclass(frozen=True)
class FieldDecl:
    name: str
    value: Expr


@dataclass(frozen=True)
class BlockDef:
    name: str
    is_model: bool
    template_params: tuple[TemplateParam, ...]
    weights: tuple[WeightDecl, ...] = ()
    fields: tuple[FieldDecl, ...] = ()
    methods: tuple[MethodDef, ...] = ()
    decorators: tuple[Decorator, ...] = ()


@dataclass(frozen=True)
class Program:
    filename: str
    consts: tuple[ConstDecl, ...] = field(default_factory=tuple)
    functions: tuple[MethodDef, ...] = field(default_factory=tuple)
    blocks: tuple[BlockDef, ...] = field(default_factory=tuple)
    models: tuple[BlockDef, ...] = field(default_factory=tuple)
