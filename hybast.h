// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
//
// hybast.h -- self-contained Python AST node model.
//
// WHY THIS FILE EXISTS
// --------------------
// The transcoder was written in 2018/2019 against CPython's <Python-ast.h>,
// which was a *public* header at the time. It no longer is:
//   * 3.8  folded Num / Str / Bytes / NameConstant / Ellipsis into Constant
//   * 3.9  deleted slice_ty (Index / ExtSlice) and retyped asdl_seq into
//          asdl_expr_seq / asdl_stmt_seq / ...
//   * 3.10 removed PyParser_ASTFromString and moved PyArena out of the public API
//   * 3.9+ ships the AST only as Include/internal/pycore_ast.h, gated behind
//          Py_BUILD_CORE and explicitly documented as unstable
//
// Chasing that moving target is what killed this code once already. So instead
// of porting the transcoder *forward* onto a private API, we own the node model
// here, in the 3.7 shape the transcoder already speaks, and populate it from a
// JSON document produced by Python's own `ast` module (see astexport.py).
//
// Consequence: this header deliberately keeps the pre-3.9 names and layout.
// It is NOT a CPython header and must never be reconciled with one. Only
// <Python.h> public API is used, for PyObject payloads (identifiers and
// constants), which never broke.
//
// Directive: do not "modernize" Num_kind/Str_kind/slice_ty away to match a
// current CPython. The Python-side exporter is what adapts to new CPython
// versions; this shape is the transcoder's stable contract.

#pragma once

#include <Python.h>

#include "Transcoder/msvc_compat.h"

// ---------------------------------------------------------------------------
// Payload aliases (identical to CPython 3.7's Python-ast.h)
// ---------------------------------------------------------------------------

typedef PyObject *identifier;
typedef PyObject *string;
typedef PyObject *bytes;
typedef PyObject *object;
typedef PyObject *singleton;
typedef PyObject *constant;

// ---------------------------------------------------------------------------
// Node handles
// ---------------------------------------------------------------------------

typedef struct _mod *mod_ty;
typedef struct _stmt *stmt_ty;
typedef struct _expr *expr_ty;
typedef struct _slice *slice_ty;
typedef struct _arguments *arguments_ty;
typedef struct _arg *arg_ty;
typedef struct _keyword *keyword_ty;
typedef struct _alias *alias_ty;
typedef struct _comprehension *comprehension_ty;
typedef struct _excepthandler *excepthandler_ty;
typedef struct _withitem *withitem_ty;

// ---------------------------------------------------------------------------
// Sequences -- pre-3.9 untyped layout. The transcoder walks ->size / ->elements
// directly in ~70 places, so the layout matters, not just the accessors.
// ---------------------------------------------------------------------------

typedef struct
{
    Py_ssize_t size;
    void *elements[1];
} asdl_seq;

typedef struct
{
    Py_ssize_t size;
    int elements[1];
} asdl_int_seq;

#define asdl_seq_GET(S, I) ((S)->elements[(I)])
#define asdl_seq_SET(S, I, V) ((S)->elements[(I)] = (V))
#define asdl_seq_LEN(S) ((S) == NULL ? 0 : (S)->size)

// ---------------------------------------------------------------------------
// Enumerations
// ---------------------------------------------------------------------------

enum _mod_kind
{
    Module_kind = 1,
    Interactive_kind = 2,
    Expression_kind = 3,
    Suite_kind = 4,
    FunctionType_kind = 5
};

enum _stmt_kind
{
    FunctionDef_kind = 1,
    AsyncFunctionDef_kind = 2,
    ClassDef_kind = 3,
    Return_kind = 4,
    Delete_kind = 5,
    Assign_kind = 6,
    AugAssign_kind = 7,
    AnnAssign_kind = 8,
    For_kind = 9,
    AsyncFor_kind = 10,
    While_kind = 11,
    If_kind = 12,
    With_kind = 13,
    AsyncWith_kind = 14,
    Raise_kind = 15,
    Try_kind = 16,
    Assert_kind = 17,
    Import_kind = 18,
    ImportFrom_kind = 19,
    Global_kind = 20,
    Nonlocal_kind = 21,
    Expr_kind = 22,
    Pass_kind = 23,
    Break_kind = 24,
    Continue_kind = 25
};

enum _expr_kind
{
    BoolOp_kind = 1,
    BinOp_kind = 2,
    UnaryOp_kind = 3,
    Lambda_kind = 4,
    IfExp_kind = 5,
    Dict_kind = 6,
    Set_kind = 7,
    ListComp_kind = 8,
    SetComp_kind = 9,
    DictComp_kind = 10,
    GeneratorExp_kind = 11,
    Await_kind = 12,
    Yield_kind = 13,
    YieldFrom_kind = 14,
    Compare_kind = 15,
    Call_kind = 16,
    Num_kind = 17,
    Str_kind = 18,
    FormattedValue_kind = 19,
    JoinedStr_kind = 20,
    Bytes_kind = 21,
    NameConstant_kind = 22,
    Ellipsis_kind = 23,
    Constant_kind = 24,
    Attribute_kind = 25,
    Subscript_kind = 26,
    Starred_kind = 27,
    Name_kind = 28,
    List_kind = 29,
    Tuple_kind = 30
};

enum _expr_context
{
    Load = 1,
    Store = 2,
    Del = 3,
    AugLoad = 4,
    AugStore = 5,
    Param = 6
};

enum _slice_kind
{
    Slice_kind = 1,
    ExtSlice_kind = 2,
    Index_kind = 3
};

enum _boolop
{
    And = 1,
    Or = 2
};

enum _operator
{
    Add = 1,
    Sub = 2,
    Mult = 3,
    MatMult = 4,
    Div = 5,
    Mod = 6,
    Pow = 7,
    LShift = 8,
    RShift = 9,
    BitOr = 10,
    BitXor = 11,
    BitAnd = 12,
    FloorDiv = 13
};

enum _unaryop
{
    Invert = 1,
    Not = 2,
    UAdd = 3,
    USub = 4
};

enum _cmpop
{
    Eq = 1,
    NotEq = 2,
    Lt = 3,
    LtE = 4,
    Gt = 5,
    GtE = 6,
    Is = 7,
    IsNot = 8,
    In = 9,
    NotIn = 10
};

typedef enum _expr_context expr_context_ty;
typedef enum _boolop boolop_ty;
typedef enum _operator operator_ty;
typedef enum _unaryop unaryop_ty;
typedef enum _cmpop cmpop_ty;

// ---------------------------------------------------------------------------
// Nodes
// ---------------------------------------------------------------------------

struct _mod
{
    enum _mod_kind kind;
    union {
        struct
        {
            asdl_seq *body;
        } Module;

        struct
        {
            asdl_seq *body;
        } Interactive;

        struct
        {
            expr_ty body;
        } Expression;

        struct
        {
            asdl_seq *body;
        } Suite;
    } v;
};

struct _stmt
{
    enum _stmt_kind kind;
    union {
        struct
        {
            identifier name;
            arguments_ty args;
            asdl_seq *body;
            asdl_seq *decorator_list;
            expr_ty returns;
        } FunctionDef;

        struct
        {
            identifier name;
            arguments_ty args;
            asdl_seq *body;
            asdl_seq *decorator_list;
            expr_ty returns;
        } AsyncFunctionDef;

        struct
        {
            identifier name;
            asdl_seq *bases;
            asdl_seq *keywords;
            asdl_seq *body;
            asdl_seq *decorator_list;
        } ClassDef;

        struct
        {
            expr_ty value;
        } Return;

        struct
        {
            asdl_seq *targets;
        } Delete;

        struct
        {
            asdl_seq *targets;
            expr_ty value;
        } Assign;

        struct
        {
            expr_ty target;
            operator_ty op;
            expr_ty value;
        } AugAssign;

        struct
        {
            expr_ty target;
            expr_ty annotation;
            expr_ty value;
            int simple;
        } AnnAssign;

        struct
        {
            expr_ty target;
            expr_ty iter;
            asdl_seq *body;
            asdl_seq *orelse;
        } For;

        struct
        {
            expr_ty target;
            expr_ty iter;
            asdl_seq *body;
            asdl_seq *orelse;
        } AsyncFor;

        struct
        {
            expr_ty test;
            asdl_seq *body;
            asdl_seq *orelse;
        } While;

        struct
        {
            expr_ty test;
            asdl_seq *body;
            asdl_seq *orelse;
        } If;

        struct
        {
            asdl_seq *items;
            asdl_seq *body;
        } With;

        struct
        {
            asdl_seq *items;
            asdl_seq *body;
        } AsyncWith;

        struct
        {
            expr_ty exc;
            expr_ty cause;
        } Raise;

        struct
        {
            asdl_seq *body;
            asdl_seq *handlers;
            asdl_seq *orelse;
            asdl_seq *finalbody;
        } Try;

        struct
        {
            expr_ty test;
            expr_ty msg;
        } Assert;

        struct
        {
            asdl_seq *names;
        } Import;

        struct
        {
            identifier module;
            asdl_seq *names;
            int level;
        } ImportFrom;

        struct
        {
            asdl_seq *names;
        } Global;

        struct
        {
            asdl_seq *names;
        } Nonlocal;

        struct
        {
            expr_ty value;
        } Expr;
    } v;

    int lineno;
    int col_offset;
    int end_lineno;
    int end_col_offset;
};

struct _expr
{
    enum _expr_kind kind;
    union {
        struct
        {
            boolop_ty op;
            asdl_seq *values;
        } BoolOp;

        struct
        {
            expr_ty left;
            operator_ty op;
            expr_ty right;
        } BinOp;

        struct
        {
            unaryop_ty op;
            expr_ty operand;
        } UnaryOp;

        struct
        {
            arguments_ty args;
            expr_ty body;
        } Lambda;

        struct
        {
            expr_ty test;
            expr_ty body;
            expr_ty orelse;
        } IfExp;

        struct
        {
            asdl_seq *keys;
            asdl_seq *values;
        } Dict;

        struct
        {
            asdl_seq *elts;
        } Set;

        struct
        {
            expr_ty elt;
            asdl_seq *generators;
        } ListComp;

        struct
        {
            expr_ty elt;
            asdl_seq *generators;
        } SetComp;

        struct
        {
            expr_ty key;
            expr_ty value;
            asdl_seq *generators;
        } DictComp;

        struct
        {
            expr_ty elt;
            asdl_seq *generators;
        } GeneratorExp;

        struct
        {
            expr_ty value;
        } Await;

        struct
        {
            expr_ty value;
        } Yield;

        struct
        {
            expr_ty value;
        } YieldFrom;

        struct
        {
            expr_ty left;
            asdl_int_seq *ops;
            asdl_seq *comparators;
        } Compare;

        struct
        {
            expr_ty func;
            asdl_seq *args;
            asdl_seq *keywords;
        } Call;

        struct
        {
            object n;
        } Num;

        struct
        {
            string s;
            string kind;
        } Str;

        struct
        {
            expr_ty value;
            int conversion;
            expr_ty format_spec;
        } FormattedValue;

        struct
        {
            asdl_seq *values;
        } JoinedStr;

        struct
        {
            bytes s;
        } Bytes;

        struct
        {
            singleton value;
        } NameConstant;

        struct
        {
            constant value;
            string kind;
        } Constant;

        struct
        {
            expr_ty value;
            identifier attr;
            expr_context_ty ctx;
        } Attribute;

        struct
        {
            expr_ty value;
            slice_ty slice;
            expr_context_ty ctx;
        } Subscript;

        struct
        {
            expr_ty value;
            expr_context_ty ctx;
        } Starred;

        struct
        {
            identifier id;
            expr_context_ty ctx;
        } Name;

        struct
        {
            asdl_seq *elts;
            expr_context_ty ctx;
        } List;

        struct
        {
            asdl_seq *elts;
            expr_context_ty ctx;
        } Tuple;
    } v;

    int lineno;
    int col_offset;
    int end_lineno;
    int end_col_offset;
};

struct _slice
{
    enum _slice_kind kind;
    union {
        struct
        {
            expr_ty lower;
            expr_ty upper;
            expr_ty step;
        } Slice;

        struct
        {
            asdl_seq *dims;
        } ExtSlice;

        struct
        {
            expr_ty value;
        } Index;
    } v;
};

struct _comprehension
{
    expr_ty target;
    expr_ty iter;
    asdl_seq *ifs;
    int is_async;
};

struct _excepthandler
{
    expr_ty type;
    identifier name;
    asdl_seq *body;
    int lineno;
    int col_offset;
};

struct _arguments
{
    asdl_seq *args;
    arg_ty vararg;
    asdl_seq *kwonlyargs;
    asdl_seq *kw_defaults;
    arg_ty kwarg;
    asdl_seq *defaults;
};

struct _arg
{
    identifier arg;
    expr_ty annotation;
    int lineno;
    int col_offset;
    int end_lineno;
    int end_col_offset;
};

struct _keyword
{
    identifier arg;
    expr_ty value;
};

struct _alias
{
    identifier name;
    identifier asname;
};

struct _withitem
{
    expr_ty context_expr;
    expr_ty optional_vars;
};

// ---------------------------------------------------------------------------
// Arena
//
// Stands in for CPython's PyArena, which went private in 3.10. Same contract:
// every node and every PyObject payload handed out lives until HybArena_Free,
// so the transcoder never owns a reference.
//
// Directive: do not name this PyArena. CPython's pyarena.h is still a public
// header through 3.9 and typedefs that name to its own struct, so borrowing
// it made the extension fail to compile on 3.8 and 3.9 for no gain.
// ---------------------------------------------------------------------------

struct HybArena;

HybArena *HybArena_New(void);
void HybArena_Free(HybArena *arena);
void *HybArena_Malloc(HybArena *arena, size_t size);

// Keeps a reference alive for the arena's lifetime; returns 0 on success,
// mirroring CPython's PyArena_AddPyObject.
int HybArena_AddPyObject(HybArena *arena, PyObject *obj);

// ---------------------------------------------------------------------------
// Entry point
//
// Replaces PyParser_ASTFromString: the parse now happens in Python (ast.parse),
// and we receive the tree as JSON. Throws std::runtime_error with the offending
// node kind when the document steps outside the schema.
// ---------------------------------------------------------------------------

mod_ty HybAst_FromJSON(HybArena *arena, const char *jsontext);

// Convenience path used by the transcoder: hands the source text to the Python
// side (hybridizer_ast.dump_source), which parses it with ast.parse and returns
// the JSON this reader consumes. Keeps the old call shape, so the three
// GetFunctionStatementFromSource call sites did not have to change.
mod_ty HybAst_ParseSource(HybArena *arena, const char *sourcecode);
