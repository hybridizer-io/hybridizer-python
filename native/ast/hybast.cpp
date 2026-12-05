// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
//
// hybast.cpp -- arena + JSON reader for the node model declared in hybast.h.
//
// The JSON is produced by astexport.py, which runs on the Python side against
// whatever CPython is hosting us. All version drift is absorbed there; this
// reader only ever sees the stable 3.7-shaped schema.
//
// Constraint: payloads must be real PyObject* (identifiers, numbers, strings),
// because the transcoder reads them with the public PyUnicode_* / PyLong_*
// API in ~40 places. The arena owns those references.

#include "ast/hybast.h"
#include "nlohmann/json.hpp"

#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;

// ---------------------------------------------------------------------------
// Arena
// ---------------------------------------------------------------------------

struct HybArena
{
    std::vector<void *> blocks;
    std::vector<PyObject *> objects;

    ~HybArena()
    {
        for (size_t i = 0; i < blocks.size(); ++i)
            ::free(blocks[i]);
        for (size_t i = 0; i < objects.size(); ++i)
            Py_XDECREF(objects[i]);
    }
};

HybArena *HybArena_New(void)
{
    return new (std::nothrow) HybArena();
}

void HybArena_Free(HybArena *arena)
{
    delete arena;
}

void *HybArena_Malloc(HybArena *arena, size_t size)
{
    if (arena == nullptr)
        return nullptr;
    void *p = ::calloc(1, size);
    if (p == nullptr)
        throw std::bad_alloc();
    arena->blocks.push_back(p);
    return p;
}

int HybArena_AddPyObject(HybArena *arena, PyObject *obj)
{
    if (arena == nullptr)
        return -1;
    arena->objects.push_back(obj);
    return 0;
}

// ---------------------------------------------------------------------------
// Reader
// ---------------------------------------------------------------------------

namespace
{

[[noreturn]] void Fail(const std::string &what)
{
    throw std::runtime_error("hybast: " + what);
}

const char *KindOf(const json &node)
{
    auto it = node.find("_kind");
    if (it == node.end() || !it->is_string())
        Fail("node without a string \"_kind\"");
    return it->get_ptr<const json::string_t *>()->c_str();
}

bool IsNull(const json &node, const char *key)
{
    auto it = node.find(key);
    return it == node.end() || it->is_null();
}

int IntField(const json &node, const char *key, int fallback = 0)
{
    auto it = node.find(key);
    if (it == node.end() || it->is_null())
        return fallback;
    return it->get<int>();
}

class Reader
{
  public:
    explicit Reader(HybArena *arena) : _arena(arena) {}

    mod_ty Module(const json &node);

  private:
    HybArena *_arena;

    template <typename T> T *Alloc()
    {
        return static_cast<T *>(HybArena_Malloc(_arena, sizeof(T)));
    }

    // Keeps the reference in the arena and hands back a borrowed pointer, which
    // is what every v.<Kind>.<field> payload in the transcoder expects.
    PyObject *Own(PyObject *o)
    {
        if (o == nullptr)
            Fail("could not build a Python payload object");
        HybArena_AddPyObject(_arena, o);
        return o;
    }

    identifier Ident(const json &node, const char *key)
    {
        if (IsNull(node, key))
            return nullptr;
        const std::string s = node.at(key).get<std::string>();
        return Own(PyUnicode_FromStringAndSize(s.data(), (Py_ssize_t)s.size()));
    }

    // Tagged constant: {"_t": "int"|"float"|"complex"|"str"|"bytes"|"bool"
    //                         |"none"|"ellipsis", ...}
    PyObject *Constant(const json &node, const char *key);

    asdl_seq *Seq(const json &node, const char *key, void *(Reader::*build)(const json &));
    asdl_int_seq *CmpOpSeq(const json &node, const char *key);

    expr_ty Expr(const json &node);
    expr_ty ExprOrNull(const json &node, const char *key)
    {
        return IsNull(node, key) ? nullptr : Expr(node.at(key));
    }
    stmt_ty Stmt(const json &node);
    slice_ty Slice(const json &node);
    arguments_ty Arguments(const json &node, const char *key);
    arg_ty Arg(const json &node);
    arg_ty ArgOrNull(const json &node, const char *key)
    {
        return IsNull(node, key) ? nullptr : Arg(node.at(key));
    }
    keyword_ty Keyword(const json &node);
    comprehension_ty Comprehension(const json &node);
    excepthandler_ty ExceptHandler(const json &node);
    alias_ty Alias(const json &node);
    withitem_ty WithItem(const json &node);

    // Trampolines, so Seq() can stay generic over node builders.
    void *BuildExpr(const json &n) { return Expr(n); }
    void *BuildStmt(const json &n) { return Stmt(n); }
    void *BuildSlice(const json &n) { return Slice(n); }
    void *BuildKeyword(const json &n) { return Keyword(n); }
    void *BuildArg(const json &n) { return Arg(n); }
    void *BuildComprehension(const json &n) { return Comprehension(n); }
    void *BuildExceptHandler(const json &n) { return ExceptHandler(n); }
    void *BuildAlias(const json &n) { return Alias(n); }
    void *BuildWithItem(const json &n) { return WithItem(n); }
    void *BuildIdentifier(const json &n)
    {
        const std::string s = n.get<std::string>();
        return Own(PyUnicode_FromStringAndSize(s.data(), (Py_ssize_t)s.size()));
    }

    expr_context_ty Ctx(const json &node, const char *key);
    boolop_ty BoolOp(const json &node, const char *key);
    operator_ty Operator(const json &node, const char *key);
    unaryop_ty UnaryOp(const json &node, const char *key);
    cmpop_ty CmpOp(const std::string &name);

    void Position(const json &node, int &lineno, int &col, int &endline, int &endcol)
    {
        lineno = IntField(node, "lineno");
        col = IntField(node, "col_offset");
        endline = IntField(node, "end_lineno", lineno);
        endcol = IntField(node, "end_col_offset", col);
    }
};

// A float payload: a JSON number, or one of the three strings the exporter
// writes for what JSON has no number for. See _float in hybridizer_ast.py.
static double FloatPayload(const json &v)
{
    if (!v.is_string())
        return v.get<double>();
    const std::string s = v.get<std::string>();
    if (s == "inf")
        return std::numeric_limits<double>::infinity();
    if (s == "-inf")
        return -std::numeric_limits<double>::infinity();
    if (s == "nan")
        return std::numeric_limits<double>::quiet_NaN();
    Fail("float payload is neither a number nor inf, -inf or nan");
}

PyObject *Reader::Constant(const json &node, const char *key)
{
    if (IsNull(node, key))
        return Own(Py_BuildValue(""));  // a fresh reference to None

    const json &v = node.at(key);
    if (!v.is_object())
        Fail("constant payload is not a tagged object");

    const std::string t = v.at("_t").get<std::string>();

    if (t == "none")
        return Own(Py_BuildValue(""));
    if (t == "ellipsis")
    {
        Py_INCREF(Py_Ellipsis);
        return Own(Py_Ellipsis);
    }
    if (t == "bool")
    {
        PyObject *b = v.at("v").get<bool>() ? Py_True : Py_False;
        Py_INCREF(b);
        return Own(b);
    }
    if (t == "int")
    {
        // Carried as a decimal string so arbitrary-precision literals survive
        // the JSON round trip intact.
        const std::string s = v.at("v").get<std::string>();
        return Own(PyLong_FromString(s.c_str(), nullptr, 10));
    }
    if (t == "float")
        return Own(PyFloat_FromDouble(FloatPayload(v.at("v"))));
    if (t == "complex")
        return Own(PyComplex_FromDoubles(FloatPayload(v.at("re")), FloatPayload(v.at("im"))));
    if (t == "str")
    {
        const std::string s = v.at("v").get<std::string>();
        return Own(PyUnicode_FromStringAndSize(s.data(), (Py_ssize_t)s.size()));
    }
    if (t == "bytes")
    {
        // Latin-1 encoded on the Python side: one JSON code point per byte.
        const std::string s = v.at("v").get<std::string>();
        std::string raw;
        raw.reserve(s.size());
        for (size_t i = 0; i < s.size();)
        {
            unsigned char c = (unsigned char)s[i];
            if (c < 0x80) { raw.push_back((char)c); i += 1; }
            else if ((c & 0xE0) == 0xC0 && i + 1 < s.size())
            {
                raw.push_back((char)(((c & 0x1F) << 6) | ((unsigned char)s[i + 1] & 0x3F)));
                i += 2;
            }
            else
                Fail("bytes payload is not latin-1 representable");
        }
        return Own(PyBytes_FromStringAndSize(raw.data(), (Py_ssize_t)raw.size()));
    }

    Fail("unsupported constant tag \"" + t + "\"");
}

asdl_seq *Reader::Seq(const json &node, const char *key, void *(Reader::*build)(const json &))
{
    const json *arr = nullptr;
    auto it = node.find(key);
    if (it != node.end() && it->is_array())
        arr = &*it;

    const size_t n = (arr == nullptr) ? 0 : arr->size();

    // asdl_seq carries elements[1] inline, so one slot is already accounted for.
    const size_t bytes = sizeof(asdl_seq) + (n > 0 ? (n - 1) * sizeof(void *) : 0);
    asdl_seq *seq = static_cast<asdl_seq *>(HybArena_Malloc(_arena, bytes));
    seq->size = (Py_ssize_t)n;
    for (size_t i = 0; i < n; ++i)
        seq->elements[i] = (this->*build)((*arr)[i]);
    return seq;
}

asdl_int_seq *Reader::CmpOpSeq(const json &node, const char *key)
{
    const json *arr = nullptr;
    auto it = node.find(key);
    if (it != node.end() && it->is_array())
        arr = &*it;

    const size_t n = (arr == nullptr) ? 0 : arr->size();
    const size_t bytes = sizeof(asdl_int_seq) + (n > 0 ? (n - 1) * sizeof(int) : 0);
    asdl_int_seq *seq = static_cast<asdl_int_seq *>(HybArena_Malloc(_arena, bytes));
    seq->size = (Py_ssize_t)n;
    for (size_t i = 0; i < n; ++i)
        seq->elements[i] = (int)CmpOp((*arr)[i].get<std::string>());
    return seq;
}

expr_context_ty Reader::Ctx(const json &node, const char *key)
{
    if (IsNull(node, key))
        return Load;
    const std::string s = node.at(key).get<std::string>();
    if (s == "Load") return Load;
    if (s == "Store") return Store;
    if (s == "Del") return Del;
    if (s == "AugLoad") return AugLoad;
    if (s == "AugStore") return AugStore;
    if (s == "Param") return Param;
    Fail("unknown expression context \"" + s + "\"");
}

boolop_ty Reader::BoolOp(const json &node, const char *key)
{
    const std::string s = node.at(key).get<std::string>();
    if (s == "And") return And;
    if (s == "Or") return Or;
    Fail("unknown boolean operator \"" + s + "\"");
}

operator_ty Reader::Operator(const json &node, const char *key)
{
    const std::string s = node.at(key).get<std::string>();
    if (s == "Add") return Add;
    if (s == "Sub") return Sub;
    if (s == "Mult") return Mult;
    if (s == "MatMult") return MatMult;
    if (s == "Div") return Div;
    if (s == "Mod") return Mod;
    if (s == "Pow") return Pow;
    if (s == "LShift") return LShift;
    if (s == "RShift") return RShift;
    if (s == "BitOr") return BitOr;
    if (s == "BitXor") return BitXor;
    if (s == "BitAnd") return BitAnd;
    if (s == "FloorDiv") return FloorDiv;
    Fail("unknown binary operator \"" + s + "\"");
}

unaryop_ty Reader::UnaryOp(const json &node, const char *key)
{
    const std::string s = node.at(key).get<std::string>();
    if (s == "Invert") return Invert;
    if (s == "Not") return Not;
    if (s == "UAdd") return UAdd;
    if (s == "USub") return USub;
    Fail("unknown unary operator \"" + s + "\"");
}

cmpop_ty Reader::CmpOp(const std::string &s)
{
    if (s == "Eq") return Eq;
    if (s == "NotEq") return NotEq;
    if (s == "Lt") return Lt;
    if (s == "LtE") return LtE;
    if (s == "Gt") return Gt;
    if (s == "GtE") return GtE;
    if (s == "Is") return Is;
    if (s == "IsNot") return IsNot;
    if (s == "In") return In;
    if (s == "NotIn") return NotIn;
    Fail("unknown comparison operator \"" + s + "\"");
}

arg_ty Reader::Arg(const json &node)
{
    arg_ty a = Alloc<_arg>();
    a->arg = Ident(node, "arg");
    a->annotation = ExprOrNull(node, "annotation");
    Position(node, a->lineno, a->col_offset, a->end_lineno, a->end_col_offset);
    return a;
}

arguments_ty Reader::Arguments(const json &node, const char *key)
{
    arguments_ty a = Alloc<_arguments>();
    if (IsNull(node, key))
    {
        // An empty-but-present arguments node keeps the transcoder's
        // args->args->size walks from dereferencing null.
        a->args = Seq(json::object(), "args", &Reader::BuildArg);
        a->kwonlyargs = Seq(json::object(), "kwonlyargs", &Reader::BuildArg);
        a->kw_defaults = Seq(json::object(), "kw_defaults", &Reader::BuildExpr);
        a->defaults = Seq(json::object(), "defaults", &Reader::BuildExpr);
        a->vararg = nullptr;
        a->kwarg = nullptr;
        return a;
    }

    const json &n = node.at(key);
    a->args = Seq(n, "args", &Reader::BuildArg);
    a->vararg = ArgOrNull(n, "vararg");
    a->kwonlyargs = Seq(n, "kwonlyargs", &Reader::BuildArg);
    a->kw_defaults = Seq(n, "kw_defaults", &Reader::BuildExpr);
    a->kwarg = ArgOrNull(n, "kwarg");
    a->defaults = Seq(n, "defaults", &Reader::BuildExpr);
    return a;
}

keyword_ty Reader::Keyword(const json &node)
{
    keyword_ty k = Alloc<_keyword>();
    k->arg = Ident(node, "arg");
    k->value = ExprOrNull(node, "value");
    return k;
}

comprehension_ty Reader::Comprehension(const json &node)
{
    comprehension_ty c = Alloc<_comprehension>();
    c->target = ExprOrNull(node, "target");
    c->iter = ExprOrNull(node, "iter");
    c->ifs = Seq(node, "ifs", &Reader::BuildExpr);
    c->is_async = IntField(node, "is_async");
    return c;
}

excepthandler_ty Reader::ExceptHandler(const json &node)
{
    excepthandler_ty h = Alloc<_excepthandler>();
    h->type = ExprOrNull(node, "type");
    h->name = Ident(node, "name");
    h->body = Seq(node, "body", &Reader::BuildStmt);
    h->lineno = IntField(node, "lineno");
    h->col_offset = IntField(node, "col_offset");
    return h;
}

alias_ty Reader::Alias(const json &node)
{
    alias_ty a = Alloc<_alias>();
    a->name = Ident(node, "name");
    a->asname = Ident(node, "asname");
    return a;
}

withitem_ty Reader::WithItem(const json &node)
{
    withitem_ty w = Alloc<_withitem>();
    w->context_expr = ExprOrNull(node, "context_expr");
    w->optional_vars = ExprOrNull(node, "optional_vars");
    return w;
}

slice_ty Reader::Slice(const json &node)
{
    slice_ty s = Alloc<_slice>();
    const std::string k = KindOf(node);

    if (k == "Slice")
    {
        s->kind = Slice_kind;
        s->v.Slice.lower = ExprOrNull(node, "lower");
        s->v.Slice.upper = ExprOrNull(node, "upper");
        s->v.Slice.step = ExprOrNull(node, "step");
    }
    else if (k == "ExtSlice")
    {
        s->kind = ExtSlice_kind;
        s->v.ExtSlice.dims = Seq(node, "dims", &Reader::BuildSlice);
    }
    else if (k == "Index")
    {
        s->kind = Index_kind;
        s->v.Index.value = ExprOrNull(node, "value");
    }
    else
        Fail("unknown slice kind \"" + k + "\"");

    return s;
}

expr_ty Reader::Expr(const json &node)
{
    expr_ty e = Alloc<_expr>();
    Position(node, e->lineno, e->col_offset, e->end_lineno, e->end_col_offset);
    const std::string k = KindOf(node);

    if (k == "BoolOp")
    {
        e->kind = BoolOp_kind;
        e->v.BoolOp.op = BoolOp(node, "op");
        e->v.BoolOp.values = Seq(node, "values", &Reader::BuildExpr);
    }
    else if (k == "BinOp")
    {
        e->kind = BinOp_kind;
        e->v.BinOp.left = ExprOrNull(node, "left");
        e->v.BinOp.op = Operator(node, "op");
        e->v.BinOp.right = ExprOrNull(node, "right");
    }
    else if (k == "UnaryOp")
    {
        e->kind = UnaryOp_kind;
        e->v.UnaryOp.op = UnaryOp(node, "op");
        e->v.UnaryOp.operand = ExprOrNull(node, "operand");
    }
    else if (k == "Lambda")
    {
        e->kind = Lambda_kind;
        e->v.Lambda.args = Arguments(node, "args");
        e->v.Lambda.body = ExprOrNull(node, "body");
    }
    else if (k == "IfExp")
    {
        e->kind = IfExp_kind;
        e->v.IfExp.test = ExprOrNull(node, "test");
        e->v.IfExp.body = ExprOrNull(node, "body");
        e->v.IfExp.orelse = ExprOrNull(node, "orelse");
    }
    else if (k == "Dict")
    {
        e->kind = Dict_kind;
        e->v.Dict.keys = Seq(node, "keys", &Reader::BuildExpr);
        e->v.Dict.values = Seq(node, "values", &Reader::BuildExpr);
    }
    else if (k == "Set")
    {
        e->kind = Set_kind;
        e->v.Set.elts = Seq(node, "elts", &Reader::BuildExpr);
    }
    else if (k == "ListComp")
    {
        e->kind = ListComp_kind;
        e->v.ListComp.elt = ExprOrNull(node, "elt");
        e->v.ListComp.generators = Seq(node, "generators", &Reader::BuildComprehension);
    }
    else if (k == "SetComp")
    {
        e->kind = SetComp_kind;
        e->v.SetComp.elt = ExprOrNull(node, "elt");
        e->v.SetComp.generators = Seq(node, "generators", &Reader::BuildComprehension);
    }
    else if (k == "DictComp")
    {
        e->kind = DictComp_kind;
        e->v.DictComp.key = ExprOrNull(node, "key");
        e->v.DictComp.value = ExprOrNull(node, "value");
        e->v.DictComp.generators = Seq(node, "generators", &Reader::BuildComprehension);
    }
    else if (k == "GeneratorExp")
    {
        e->kind = GeneratorExp_kind;
        e->v.GeneratorExp.elt = ExprOrNull(node, "elt");
        e->v.GeneratorExp.generators = Seq(node, "generators", &Reader::BuildComprehension);
    }
    else if (k == "Await")
    {
        e->kind = Await_kind;
        e->v.Await.value = ExprOrNull(node, "value");
    }
    else if (k == "Yield")
    {
        e->kind = Yield_kind;
        e->v.Yield.value = ExprOrNull(node, "value");
    }
    else if (k == "YieldFrom")
    {
        e->kind = YieldFrom_kind;
        e->v.YieldFrom.value = ExprOrNull(node, "value");
    }
    else if (k == "Compare")
    {
        e->kind = Compare_kind;
        e->v.Compare.left = ExprOrNull(node, "left");
        e->v.Compare.ops = CmpOpSeq(node, "ops");
        e->v.Compare.comparators = Seq(node, "comparators", &Reader::BuildExpr);
    }
    else if (k == "Call")
    {
        e->kind = Call_kind;
        e->v.Call.func = ExprOrNull(node, "func");
        e->v.Call.args = Seq(node, "args", &Reader::BuildExpr);
        e->v.Call.keywords = Seq(node, "keywords", &Reader::BuildKeyword);
    }
    else if (k == "Num")
    {
        e->kind = Num_kind;
        e->v.Num.n = Constant(node, "n");
    }
    else if (k == "Str")
    {
        e->kind = Str_kind;
        e->v.Str.s = Constant(node, "s");
        e->v.Str.kind = nullptr;
    }
    else if (k == "FormattedValue")
    {
        e->kind = FormattedValue_kind;
        e->v.FormattedValue.value = ExprOrNull(node, "value");
        e->v.FormattedValue.conversion = IntField(node, "conversion", -1);
        e->v.FormattedValue.format_spec = ExprOrNull(node, "format_spec");
    }
    else if (k == "JoinedStr")
    {
        e->kind = JoinedStr_kind;
        e->v.JoinedStr.values = Seq(node, "values", &Reader::BuildExpr);
    }
    else if (k == "Bytes")
    {
        e->kind = Bytes_kind;
        e->v.Bytes.s = Constant(node, "s");
    }
    else if (k == "NameConstant")
    {
        e->kind = NameConstant_kind;
        e->v.NameConstant.value = Constant(node, "value");
    }
    else if (k == "Ellipsis")
    {
        e->kind = Ellipsis_kind;
    }
    else if (k == "Constant")
    {
        e->kind = Constant_kind;
        e->v.Constant.value = Constant(node, "value");
        e->v.Constant.kind = nullptr;
    }
    else if (k == "Attribute")
    {
        e->kind = Attribute_kind;
        e->v.Attribute.value = ExprOrNull(node, "value");
        e->v.Attribute.attr = Ident(node, "attr");
        e->v.Attribute.ctx = Ctx(node, "ctx");
    }
    else if (k == "Subscript")
    {
        e->kind = Subscript_kind;
        e->v.Subscript.value = ExprOrNull(node, "value");
        e->v.Subscript.slice = IsNull(node, "slice") ? nullptr : Slice(node.at("slice"));
        e->v.Subscript.ctx = Ctx(node, "ctx");
    }
    else if (k == "Starred")
    {
        e->kind = Starred_kind;
        e->v.Starred.value = ExprOrNull(node, "value");
        e->v.Starred.ctx = Ctx(node, "ctx");
    }
    else if (k == "Name")
    {
        e->kind = Name_kind;
        e->v.Name.id = Ident(node, "id");
        e->v.Name.ctx = Ctx(node, "ctx");
    }
    else if (k == "List")
    {
        e->kind = List_kind;
        e->v.List.elts = Seq(node, "elts", &Reader::BuildExpr);
        e->v.List.ctx = Ctx(node, "ctx");
    }
    else if (k == "Tuple")
    {
        e->kind = Tuple_kind;
        e->v.Tuple.elts = Seq(node, "elts", &Reader::BuildExpr);
        e->v.Tuple.ctx = Ctx(node, "ctx");
    }
    else
        Fail("unsupported expression kind \"" + k + "\"");

    return e;
}

stmt_ty Reader::Stmt(const json &node)
{
    stmt_ty s = Alloc<_stmt>();
    Position(node, s->lineno, s->col_offset, s->end_lineno, s->end_col_offset);
    const std::string k = KindOf(node);

    if (k == "FunctionDef" || k == "AsyncFunctionDef")
    {
        // The two payloads are layout-identical but are distinct anonymous
        // struct types, so they cannot share an assignment path.
        identifier name = Ident(node, "name");
        arguments_ty args = Arguments(node, "args");
        asdl_seq *body = Seq(node, "body", &Reader::BuildStmt);
        asdl_seq *decorators = Seq(node, "decorator_list", &Reader::BuildExpr);
        expr_ty returns = ExprOrNull(node, "returns");

        if (k == "AsyncFunctionDef")
        {
            s->kind = AsyncFunctionDef_kind;
            s->v.AsyncFunctionDef.name = name;
            s->v.AsyncFunctionDef.args = args;
            s->v.AsyncFunctionDef.body = body;
            s->v.AsyncFunctionDef.decorator_list = decorators;
            s->v.AsyncFunctionDef.returns = returns;
        }
        else
        {
            s->kind = FunctionDef_kind;
            s->v.FunctionDef.name = name;
            s->v.FunctionDef.args = args;
            s->v.FunctionDef.body = body;
            s->v.FunctionDef.decorator_list = decorators;
            s->v.FunctionDef.returns = returns;
        }
    }
    else if (k == "ClassDef")
    {
        s->kind = ClassDef_kind;
        s->v.ClassDef.name = Ident(node, "name");
        s->v.ClassDef.bases = Seq(node, "bases", &Reader::BuildExpr);
        s->v.ClassDef.keywords = Seq(node, "keywords", &Reader::BuildKeyword);
        s->v.ClassDef.body = Seq(node, "body", &Reader::BuildStmt);
        s->v.ClassDef.decorator_list = Seq(node, "decorator_list", &Reader::BuildExpr);
    }
    else if (k == "Return")
    {
        s->kind = Return_kind;
        s->v.Return.value = ExprOrNull(node, "value");
    }
    else if (k == "Delete")
    {
        s->kind = Delete_kind;
        s->v.Delete.targets = Seq(node, "targets", &Reader::BuildExpr);
    }
    else if (k == "Assign")
    {
        s->kind = Assign_kind;
        s->v.Assign.targets = Seq(node, "targets", &Reader::BuildExpr);
        s->v.Assign.value = ExprOrNull(node, "value");
    }
    else if (k == "AugAssign")
    {
        s->kind = AugAssign_kind;
        s->v.AugAssign.target = ExprOrNull(node, "target");
        s->v.AugAssign.op = Operator(node, "op");
        s->v.AugAssign.value = ExprOrNull(node, "value");
    }
    else if (k == "AnnAssign")
    {
        s->kind = AnnAssign_kind;
        s->v.AnnAssign.target = ExprOrNull(node, "target");
        s->v.AnnAssign.annotation = ExprOrNull(node, "annotation");
        s->v.AnnAssign.value = ExprOrNull(node, "value");
        s->v.AnnAssign.simple = IntField(node, "simple", 1);
    }
    else if (k == "For" || k == "AsyncFor")
    {
        expr_ty target = ExprOrNull(node, "target");
        expr_ty iter = ExprOrNull(node, "iter");
        asdl_seq *body = Seq(node, "body", &Reader::BuildStmt);
        asdl_seq *orelse = Seq(node, "orelse", &Reader::BuildStmt);

        if (k == "AsyncFor")
        {
            s->kind = AsyncFor_kind;
            s->v.AsyncFor.target = target;
            s->v.AsyncFor.iter = iter;
            s->v.AsyncFor.body = body;
            s->v.AsyncFor.orelse = orelse;
        }
        else
        {
            s->kind = For_kind;
            s->v.For.target = target;
            s->v.For.iter = iter;
            s->v.For.body = body;
            s->v.For.orelse = orelse;
        }
    }
    else if (k == "While")
    {
        s->kind = While_kind;
        s->v.While.test = ExprOrNull(node, "test");
        s->v.While.body = Seq(node, "body", &Reader::BuildStmt);
        s->v.While.orelse = Seq(node, "orelse", &Reader::BuildStmt);
    }
    else if (k == "If")
    {
        s->kind = If_kind;
        s->v.If.test = ExprOrNull(node, "test");
        s->v.If.body = Seq(node, "body", &Reader::BuildStmt);
        s->v.If.orelse = Seq(node, "orelse", &Reader::BuildStmt);
    }
    else if (k == "With" || k == "AsyncWith")
    {
        asdl_seq *items = Seq(node, "items", &Reader::BuildWithItem);
        asdl_seq *body = Seq(node, "body", &Reader::BuildStmt);

        if (k == "AsyncWith")
        {
            s->kind = AsyncWith_kind;
            s->v.AsyncWith.items = items;
            s->v.AsyncWith.body = body;
        }
        else
        {
            s->kind = With_kind;
            s->v.With.items = items;
            s->v.With.body = body;
        }
    }
    else if (k == "Raise")
    {
        s->kind = Raise_kind;
        s->v.Raise.exc = ExprOrNull(node, "exc");
        s->v.Raise.cause = ExprOrNull(node, "cause");
    }
    else if (k == "Try")
    {
        s->kind = Try_kind;
        s->v.Try.body = Seq(node, "body", &Reader::BuildStmt);
        s->v.Try.handlers = Seq(node, "handlers", &Reader::BuildExceptHandler);
        s->v.Try.orelse = Seq(node, "orelse", &Reader::BuildStmt);
        s->v.Try.finalbody = Seq(node, "finalbody", &Reader::BuildStmt);
    }
    else if (k == "Assert")
    {
        s->kind = Assert_kind;
        s->v.Assert.test = ExprOrNull(node, "test");
        s->v.Assert.msg = ExprOrNull(node, "msg");
    }
    else if (k == "Import")
    {
        s->kind = Import_kind;
        s->v.Import.names = Seq(node, "names", &Reader::BuildAlias);
    }
    else if (k == "ImportFrom")
    {
        s->kind = ImportFrom_kind;
        s->v.ImportFrom.module = Ident(node, "module");
        s->v.ImportFrom.names = Seq(node, "names", &Reader::BuildAlias);
        s->v.ImportFrom.level = IntField(node, "level");
    }
    else if (k == "Global")
    {
        s->kind = Global_kind;
        s->v.Global.names = Seq(node, "names", &Reader::BuildIdentifier);
    }
    else if (k == "Nonlocal")
    {
        s->kind = Nonlocal_kind;
        s->v.Nonlocal.names = Seq(node, "names", &Reader::BuildIdentifier);
    }
    else if (k == "Expr")
    {
        s->kind = Expr_kind;
        s->v.Expr.value = ExprOrNull(node, "value");
    }
    else if (k == "Pass")
        s->kind = Pass_kind;
    else if (k == "Break")
        s->kind = Break_kind;
    else if (k == "Continue")
        s->kind = Continue_kind;
    else
        Fail("unsupported statement kind \"" + k + "\"");

    return s;
}

mod_ty Reader::Module(const json &node)
{
    mod_ty m = Alloc<_mod>();
    const std::string k = KindOf(node);

    if (k == "Module")
    {
        m->kind = Module_kind;
        m->v.Module.body = Seq(node, "body", &Reader::BuildStmt);
    }
    else if (k == "Interactive")
    {
        m->kind = Interactive_kind;
        m->v.Interactive.body = Seq(node, "body", &Reader::BuildStmt);
    }
    else if (k == "Expression")
    {
        m->kind = Expression_kind;
        m->v.Expression.body = ExprOrNull(node, "body");
    }
    else if (k == "Suite")
    {
        m->kind = Suite_kind;
        m->v.Suite.body = Seq(node, "body", &Reader::BuildStmt);
    }
    else
        Fail("unsupported module kind \"" + k + "\"");

    return m;
}

}  // namespace

// ---------------------------------------------------------------------------
// Entry point -- replaces PyParser_ASTFromString, which went away in 3.10.
// ---------------------------------------------------------------------------

mod_ty HybAst_FromJSON(HybArena *arena, const char *jsontext)
{
    if (arena == nullptr || jsontext == nullptr)
        return nullptr;

    json doc = json::parse(jsontext);
    Reader reader(arena);
    return reader.Module(doc);
}

mod_ty HybAst_ParseSource(HybArena *arena, const char *sourcecode)
{
    if (arena == nullptr || sourcecode == nullptr)
        return nullptr;

    // Top level, not hybridizer.ast_reader. A submodule cannot be imported
    // without running the package __init__, and that loads the extension
    // binary -- which would make the round-trip test, the one stage that needs
    // neither a GPU nor a toolkit, depend on both.
    PyObject *module = PyImport_ImportModule("hybridizer_ast");
    if (module == nullptr)
    {
        PyErr_Clear();
        Fail("could not import the hybridizer_ast helper module; it must sit "
             "next to the extension on sys.path");
    }

    PyObject *result = PyObject_CallMethod(module, "dump_source", "s", sourcecode);
    Py_DECREF(module);
    if (result == nullptr)
    {
        // Surface the Python-side syntax error rather than swallowing it.
        PyObject *type = nullptr, *value = nullptr, *tb = nullptr;
        PyErr_Fetch(&type, &value, &tb);
        std::string detail = "unknown error";
        if (value != nullptr)
        {
            PyObject *s = PyObject_Str(value);
            if (s != nullptr)
            {
                const char *utf8 = PyUnicode_AsUTF8(s);
                if (utf8 != nullptr)
                    detail = utf8;
                Py_DECREF(s);
            }
        }
        Py_XDECREF(type);
        Py_XDECREF(value);
        Py_XDECREF(tb);
        Fail("hybridizer_ast.dump_source failed: " + detail);
    }

    if (!PyUnicode_Check(result))
    {
        Py_DECREF(result);
        Fail("hybridizer_ast.dump_source did not return a string");
    }

    const char *jsontext = PyUnicode_AsUTF8(result);
    if (jsontext == nullptr)
    {
        Py_DECREF(result);
        Fail("hybridizer_ast.dump_source returned un-decodable text");
    }

    mod_ty m = nullptr;
    try
    {
        m = HybAst_FromJSON(arena, jsontext);
    }
    catch (...)
    {
        Py_DECREF(result);
        throw;
    }
    Py_DECREF(result);
    return m;
}
