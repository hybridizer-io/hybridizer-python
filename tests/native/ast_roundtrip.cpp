// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
//
// ast_roundtrip -- exercises the Python -> JSON -> C++ AST path end to end.
//
// Checks the three things that actually broke when CPython moved on:
//   1. the tree arrives with the pre-3.9 shape the transcoder indexes
//      (Num / Str / NameConstant / Index / ExtSlice, asdl_seq->size)
//   2. constant payloads come back as real PyObject of the right type, since
//      the transcoder reads them with PyLong_* / PyFloat_* / PyUnicode_*
//   3. the arena owns every node and payload, so nothing leaks or dangles
//
// Needs no CUDA: this is the front half of the pipeline.

#include "ast/HybAst.h"

#include <complex>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>

static int g_checks = 0;
static int g_failures = 0;

static void Check(bool ok, const std::string &what)
{
    ++g_checks;
    if (!ok)
    {
        ++g_failures;
        std::printf("  FAIL  %s\n", what.c_str());
    }
}

static std::string AsText(PyObject *o)
{
    if (o == nullptr || !PyUnicode_Check(o))
        return std::string();
    const char *utf8 = PyUnicode_AsUTF8(o);
    return utf8 == nullptr ? std::string() : std::string(utf8);
}

// ---------------------------------------------------------------------------

static const char *const MANDELBROT = R"PY(
def niter(maxiter, x, y):
    z = complex(0, 0)
    c = complex(x - 256.0, y - 256.0) / 128.0
    for n in range(maxiter):
        if ((z.real * z.real + z.imag * z.imag) > 4.0):
            return n
        z = z * z + c
    return maxiter

def mandelbrot(maxiter, sizex, sizey, pixels):
    y = threadIdx.y + blockDim.y * blockIdx.y
    while (y < sizey):
        x = threadIdx.x + blockDim.x * blockIdx.x
        while (x < sizex):
            pixels[x + y * sizex] = niter(maxiter, x, y)
            x += blockDim.x * gridDim.x
        y += blockDim.y * gridDim.y
)PY";

static void TestMandelbrot(HybArena *arena)
{
    std::printf("mandelbrot kernel\n");

    mod_ty m = HybAst_ParseSource(arena, MANDELBROT);
    Check(m != nullptr, "module built");
    if (m == nullptr)
        return;

    Check(m->kind == Module_kind, "module kind is Module_kind");
    asdl_seq *body = m->v.Module.body;
    Check(body != nullptr && body->size == 2, "module holds two statements");
    if (body == nullptr || body->size != 2)
        return;

    stmt_ty niter = (stmt_ty)body->elements[0];
    stmt_ty kernel = (stmt_ty)body->elements[1];

    Check(niter->kind == FunctionDef_kind, "first statement is a FunctionDef");
    Check(AsText(niter->v.FunctionDef.name) == "niter", "first function is niter");
    Check(niter->v.FunctionDef.args->args->size == 3, "niter takes three arguments");
    Check(niter->lineno == 2, "niter starts on line 2");

    Check(AsText(kernel->v.FunctionDef.name) == "mandelbrot", "second function is mandelbrot");
    Check(kernel->v.FunctionDef.args->args->size == 4, "mandelbrot takes four arguments");

    // mandelbrot: y = ...; while (...) { ... }
    asdl_seq *kbody = kernel->v.FunctionDef.body;
    Check(kbody->size == 2, "mandelbrot body has two statements");
    stmt_ty outer = (stmt_ty)kbody->elements[1];
    Check(outer->kind == While_kind, "second statement is a While");

    // The outer While holds an assignment then the inner While.
    asdl_seq *outerbody = outer->v.While.body;
    Check(outerbody->size == 3, "outer loop body has three statements");
    stmt_ty inner = (stmt_ty)outerbody->elements[1];
    Check(inner->kind == While_kind, "inner statement is a While");

    // pixels[x + y * sizex] = niter(maxiter, x, y)
    stmt_ty store = (stmt_ty)inner->v.While.body->elements[0];
    Check(store->kind == Assign_kind, "inner body starts with an Assign");
    expr_ty target = (expr_ty)store->v.Assign.targets->elements[0];
    Check(target->kind == Subscript_kind, "assignment target is a Subscript");
    Check(target->v.Subscript.ctx == Store, "subscript context is Store");
    Check(target->v.Subscript.slice != nullptr, "subscript carries a slice node");
    Check(target->v.Subscript.slice->kind == Index_kind,
          "a plain index arrives as Index_kind, not a bare expression");
    Check(AsText(target->v.Subscript.value->v.Name.id) == "pixels",
          "subscripted name is pixels");

    expr_ty call = store->v.Assign.value;
    Check(call->kind == Call_kind, "assigned value is a Call");
    Check(call->v.Call.args->size == 3, "call passes three arguments");
    Check(AsText(call->v.Call.func->v.Name.id) == "niter", "callee is niter");

    // x += blockDim.x * gridDim.x
    stmt_ty aug = (stmt_ty)inner->v.While.body->elements[1];
    Check(aug->kind == AugAssign_kind, "second inner statement is an AugAssign");
    Check(aug->v.AugAssign.op == Add, "augmented operator is Add");
    expr_ty mul = aug->v.AugAssign.value;
    Check(mul->kind == BinOp_kind, "augmented value is a BinOp");
    Check(mul->v.BinOp.op == Mult, "binary operator is Mult");
    Check(mul->v.BinOp.left->kind == Attribute_kind, "left operand is an Attribute");
    Check(AsText(mul->v.BinOp.left->v.Attribute.attr) == "x", "attribute name is x");

    // niter: the float comparison inside the if
    stmt_ty forloop = (stmt_ty)niter->v.FunctionDef.body->elements[2];
    Check(forloop->kind == For_kind, "niter's third statement is a For");
    stmt_ty cond = (stmt_ty)forloop->v.For.body->elements[0];
    Check(cond->kind == If_kind, "loop body starts with an If");
    expr_ty cmp = cond->v.If.test;
    Check(cmp->kind == Compare_kind, "condition is a Compare");
    Check(cmp->v.Compare.ops->size == 1, "comparison has one operator");
    Check(cmp->v.Compare.ops->elements[0] == (int)Gt, "comparison operator is Gt");
    expr_ty four = (expr_ty)cmp->v.Compare.comparators->elements[0];
    Check(four->kind == Num_kind, "4.0 arrives as Num_kind, not Constant_kind");
    Check(PyFloat_Check(four->v.Num.n), "4.0 payload is a Python float");
    Check(PyFloat_AsDouble(four->v.Num.n) == 4.0, "4.0 payload round-trips");
}

// ---------------------------------------------------------------------------

static const char *const CONSTANTS = R"PY(
def k():
    a = 7
    b = 2.5
    c = 'text'
    d = b'raw'
    e = True
    f = None
    g = 3j
    h = 170141183460469231731687303715884105727
    i = 1e999
    j = 1e999j
)PY";

static void TestConstants(HybArena *arena)
{
    std::printf("constant payloads\n");

    mod_ty m = HybAst_ParseSource(arena, CONSTANTS);
    Check(m != nullptr, "module built");
    if (m == nullptr)
        return;

    stmt_ty fn = (stmt_ty)m->v.Module.body->elements[0];
    asdl_seq *body = fn->v.FunctionDef.body;
    Check(body->size == 10, "ten assignments");
    if (body->size != 10)
        return;

    expr_ty v[10];
    for (int i = 0; i < 10; ++i)
        v[i] = ((stmt_ty)body->elements[i])->v.Assign.value;

    Check(v[0]->kind == Num_kind, "int is Num_kind");
    Check(PyLong_Check(v[0]->v.Num.n), "int payload is a Python int");
    Check(PyLong_AsLong(v[0]->v.Num.n) == 7, "int value is 7");

    Check(v[1]->kind == Num_kind, "float is Num_kind");
    Check(PyFloat_Check(v[1]->v.Num.n), "float payload is a Python float");
    Check(PyFloat_AsDouble(v[1]->v.Num.n) == 2.5, "float value is 2.5");

    Check(v[2]->kind == Str_kind, "str is Str_kind");
    Check(AsText(v[2]->v.Str.s) == "text", "str value is \"text\"");

    Check(v[3]->kind == Bytes_kind, "bytes is Bytes_kind");
    Check(PyBytes_Check(v[3]->v.Bytes.s), "bytes payload is a Python bytes");
    Check(PyBytes_Size(v[3]->v.Bytes.s) == 3, "bytes length is 3");
    Check(std::strncmp(PyBytes_AsString(v[3]->v.Bytes.s), "raw", 3) == 0,
          "bytes value is b\"raw\"");

    Check(v[4]->kind == NameConstant_kind, "True is NameConstant_kind");
    Check(v[4]->v.NameConstant.value == Py_True, "True payload is Py_True");

    Check(v[5]->kind == NameConstant_kind, "None is NameConstant_kind");
    Check(v[5]->v.NameConstant.value == Py_None, "None payload is Py_None");

    Check(v[6]->kind == Num_kind, "complex is Num_kind");
    Check(PyComplex_Check(v[6]->v.Num.n), "complex payload is a Python complex");
    Check(PyComplex_ImagAsDouble(v[6]->v.Num.n) == 3.0, "complex imaginary part is 3");

    // The decimal-string transport exists so this does not silently truncate.
    Check(v[7]->kind == Num_kind, "big int is Num_kind");
    PyObject *repr = PyObject_Str(v[7]->v.Num.n);
    Check(AsText(repr) == "170141183460469231731687303715884105727",
          "2**127-1 survives the JSON round trip exactly");
    Py_XDECREF(repr);

    // Python reads 1e999 as inf, and JSON has no number for it: the exporter
    // used to write Infinity, which the parser refused along with the rest of
    // the tree.
    Check(v[8]->kind == Num_kind, "1e999 is Num_kind");
    Check(PyFloat_Check(v[8]->v.Num.n), "1e999 payload is a Python float");
    Check(PyFloat_AsDouble(v[8]->v.Num.n) == std::numeric_limits<double>::infinity(),
          "1e999 arrives as infinity");

    Check(v[9]->kind == Num_kind, "1e999j is Num_kind");
    Check(PyComplex_Check(v[9]->v.Num.n), "1e999j payload is a Python complex");
    Check(PyComplex_ImagAsDouble(v[9]->v.Num.n) == std::numeric_limits<double>::infinity(),
          "1e999j has an infinite imaginary part");
}

// ---------------------------------------------------------------------------

static const char *const SLICES = R"PY(
def k(v, m):
    p = v[3]
    q = v[1:9]
    r = v[1:9:2]
    s = m[1:4, 2]
)PY";

static void TestSlices(HybArena *arena)
{
    std::printf("subscript shapes\n");

    mod_ty m = HybAst_ParseSource(arena, SLICES);
    Check(m != nullptr, "module built");
    if (m == nullptr)
        return;

    stmt_ty fn = (stmt_ty)m->v.Module.body->elements[0];
    asdl_seq *body = fn->v.FunctionDef.body;
    Check(body->size == 4, "four assignments");
    if (body->size != 4)
        return;

    slice_ty s[4];
    for (int i = 0; i < 4; ++i)
        s[i] = ((stmt_ty)body->elements[i])->v.Assign.value->v.Subscript.slice;

    Check(s[0]->kind == Index_kind, "v[3] is Index_kind");
    Check(s[0]->v.Index.value->kind == Num_kind, "index holds a Num");

    Check(s[1]->kind == Slice_kind, "v[1:9] is Slice_kind");
    Check(s[1]->v.Slice.lower != nullptr, "slice has a lower bound");
    Check(s[1]->v.Slice.upper != nullptr, "slice has an upper bound");
    Check(s[1]->v.Slice.step == nullptr, "slice has no step");

    Check(s[2]->kind == Slice_kind, "v[1:9:2] is Slice_kind");
    Check(s[2]->v.Slice.step != nullptr, "strided slice has a step");

    Check(s[3]->kind == ExtSlice_kind, "m[1:4, 2] is ExtSlice_kind");
    Check(s[3]->v.ExtSlice.dims->size == 2, "ExtSlice has two dimensions");
    Check(((slice_ty)s[3]->v.ExtSlice.dims->elements[0])->kind == Slice_kind,
          "first dimension is a Slice");
    Check(((slice_ty)s[3]->v.ExtSlice.dims->elements[1])->kind == Index_kind,
          "second dimension is an Index");
}

// ---------------------------------------------------------------------------

static const char *const LAMBDA = "myfunc = lambda x, y: niter(32, x, y)\n";

static void TestLambda(HybArena *arena)
{
    std::printf("lambda\n");

    mod_ty m = HybAst_ParseSource(arena, LAMBDA);
    Check(m != nullptr, "module built");
    if (m == nullptr)
        return;

    stmt_ty assign = (stmt_ty)m->v.Module.body->elements[0];
    expr_ty lam = assign->v.Assign.value;
    Check(lam->kind == Lambda_kind, "value is a Lambda");
    Check(lam->v.Lambda.args->args->size == 2, "lambda takes two arguments");
    Check(AsText(((arg_ty)lam->v.Lambda.args->args->elements[0])->arg) == "x",
          "first lambda parameter is x");
    Check(lam->v.Lambda.body->kind == Call_kind, "lambda body is a Call");
}

// ---------------------------------------------------------------------------

static void TestMalformed(HybArena *arena)
{
    std::printf("error reporting\n");

    bool threw = false;
    try
    {
        HybAst_ParseSource(arena, "def broken(:\n");
    }
    catch (const std::exception &)
    {
        threw = true;
    }
    Check(threw, "a syntax error propagates as an exception");

    threw = false;
    try
    {
        HybAst_FromJSON(arena, "{\"_kind\": \"NoSuchNode\"}");
    }
    catch (const std::exception &)
    {
        threw = true;
    }
    Check(threw, "an unknown node kind is rejected");
}

// ---------------------------------------------------------------------------

int main(int argc, char **argv)
{
    Py_Initialize();

    // The directory hybridizer_ast.py is in: src/ of the checkout.
    const char *dir = (argc > 1) ? argv[1] : ".";
    std::string bootstrap = "import sys; sys.path.insert(0, r'''";
    bootstrap += dir;
    bootstrap += "''')";
    if (PyRun_SimpleString(bootstrap.c_str()) != 0)
    {
        std::printf("could not set sys.path\n");
        return 2;
    }

    HybArena *arena = HybArena_New();
    if (arena == nullptr)
    {
        std::printf("could not create the arena\n");
        return 2;
    }

    try
    {
        TestMandelbrot(arena);
        TestConstants(arena);
        TestSlices(arena);
        TestLambda(arena);
        TestMalformed(arena);
    }
    catch (const std::exception &e)
    {
        std::printf("  FAIL  unexpected exception: %s\n", e.what());
        ++g_failures;
        ++g_checks;
    }

    // Also proves the arena releases its PyObject references without crashing
    // while the interpreter is still up.
    HybArena_Free(arena);

    std::printf("\n%d checks, %d failures\n", g_checks, g_failures);

    Py_Finalize();
    return g_failures == 0 ? 0 : 1;
}
