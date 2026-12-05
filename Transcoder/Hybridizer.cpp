// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT


#include "../ImportPython.h"
#include "Hybridizer.h"

void nullPrinterCallback(void* handle, const char* line) {}

// Borrowed: the function being transcoded holds its globals alive for as long
// as the scope that pinned them, and the GIL is held throughout.
static PyObject* s_kernelGlobals = nullptr;

PyObject* KernelGlobals()
{
	return (s_kernelGlobals != nullptr) ? s_kernelGlobals : PyEval_GetGlobals();
}

KernelGlobalsScope::KernelGlobalsScope(PyObject* function)
	: previous(s_kernelGlobals)
{
	if ((function != nullptr) && PyFunction_Check(function))
		s_kernelGlobals = PyFunction_GetGlobals(function);
}

KernelGlobalsScope::~KernelGlobalsScope()
{
	s_kernelGlobals = previous;
}

#pragma region Hybridizer

unsigned Hybridizer::TakeArena(unsigned& arena, unsigned bytes)
{
	const unsigned offset = arena;
	arena += (bytes + 15u) & ~15u;
	return offset;
}

std::string Hybridizer::ArenaView(const std::string& name)
{
	// 32 bytes: a numpyndarray<1> and its dtype, which hybpython.core.h
	// asserts.
	const unsigned at = TakeArena(_threadArena, 32u);
	return "hyb_global hybpython::npview1d& " + name +
		" = hybpy_thread_slot<hybpython::npview1d>(" + _dialect->contextArgument + ", " +
		std::to_string(at) + ") ;";
}

void Hybridizer::ThrowIfRefused(const std::string& name)
{
	const char* why = RefusedWhy(_dialect, name.c_str());
	if (why != nullptr)
		ThrowNotImplemented(name + " on the " + _dialect->name + " target: " + why);
}

std::string Hybridizer::LocalTypeName(HybType* type)
{
	if ((_dialect->stringType != nullptr) && (type == HybType::builtin<const char*>()))
		return _dialect->stringType;
	return type->_name;
}

std::string Hybridizer::GetCallSymbolMapping(std::string symbol)
{
	ThrowIfRefused(symbol);
	// hybpython:: names, not compiler builtins -- see the comment on
	// builtin_complex in hybpython.cuh. Keep this list and IsBuiltinFunc
	// below in step: a name in one and not the other either fails at
	// transcode or emits a call to a function nobody wrote.
	if (symbol == "abs") return "hybpython::builtin_abs";
	if (symbol == "bool") return "hybpython::builtin_bool";
	if (symbol == "complex") return "hybpython::builtin_complex";
	if (symbol == "float") return "hybpython::builtin_float";
	if (symbol == "int") return "hybpython::builtin_int";
	if (symbol == "len") return "hybpython::builtin_len";
	if (symbol == "max") return "hybpython::builtin_max";
	if (symbol == "min") return "hybpython::builtin_min";
	if (symbol == "pow") return "hybpython::builtin_pow";
	if (symbol == "print") return "hybpython::builtin_print";
	if (symbol == "round") return "hybpython::builtin_round";
	return _symbolMapCallback(_handle, symbol.c_str());
}

bool Hybridizer::IsBuiltinFunc(std::string symbol)
{
	// Exactly the names hybpython.cuh implements and
	// CUDAKernelWriter::GetFunctionReturnType gives a return type. Saying
	// yes here is what stops GetType from throwing UNKNOWN_SYMBOL_TYPE on
	// the way to the call, which is why abs(), int() and len() failed even
	// though their return types had been written years ago.
	if (symbol == "abs") return true;
	if (symbol == "bool") return true;
	if (symbol == "complex") return true;
	if (symbol == "float") return true;
	if (symbol == "int") return true;
	if (symbol == "len") return true;
	if (symbol == "max") return true;
	if (symbol == "min") return true;
	if (symbol == "pow") return true;
	if (symbol == "print") return true;
	if (symbol == "round") return true;
	// The rest of https://docs.python.org/3/library/functions.html needs
	// strings, iterators or containers first.
	return false;
}

static std::string UNICODE_TO_STRING(PyObject* o)
{
	char buffer[1024];
#ifdef PYTHON_27
	char* ptr = PyString_AsString(PyObject_Str(o));
	memcpy(buffer, ptr, strlen(ptr));
	return std::string(ptr);
#else
	switch (PyUnicode_KIND(o))
	{

	case PyUnicode_Kind::PyUnicode_1BYTE_KIND:
	{
		::memcpy(buffer, (const char*)PyUnicode_1BYTE_DATA(o), (size_t)PyUnicode_GET_LENGTH(o));
		buffer[(size_t)PyUnicode_GET_LENGTH(o)] = 0;
		std::string symbol(buffer);
		return symbol;
	}
	default:
		ThrowNotImplemented();
	}
#endif
}

Hybridizer::IntrinsicKind Hybridizer::IsIntrinsic(expr_ty function, std::string* intrinsicname)
{
	if (function->kind != _expr_kind::Name_kind) return Hybridizer::IntrinsicKind::NOT_INTRINSIC;
	std::string name = UNICODE_TO_STRING(function->v.Name.id);

	return IsIntrinsic(name, intrinsicname);
}

Hybridizer::IntrinsicKind Hybridizer::IsIntrinsic(const std::string& name, std::string* intrinsicname)
{
	// find corresponding PyObject
	PyObject * dict = KernelGlobals();
	if(nullptr == dict)
		return Hybridizer::IntrinsicKind::NOT_INTRINSIC;
	PyObject* func = PyDict_GetItemString(dict, name.c_str());
	if (func == nullptr) return Hybridizer::IntrinsicKind::NOT_INTRINSIC;

	static const struct { const char* attr; IntrinsicKind kind; } kinds[] = {
		{ HYBRID_CUDA_INTRINSIC_FUNCTION_ATTR_NAME, IntrinsicKind::INTRINSIC_FUNCTION },
		{ HYBRID_CUDA_INTRINSIC_CONSTANT_ATTR_NAME, IntrinsicKind::INTRINSIC_CONSTANT },
		{ HYBRID_CUDA_INTRINSIC_TYPE_ATTR_NAME, IntrinsicKind::INTRINSIC_TYPE },
	};
	for (const auto& k : kinds)
	{
		PyObject* spelling = PyObject_GetAttrString(func, k.attr);
		if (spelling == nullptr)
		{
			PyErr_Clear();
			continue;
		}
		struct Release { PyObject* o; ~Release() { Py_DECREF(o); } } release = { spelling };
		*intrinsicname = IntrinsicSpelling(name, spelling);
		return k.kind;
	}
	return Hybridizer::IntrinsicKind::NOT_INTRINSIC;
}

// An intrinsic's attribute is its C++ name, the same for every target, or a
// dict from target to name with "*" for every target it does not list:
// hybridizer.intrinsic("atomicAdd", metal="hyb_atomic_add"). A target with no
// name is refused here, by name, rather than by the GPU compiler later.
std::string Hybridizer::IntrinsicSpelling(const std::string& name, PyObject* spelling)
{
	if (PyUnicode_Check(spelling))
		return UNICODE_TO_STRING(spelling);
	if (PyDict_Check(spelling))
	{
		PyObject* spelled = PyDict_GetItemString(spelling, _dialect->name);
		if (spelled == nullptr)
			spelled = PyDict_GetItemString(spelling, "*");
		if (spelled != nullptr && PyUnicode_Check(spelled))
			return UNICODE_TO_STRING(spelled);
		ThrowNotImplemented("the intrinsic '" + name + "' has no spelling for target '" +
			_dialect->name + "'");
	}
	ThrowNotImplemented("the intrinsic '" + name + "' is declared with a " +
		Py_TYPE(spelling)->tp_name + "; it takes a str or a dict of str by target");
}

HybType* Hybridizer::InferType(InferrenceKind kind, HybType* left, HybType* right)
{
	if (kind == InferrenceKind::ENCLOSING)
	{
		if (left->IsScalar() && right->IsScalar())
		{
			int leftScalarIndex = left->ScalarIndex();
			int rightScalarIndex = right->ScalarIndex();

			int common = leftScalarIndex > rightScalarIndex ? leftScalarIndex : rightScalarIndex;

			// Scalar index 1 is every integer: C++ int, pylong and pyulong.
			// HybType::scalar(1) answers C++ int, so pylong * pylong was typed
			// int and 100000 * 100000 came out as 1410065408. The widest
			// integer among the operands is the result; int only when both
			// sides are narrower than a Python int.
			if (common == 1)
			{
				HybType* wide = HybType::forge("hybpython::pylong");
				HybType* uwide = HybType::forge("hybpython::pyulong");
				if ((left == wide) || (right == wide))
					return wide;
				if ((left == uwide) || (right == uwide))
					return uwide;
			}

			return HybType::scalar(common);
		}
	}
	else if ((kind > InferrenceKind::OPERATOR_TY_OFFSET) && (kind < InferrenceKind::OPERATOR_TY_MAX))
	{
		switch (kind)
		{
		case InferrenceKind::OPERATOR_TY_Div:
			#if PYTHON_VERSION_MAJOR==3
			{
				/*
					>>> type(5/2)
					<class 'float'>
					>>> type(6/2)
					<class 'float'>
				*/
				HybType* res = InferType(InferrenceKind::ENCLOSING, left, right);
				if (res->ScalarIndex() == 1) // for integer types, return float, otherwise, stay identical
					return HybType::scalar(2);
				return res;
			}
			#elif PYTHON_VERSION_MAJOR==2
			return InferType(InferrenceKind::ENCLOSING, left, right);
			#else
			#error unsupported PYTHON_VERSION_MAJOR
			#endif
		case InferrenceKind::OPERATOR_TY_Add:
		case InferrenceKind::OPERATOR_TY_Mult:
		case InferrenceKind::OPERATOR_TY_Sub:
		case InferrenceKind::OPERATOR_TY_Pow:
		case InferrenceKind::OPERATOR_TY_Mod:
		case InferrenceKind::OPERATOR_TY_FloorDiv:

		case InferrenceKind::OPERATOR_TY_BitAnd:
		case InferrenceKind::OPERATOR_TY_BitOr:
		case InferrenceKind::OPERATOR_TY_BitXor:

		case InferrenceKind::OPERATOR_TY_LShift:
		case InferrenceKind::OPERATOR_TY_RShift:
			return InferType(InferrenceKind::ENCLOSING, left, right);
		default:
			ThrowNotImplemented();
		}
	}
	return HybType::forge(_inferTypeCallback(_handle, kind, left->_name.c_str(), right->_name.c_str()));
}

std::string ExpressCompareOpFunctor(cmpop_ty compare)
{
	switch (compare)
	{
	case cmpop_ty::Gt:
		return "hybpython::compareops::gt";
	case cmpop_ty::Lt:
		return "hybpython::compareops::lt";
	case cmpop_ty::Eq:
		return "hybpython::compareops::eq";
	case cmpop_ty::GtE:
		return "hybpython::compareops::gte";
	case cmpop_ty::LtE:
		return "hybpython::compareops::lte";
	case cmpop_ty::NotEq:
		return "hybpython::compareops::noteq";
	}

	throw HybridPythonResult::UNSUPPORTED_COMPARE_OPERATOR;
	return "";
}

template <> TypedExpression Hybridizer::Express<_expr_kind::Num_kind>(expr_ty expr)
{
	// A literal in the source and a module-level constant folded into a kernel
	// are the same problem -- how to spell a Python number as C++ -- and this
	// is the one place that answers it.
	return ExpressNumericObject(expr->v.Num.n);
}

TypedExpression Hybridizer::ExpressNumericObject(PyObject* o)
{
	char buffer[1024];

	if (o == nullptr)
		ThrowNotImplemented("a number with no value");

	// Before PyLong_Check: in Python a bool *is* an int, and True reaching
	// here as 1 would be the right number with the wrong type.
	if (PyBool_Check(o))
	{
		TypedExpression res;
		res._type = HybType::builtin<bool>();
		res._value = (o == Py_True) ? "true" : "false";
		return res;
	}
#ifdef PYTHON_27
	if (PyInt_Check(o)) {
		TypedExpression res;
		res._type = HybType::builtin<int64_t>();
		// long and %lld, not int and %d -- see the Python 3 branch below.
		const long value = PyInt_AS_LONG(o);
		::snprintf(buffer, 1024, "hybpython::pylong (%lldLL)", (long long)value);
		res._value = std::string(buffer);
		return res;
	}
	else if (PyLong_Check(o))
#else
	if (PyLong_Check(o))
#endif
	{
		// The type says pylong, a 64-bit integer, and the literal has to arrive
		// as one. It used to be read into an int and printed with %d, so every
		// literal of 2**31 or more was silently truncated to its low 32 bits:
		// 1000000000001 reached the kernel as -727150591. The overflow flag was
		// computed and thrown away, so a literal past 2**63 went through as -1.
		//
		// Python's integers are arbitrary precision and a kernel's are not.
		// There is no answer to give for a literal that does not fit, so say so
		// rather than hand over a different number.
		int overflow = 0;
		const long long value = PyLong_AsLongLongAndOverflow(o, &overflow);
		if (overflow != 0)
			ThrowNotImplemented("an integer literal outside the range of a 64-bit "
				"integer; Python's integers are arbitrary precision and a kernel's "
				"are not");
		TypedExpression res;
		res._type = HybType::builtin<int64_t>();
		::snprintf(buffer, 1024, "hybpython::pylong (%lldLL)", value);
		res._value = std::string(buffer) ;
		return res;
		/*
			PyLongObject

			PyLong pl = PyLong.TryCast(expr.Num.n);
		if (pl != null) return new TypedExpression("hybpython::pylong (" + pl.Value.ToString() + ")", _expressor.MapPythonType(PythonTypes.py_int));
		PyFloat pf = PyFloat.TryCast(expr.Num.n);
		if (pf != null) return new TypedExpression("hybpython::pyfloat (" + pf.Value.ToString("G") + ")", _expressor.MapPythonType(PythonTypes.py_double));
		PyComplex pc = PyComplex.TryCast(expr.Num.n);
		if (pc != null) return new TypedExpression(String.Format(
			"hybpython::complex({0},{1})",
			pc.Value.re.ToString("G"), pc.Value.im.ToString("G")), _expressor.MapPythonType(PythonTypes.py_complex));
		*/
	}
	else if (PyFloat_Check(o))
	{
		TypedExpression res;
		res._type = HybType::builtin<double>();
		const double value = PyFloat_AsDouble(o);

		// The formatter below spells these "inf" and "nan", which are not C++:
		// NVRTC read them as undeclared identifiers. They reach here from a
		// literal Python rounds to infinity (1e999) and from a module-level
		// name bound to float("inf") or numpy.nan. The runtime's own
		// constants are what math.inf and math.nan already come out as.
		if (Py_IS_NAN(value))
		{
			res._value = "hybpython::pymath::nan ( )";
			return res;
		}
		if (Py_IS_INFINITY(value))
		{
			res._value = (value > 0) ? "hybpython::pymath::inf ( )"
				: "( - hybpython::pymath::inf ( ) )";
			return res;
		}

		// CPython's own formatter, in repr mode, rather than snprintf.
		//
		// It used to be "%lf", which prints six digits after the point and
		// stops: 3.141592653589793 in the source reached the kernel as
		// 3.141593, an error of 4e-7 in a number the user had written out in
		// full. "%.17g" fixes the precision and breaks the type -- it prints
		// 4.0 as "4", an integer literal in C++, and index_helper<..., double>
		// then gets handed an int and fails to instantiate.
		//
		// Py_DTSF_ADD_DOT_0 is what guarantees the literal stays a double, and
		// 'r' gives the shortest spelling that reads back as the same binary64
		// -- which is to say the literal arrives in the kernel spelled exactly
		// as Python spells it, 4.0 and 3.141592653589793 alike.
		// A target that reads an unsuffixed literal as a float (Metal) is
		// given the bits instead, which say the same number exactly.
		if (_dialect->doubleFromBits != nullptr)
		{
			unsigned long long bits;
			::memcpy(&bits, &value, sizeof(bits));
			::snprintf(buffer, 1024, _dialect->doubleFromBits, bits);
			res._value = std::string(buffer);
			return res;
		}

		char* repr = PyOS_double_to_string(value, 'r', 0, Py_DTSF_ADD_DOT_0, nullptr);
		if (repr == nullptr)
		{
			PyErr_Clear();
			ThrowNotImplemented("a float literal this interpreter declined to format");
		}
		res._value = std::string(repr);
		PyMem_Free(repr);
		return res;
	}
	else
		ThrowNotImplemented();
}

std::string GetNameAsString(expr_ty expr)
{
	return GetPyObjectAsString(expr->v.Name.id);
}

// Defined by the kernel writer, which owns the module being generated: it
// records the exception and answers the code the device will report it by.
int HybridPython_RegisterRaise(const char* type, const char* message, int lineno);

// What a raise names: `raise ValueError("why")`, `raise ValueError()` and
// `raise ValueError` all say ValueError, and only the first has a message. A
// message that is not a string literal is not something the device can carry,
// so it is left out rather than refused -- the type and the line still arrive.
static void DescribeRaised(expr_ty exc, std::string& type, std::string& message)
{
	if (exc == nullptr)
		return;
	expr_ty named = exc;
	if (exc->kind == _expr_kind::Call_kind)
	{
		named = exc->v.Call.func;
		asdl_seq* args = exc->v.Call.args;
		if ((args != nullptr) && (args->size > 0))
		{
			expr_ty first = (expr_ty)(args->elements[0]);
			if ((first != nullptr) && (first->kind == _expr_kind::Str_kind))
				message = GetPyObjectAsString(first->v.Str.s);
		}
	}
	if ((named != nullptr) && (named->kind == _expr_kind::Name_kind))
		type = GetNameAsString(named);
}

// The statement itself. `return return_t()` is the one spelling that leaves
// any function: return_t is the device function's own return type, and the
// kernel declares it as void, where `return void();` is a plain return.
static std::string RaiseStatement(const std::string& type, const std::string& message, int lineno)
{
	const int code = HybridPython_RegisterRaise(type.c_str(), message.c_str(), lineno);
	char buffer[256];
	::snprintf(buffer, 256, "{ hybpython::raise_error(%d); return return_t(); } // raise %s at line %d",
		code, type.c_str(), lineno);
	return std::string(buffer);
}

std::string GetPyObjectAsString(PyObject* o) 
{
#ifdef PYTHON_27
	return UNICODE_TO_STRING(o);
#else 
	if (PyUnicode_CheckExact(o))
	{
		switch (PyUnicode_KIND(o))
		{
		case PyUnicode_Kind::PyUnicode_1BYTE_KIND:
		{
			std::string symbol = UNICODE_TO_STRING(o);
			return symbol;
		}
		default:
			ThrowNotImplemented();
		}
	}
	else
		ThrowNotImplemented();
#endif
}

// Defined below, beside the math tables. Declared here because Name_kind is
// the first thing that asks: a bare name may be a `from math import pi`.
static PyObject* MathModuleNamed(const std::string& name);
static std::string MathMemberNamed(const std::string& name);

template <> TypedExpression Hybridizer::Express<_expr_kind::Name_kind>(expr_ty expr)
{
	PyObject* o = expr->v.Name.id;

	try
	{
		std::string symbol = GetNameAsString(expr);
		// SMALL "hack/hardcoded constant" for lambda captures
		if (symbol == "__closure__")
			return TypedExpression::Build(HybType::getthing(), symbol);
#ifdef PYTHON_27
		if(symbol == "True")
			return TypedExpression::Build(HybType::forge("bool"), "true");
		if (symbol == "False")
			return TypedExpression::Build(HybType::forge("bool"), "false");
#endif
		// GetType first, so a local wins: `pi = 3.0` shadows a `from math
		// import pi` the same way it does in Python. Only a name the scopes do
		// not know is worth asking the math module, or the module's own
		// globals, about.
		if (!IsDefined(symbol))
		{
			// math before the module's globals, because `from math import pi`
			// puts pi in both and math's own path has a refusal of its own for
			// a function used as a value.
			const std::string member = MathMemberNamed(symbol);
			if (!member.empty())
				return ExpressMathConstant(member, std::string());

			// A module-level constant. The writer has always given these a
			// type and never a definition, so one reaching a kernel failed at
			// NVRTC as an undefined identifier carrying the user's own name.
			if (_globalValueCallback != nullptr)
			{
				PyObject* value = _globalValueCallback(_handle, symbol.c_str());
				if (value != nullptr)
					return ExpressGlobalValue(symbol, value);
			}
		}
		// A typed array is a thing to everything but a subscript: the C++
		// variable is one, and no template outside index_helper knows the
		// declared type's name. See ExpressIndexed.
		HybType* symboltype = GetType(symbol);
		if ((symboltype != nullptr) && symboltype->IsTypedArray())
			symboltype = HybType::getthing();
		return TypedExpression::Build(symboltype, symbol);
	}
	catch (HybridPythonResult hpr)
	{
		throw hpr;
	}
}

#ifndef PYTHON_27

static const char* StmtKindName(stmt_ty s)
{
	if (s == nullptr)
		return "<null>";
	switch (s->kind)
	{
	case FunctionDef_kind:      return "FunctionDef";
	case AsyncFunctionDef_kind: return "async def";
	case ClassDef_kind:         return "class";
	case Return_kind:           return "return";
	case Delete_kind:           return "del";
	case Assign_kind:           return "assignment";
	case AugAssign_kind:        return "augmented assignment";
	case AnnAssign_kind:        return "annotated assignment";
	case For_kind:              return "for";
	case AsyncFor_kind:         return "async for";
	case While_kind:            return "while";
	case If_kind:               return "if";
	case With_kind:             return "with";
	case AsyncWith_kind:        return "async with";
	case Raise_kind:            return "raise";
	case Try_kind:              return "try";
	case Assert_kind:           return "assert";
	case Import_kind:           return "import";
	case ImportFrom_kind:       return "from ... import";
	case Global_kind:           return "global";
	case Nonlocal_kind:         return "nonlocal";
	case Expr_kind:             return "expression statement";
	case Pass_kind:             return "pass";
	case Break_kind:            return "break";
	case Continue_kind:         return "continue";
	default:                    return "<unknown statement>";
	}
}

// What kind of expression this is, in Python's own vocabulary. Refusing with
// "not implemented" and nothing else tells whoever hit it neither what to
// avoid nor what to go and write.
static const char* ExprKindName(expr_ty e)
{
	if (e == nullptr)
		return "<null>";
	switch (e->kind)
	{
	case BoolOp_kind:         return "BoolOp (and/or)";
	case BinOp_kind:          return "BinOp";
	case UnaryOp_kind:        return "UnaryOp";
	case Lambda_kind:         return "Lambda";
	case IfExp_kind:          return "IfExp (x if c else y)";
	case Dict_kind:           return "Dict literal";
	case Set_kind:            return "Set literal";
	case ListComp_kind:       return "list comprehension";
	case SetComp_kind:        return "set comprehension";
	case DictComp_kind:       return "dict comprehension";
	case GeneratorExp_kind:   return "generator expression";
	case Await_kind:          return "Await";
	case Yield_kind:          return "Yield";
	case YieldFrom_kind:      return "YieldFrom";
	case Compare_kind:        return "Compare";
	case Call_kind:           return "Call";
	case Num_kind:            return "number literal";
	case Str_kind:            return "string literal";
	case FormattedValue_kind: return "f-string placeholder";
	case JoinedStr_kind:      return "f-string";
	case Bytes_kind:          return "bytes literal";
	case NameConstant_kind:   return "None/True/False";
	case Ellipsis_kind:       return "Ellipsis";
	case Constant_kind:       return "Constant";
	case Attribute_kind:      return "attribute access";
	case Subscript_kind:      return "subscript";
	case Starred_kind:        return "starred expression";
	case Name_kind:           return "Name";
	case List_kind:           return "list literal";
	case Tuple_kind:          return "tuple literal";
	default:                  return "<unknown expression>";
	}
}

static const char* SliceKindName(slice_ty s)
{
	if (s == nullptr)
		return "<null>";
	switch (s->kind)
	{
	case Slice_kind:    return "Slice (a[i:j])";
	case ExtSlice_kind: return "ExtSlice (a[i, j])";
	case Index_kind:    return "Index";
	default:            return "<unknown subscript>";
	}
}

template <> TypedExpression Hybridizer::Express<_expr_kind::NameConstant_kind>(expr_ty expr)
{
	singleton o = expr->v.NameConstant.value;
	
	try
	{
		if (PyBool_Check(o)) {
			if (PyObject_IsTrue(o))
				return TypedExpression::Build(HybType::builtin<bool>(), "true");
			else
				return TypedExpression::Build(HybType::builtin<bool>(), "false");
		}
		else {
			throw HybridPythonResult::UNKNOWN_NAME_CONSTANT;
		}
	}
	catch (HybridPythonResult hpr)
	{
		throw hpr;
	}
}
#endif

template <> TypedExpression Hybridizer::Express<_expr_kind::Str_kind>(expr_ty expr)
{
	//char buffer[1024];
	PyObject* o = expr->v.Str.s;

	
#ifdef PYTHON_27
	std::string symbol = UNICODE_TO_STRING(o);


	std::string str = "\"";
	for (int k = 0; k < symbol.length(); ++k)
	{
		// TODO : check specials !
		if (symbol[k] == '\t') str += "\\t";
		else if (symbol[k] == '\n') str += "\\n";
		else str += symbol[k];
	}
	str += "\"";

	return TypedExpression::Build(HybType::builtin<const char*>(), str);

#else
	if (!PyUnicode_CheckExact(o))
		ThrowNotImplemented("a string literal that is not a str");

	// UTF-8, not PyUnicode_1BYTE_DATA. That gives latin-1, and only for a
	// string CPython happens to store compactly, so this used to reject
	// anything wider outright and -- worse -- copy a lone high byte straight
	// into the generated CUDA for anything latin-1 could hold. The source
	// then was not valid UTF-8, PyUnicode_FromString in GetModule returned
	// nullptr, and PyDict_SetItemString took the interpreter down with it.
	// A UTF-8 byte above 0x7F is fine in a CUDA string literal, so the bytes
	// pass through and only the characters C++ reads specially are escaped.
	Py_ssize_t length = 0;
	const char* input = PyUnicode_AsUTF8AndSize(o, &length);
	if (input == nullptr)
	{
		PyErr_Clear();
		ThrowNotImplemented();
	}

	std::string str = "\"";
	for (Py_ssize_t k = 0; k < length; ++k)
	{
		unsigned char c = (unsigned char)input[k];
		switch (c)
		{
		case '\\': str += "\\\\"; break;
		case '\"':  str += "\\\""; break;
		case '\n':  str += "\\n"; break;
		case '\r':  str += "\\r"; break;
		case '\t':  str += "\\t"; break;
		default:
			if (c < 0x20 || c == 0x7F)
			{
				// Octal, three digits: \x escapes in C++ are greedy, so
				// "\x7" followed by a digit would swallow it.
				char esc[8];
				::snprintf(esc, sizeof(esc), "\\%03o", (unsigned int)c);
				str += esc;
			}
			else
				str += (char)c;
			break;
		}
	}
	str += "\"";

	return TypedExpression::Build(HybType::builtin<const char*>(), str);
#endif
}

// The math module.
//
// Three things have to agree for math.sqrt(x) to work: this table says the
// name is mapped and what it returns, hybpython::pymath has a function of
// *exactly* that name, and a coverage case calls it. The Python name is the
// C++ name, so there is no second spelling to keep in step -- but the return
// type cannot live in the runtime, which is why the table exists at all.
//
// Directive: a row added here needs a hybpython::pymath function of the same
// name and a coverage case that calls it. The matrix is the only thing that
// checks the table against the runtime; a row with no case names a function
// nobody wrote and fails at NVRTC, inside the user's kernel, with a message
// about a namespace they have never heard of.
enum MathResult
{
	MATH_DOUBLE,
	MATH_LONG,
	MATH_BOOL,
};

struct MathFunction
{
	const char* name;
	int minargs;
	int maxargs;
	MathResult result;
};

// Only the 3.8 surface, so every row is callable on every interpreter the
// coverage matrix runs on. math.lcm, math.nextafter and math.ulp arrived in
// 3.9 and math.cbrt in 3.11; adding them would make the matrix fail on the
// older ones for a reason that has nothing to do with this code.
static const MathFunction S_MATH_FUNCTIONS[] = {
	{ "acos",      1, 1, MATH_DOUBLE },
	{ "acosh",     1, 1, MATH_DOUBLE },
	{ "asin",      1, 1, MATH_DOUBLE },
	{ "asinh",     1, 1, MATH_DOUBLE },
	{ "atan",      1, 1, MATH_DOUBLE },
	{ "atan2",     2, 2, MATH_DOUBLE },
	{ "atanh",     1, 1, MATH_DOUBLE },
	{ "ceil",      1, 1, MATH_LONG   },
	{ "copysign",  2, 2, MATH_DOUBLE },
	{ "cos",       1, 1, MATH_DOUBLE },
	{ "cosh",      1, 1, MATH_DOUBLE },
	{ "degrees",   1, 1, MATH_DOUBLE },
	{ "erf",       1, 1, MATH_DOUBLE },
	{ "erfc",      1, 1, MATH_DOUBLE },
	{ "exp",       1, 1, MATH_DOUBLE },
	{ "expm1",     1, 1, MATH_DOUBLE },
	{ "fabs",      1, 1, MATH_DOUBLE },
	{ "floor",     1, 1, MATH_LONG   },
	{ "fmod",      2, 2, MATH_DOUBLE },
	{ "gamma",     1, 1, MATH_DOUBLE },
	{ "gcd",       2, 2, MATH_LONG   },
	{ "hypot",     2, 2, MATH_DOUBLE },
	{ "isclose",   2, 2, MATH_BOOL   },
	{ "isfinite",  1, 1, MATH_BOOL   },
	{ "isinf",     1, 1, MATH_BOOL   },
	{ "isnan",     1, 1, MATH_BOOL   },
	{ "isqrt",     1, 1, MATH_LONG   },
	{ "ldexp",     2, 2, MATH_DOUBLE },
	{ "lgamma",    1, 1, MATH_DOUBLE },
	{ "log",       1, 2, MATH_DOUBLE },
	{ "log10",     1, 1, MATH_DOUBLE },
	{ "log1p",     1, 1, MATH_DOUBLE },
	{ "log2",      1, 1, MATH_DOUBLE },
	{ "pow",       2, 2, MATH_DOUBLE },
	{ "radians",   1, 1, MATH_DOUBLE },
	{ "remainder", 2, 2, MATH_DOUBLE },
	{ "sin",       1, 1, MATH_DOUBLE },
	{ "sinh",      1, 1, MATH_DOUBLE },
	{ "sqrt",      1, 1, MATH_DOUBLE },
	{ "tan",       1, 1, MATH_DOUBLE },
	{ "tanh",      1, 1, MATH_DOUBLE },
	{ "trunc",     1, 1, MATH_LONG   },
};

static const char* S_MATH_CONSTANTS[] = { "e", "inf", "nan", "pi", "tau" };

static const MathFunction* MathFunctionFor(const std::string& member)
{
	for (size_t k = 0; k < sizeof(S_MATH_FUNCTIONS) / sizeof(S_MATH_FUNCTIONS[0]); ++k)
		if (member == S_MATH_FUNCTIONS[k].name)
			return &(S_MATH_FUNCTIONS[k]);
	return nullptr;
}

static bool IsMathConstant(const std::string& member)
{
	for (size_t k = 0; k < sizeof(S_MATH_CONSTANTS) / sizeof(S_MATH_CONSTANTS[0]); ++k)
		if (member == S_MATH_CONSTANTS[k])
			return true;
	return false;
}

// HybType::builtin, not HybType::forge. forge interns a fresh HybType by name
// with no scalar index, so a forged "double" is a different pointer from the
// real one and InferType stops seeing it as a scalar -- math.sqrt(x) + 1 would
// then infer nothing.
static HybType* MathResultType(MathResult result)
{
	switch (result)
	{
	case MATH_LONG: return HybType::builtin<int64_t>();
	case MATH_BOOL: return HybType::builtin<bool>();
	default:        return HybType::builtin<double>();
	}
}

// The math module itself, if that is what the name refers to in the caller's
// globals. A module object and not the string "math", because `import math as
// m` names it m -- and because a local called math shadows it, which is why
// every caller asks IsDefined first.
static PyObject* MathModuleNamed(const std::string& name)
{
	PyObject* globals = KernelGlobals();
	if (globals == nullptr)
		return nullptr;
	PyObject* o = PyDict_GetItemString(globals, name.c_str());
	if ((o == nullptr) || !PyModule_Check(o))
		return nullptr;
	const char* modname = PyModule_GetName(o);
	if (modname == nullptr)
	{
		PyErr_Clear();
		return nullptr;
	}
	return (::strcmp(modname, "math") == 0) ? o : nullptr;
}

// `from math import sqrt` binds math's own object under a global name, so the
// same table applies. Identity against the module's dict is what settles it:
// math.pi is a plain float and carries no __module__ to ask, and matching by
// name would claim any global that happens to be called sqrt. Going through
// the dict also makes `from math import pi as PI` resolve to pi.
static std::string MathMemberNamed(const std::string& name)
{
	PyObject* globals = KernelGlobals();
	if (globals == nullptr)
		return std::string();
	PyObject* bound = PyDict_GetItemString(globals, name.c_str());
	if (bound == nullptr)
		return std::string();

	// math is built into the interpreter, so this import costs a dict lookup.
	// Held for the process: it is a borrowed reference everywhere else.
	static PyObject* mathmodule = PyImport_ImportModule("math");
	if (mathmodule == nullptr)
	{
		PyErr_Clear();
		return std::string();
	}
	PyObject* mathdict = PyModule_GetDict(mathmodule);
	if (mathdict == nullptr)
		return std::string();

	PyObject* key = nullptr;
	PyObject* value = nullptr;
	Py_ssize_t pos = 0;
	while (PyDict_Next(mathdict, &pos, &key, &value))
	{
		if ((value != bound) || !PyUnicode_CheckExact(key))
			continue;
		const std::string member = UNICODE_TO_STRING(key);
		if (member.empty() || (member[0] == '_'))
			continue;
		return member;
	}
	return std::string();
}

// Shared memory.
//
// A block's shared memory is a __shared__ declaration with a compile-time
// size, which is a statement and not an expression -- so this cannot go
// through Express(expr_ty) at all, and lives on the assignment path beside the
// list literal and the slice, which need a statement emitted ahead of them for
// the same reason.
//
// What gets written, for `buf = shared(numpy.float64, 256)`:
//
//     __shared__ double buf__cells [ 256 ] ;
//     hybpython::npview1d buf__view =
//         hybpython::npview1d::of_storage((char*)(buf__cells), 8, 256, ...);
//     hybpython::thing buf = buf__view.as_thing();
//
// Presented as a one-axis numpy array on purpose: buf[i], len(buf) and the
// whole dtype switch then serve it with no new runtime code, because a
// numpyndarray is a pointer, a stride and a length and shared memory is all
// three.

struct SharedDtype
{
	const char* numpyname;   // what numpy calls it
	const char* cppname;     // the element type to declare
	const char* code;        // the hybpython::npdtype enumerator
	int itemsize;
};

// The dtypes a kernel can hold, by their numpy names. The same set as the
// marshaller's format table, which is not an accident: both answer "what can a
// cell be", and a dtype in one and not the other would be a hole.
static const SharedDtype S_SHARED_DTYPES[] = {
	{ "float64", "double",   "hybpython::np_float64", 8 },
	{ "float32", "float",    "hybpython::np_float32", 4 },
	{ "int64",   "int64_t",  "hybpython::np_int64",   8 },
	{ "int32",   "int32_t",  "hybpython::np_int32",   4 },
	{ "int16",   "int16_t",  "hybpython::np_int16",   2 },
	{ "int8",    "int8_t",   "hybpython::np_int8",    1 },
	{ "uint64",  "uint64_t", "hybpython::np_uint64",  8 },
	{ "uint32",  "uint32_t", "hybpython::np_uint32",  4 },
	{ "uint16",  "uint16_t", "hybpython::np_uint16",  2 },
	{ "uint8",   "uint8_t",  "hybpython::np_uint8",   1 },
	{ "bool_",   "bool",     "hybpython::np_bool",    1 },
};

static const SharedDtype* SharedDtypeNamed(const std::string& name)
{
	for (size_t k = 0; k < sizeof(S_SHARED_DTYPES) / sizeof(S_SHARED_DTYPES[0]); ++k)
		if (name == S_SHARED_DTYPES[k].numpyname)
			return &(S_SHARED_DTYPES[k]);
	return nullptr;
}

// The object a global name is bound to, or null. Same question MathMemberNamed
// asks, without the identity walk: here the caller only wants to know what a
// module is.
static PyObject* GlobalNamed(const std::string& name)
{
	PyObject* globals = KernelGlobals();
	if (globals == nullptr)
		return nullptr;
	return PyDict_GetItemString(globals, name.c_str());
}

// Is this name bound to the numpy module?
static bool IsNumpyModule(const std::string& name)
{
	PyObject* o = GlobalNamed(name);
	if ((o == nullptr) || !PyModule_Check(o))
		return false;
	const char* modname = PyModule_GetName(o);
	if (modname == nullptr)
	{
		PyErr_Clear();
		return false;
	}
	return ::strcmp(modname, "numpy") == 0;
}

bool Hybridizer::IsSharedAllocation(expr_ty call)
{
	if ((call == nullptr) || (call->kind != _expr_kind::Call_kind))
		return false;
	expr_ty callee = call->v.Call.func;
	if (callee == nullptr)
		return false;

	// By identity against hybridizer.shared, not by the name the caller gave it:
	// `from hybridizer import shared as smem` is the same function, and a local
	// called shared is not.
	PyObject* bound = nullptr;
	if (callee->kind == _expr_kind::Name_kind)
	{
		const std::string name = GetNameAsString(callee);
		HybType* shadow = nullptr;
		if (IsDefined(name, &shadow))
			return false;   // a local wins, as it does in Python
		bound = GlobalNamed(name);
	}
	else if ((callee->kind == _expr_kind::Attribute_kind) &&
		(callee->v.Attribute.value->kind == _expr_kind::Name_kind))
	{
		PyObject* module = GlobalNamed(GetNameAsString(callee->v.Attribute.value));
		if ((module == nullptr) || !PyModule_Check(module))
			return false;
		const std::string attr = UNICODE_TO_STRING(callee->v.Attribute.attr);
		bound = PyObject_GetAttrString(module, attr.c_str());
		if (bound == nullptr)
		{
			PyErr_Clear();
			return false;
		}
		Py_DECREF(bound);   // borrowed from here on; the module holds it
	}
	if (bound == nullptr)
		return false;

	static PyObject* shared = nullptr;
	if (shared == nullptr)
	{
		PyObject* hybridizer = PyImport_ImportModule("hybridizer.intrinsics");
		if (hybridizer == nullptr)
		{
			PyErr_Clear();
			return false;
		}
		shared = PyObject_GetAttrString(hybridizer, "shared");
		Py_DECREF(hybridizer);
		if (shared == nullptr)
		{
			PyErr_Clear();
			return false;
		}
	}
	return bound == shared;
}

TypedExpression Hybridizer::ExpressSharedBinding(const std::string& name,
	expr_ty call, LinePrinterCallback cb)
{
	char buffer[2048];

	asdl_seq* args = call->v.Call.args;
	const int argcount = (args == nullptr) ? 0 : (int)(args->size);
	if ((argcount != 2) || (call->v.Call.keywords != nullptr &&
		call->v.Call.keywords->size != 0))
		ThrowNotImplemented("shared() with anything but two positional "
			"arguments: the element type and a literal count");

	// -- the element type, read off the AST rather than evaluated. numpy.float64
	//    is a type object, and its *name* is what decides the declaration.
	expr_ty dtype = (expr_ty)(args->elements[0]);
	if ((dtype->kind != _expr_kind::Attribute_kind) ||
		(dtype->v.Attribute.value->kind != _expr_kind::Name_kind) ||
		!IsNumpyModule(GetNameAsString(dtype->v.Attribute.value)))
		ThrowNotImplemented("shared() whose element type is not written as "
			"numpy.<type>; a name bound to a dtype earlier cannot be read here");
	const std::string dtypename = UNICODE_TO_STRING(dtype->v.Attribute.attr);
	const SharedDtype* cell = SharedDtypeNamed(dtypename);
	if (cell == nullptr)
		ThrowNotImplemented("shared memory of numpy." + dtypename +
			", which is not a dtype a kernel can hold");

	// -- the count, which has to be a literal
	expr_ty count = (expr_ty)(args->elements[1]);
	if (count->kind != _expr_kind::Num_kind)
		ThrowNotImplemented("shared() with a count that is not an integer "
			"literal; __shared__ needs its size when the kernel is generated, "
			"not when it is launched");
	TypedExpression n = ExpressNumericObject(count->v.Num.n);
	if (n._type != HybType::builtin<int64_t>())
		ThrowNotImplemented("shared() with a count that is not an integer");
	// The literal arrives as hybpython::pylong(256LL); the array bound wants
	// the digits. Reading them off the Python object is the one place that can.
	const long long cells = PyLong_AsLongLong(count->v.Num.n);
	if (PyErr_Occurred() != nullptr)
	{
		PyErr_Clear();
		ThrowNotImplemented("shared() with a count outside the range of a "
			"64-bit integer");
	}
	if (cells <= 0)
		ThrowNotImplemented("shared() with a count of " +
			std::to_string(cells) + "; it has to be positive");

	// -- three statements, named after the variable so two in one kernel cannot
	//    collide
	const std::string cellsname = name + "__cells";
	const std::string viewname = name + "__view";

	if (_dialect->blockParameters != nullptr)
	{
		// In the block's arena, where every thread of the block finds the
		// same cells; the view over them is each thread's own.
		const unsigned at = TakeArena(_groupArena, (unsigned)(cell->itemsize * cells));
		::snprintf(buffer, 2048, "hyb_global %s* %s = &hybpy_group_slot<%s>(%s, %u) ;",
			cell->cppname, cellsname.c_str(), cell->cppname, _dialect->contextArgument, at);
		cb(_handle, buffer);
		cb(_handle, ArenaView(viewname).c_str());
		::snprintf(buffer, 2048,
			"%s = hybpython::npview1d::of_storage( (hyb_global char*)(%s) , %d , %lld , %s ) ;",
			viewname.c_str(), cellsname.c_str(), cell->itemsize, cells, cell->code);
		cb(_handle, buffer);
	}
	else
	{
		::snprintf(buffer, 2048, "%s %s %s [ %lld ] ;",
			_dialect->sharedQualifier, cell->cppname, cellsname.c_str(), cells);
		cb(_handle, buffer);

		::snprintf(buffer, 2048,
			"hybpython::npview1d %s = hybpython::npview1d::of_storage"
			"( (char*)(%s) , %d , %lld , %s ) ;",
			viewname.c_str(), cellsname.c_str(), cell->itemsize, cells, cell->code);
		cb(_handle, buffer);
	}

	// Typed, since the element type is written right there in the call: a
	// subscript of the buffer is then a load and a store of that type, as it
	// is for a parameter annotated NDArray[...]. The variable is declared a
	// thing all the same; the assignment that called this sees to that.
	return TypedExpression::Build(HybType::typedarray(cell->cppname), viewname + ".as_thing()");
}

TypedExpression Hybridizer::ExpressMathCall(const std::string& member,
	const std::vector<TypedExpression>& params)
{
	ThrowIfRefused("math." + member);
	const MathFunction* fn = MathFunctionFor(member);
	if (fn == nullptr)
	{
		if (IsMathConstant(member))
			ThrowNotImplemented("calling math." + member + ", which is a constant");
		ThrowNotImplemented("math." + member + ", which is not mapped to a device function");
	}

	const int n = (int)(params.size());
	if ((n < fn->minargs) || (n > fn->maxargs))
	{
		std::string takes = std::to_string(fn->minargs);
		if (fn->maxargs != fn->minargs)
			takes += " or " + std::to_string(fn->maxargs);
		ThrowNotImplemented("math." + member + " with " + std::to_string(n) +
			" arguments; it takes " + takes + " here");
	}

	// The argument types are named rather than deduced, the way index_helper
	// and binary_op are named everywhere else in this file. Deduction looks
	// like it would do, and it does for a local -- but a[i] comes out of
	// index_helper::get as a pythonview<thing>, not a thing, so sqrt deduced
	// T = pythonview<thing> and there is no cast<double, pythonview<thing>>.
	// Naming the type puts the view's implicit conversion at the call instead.
	//
	// No cast is emitted on top of that: every pymath function takes its
	// argument through cast<double, T>, so an int, a pylong and a thing all
	// arrive without the call site having to know which it is.
	std::string line = "hybpython::pymath::" + member + " < ";
	for (int k = 0; k < n; ++k)
	{
		if (k != 0)
			line += " , ";
		line += params[k]._type->_name;
	}
	line += " > ( ";
	for (int k = 0; k < n; ++k)
	{
		if (k != 0)
			line += " , ";
		line += params[k]._value;
	}
	line += " ) ";

	return TypedExpression::Build(MathResultType(fn->result), line);
}

// A module-level name read inside a kernel.
//
// The value is folded in as a literal, which fixes it at the moment the kernel
// is transcoded rather than at the moment it is launched. Python reads a global
// when the line runs, so the two differ if the module rebinds the name between
// processfunction and launch -- transcoding again picks up the new value, and
// there is no cache in the way. The faithful alternative is a __constant__ per
// global uploaded at every launch, which is a change to the module assembly and
// the launch path, not to this function.
TypedExpression Hybridizer::ExpressGlobalValue(const std::string& symbol,
	PyObject* value)
{
	if (PyBool_Check(value) || PyLong_Check(value) || PyFloat_Check(value))
		return ExpressNumericObject(value);

	// Anything else used to reach NVRTC as a bare identifier. Saying what it is
	// bound to, and what to do instead, is the whole improvement for these.
	const char* kind = ((value->ob_type != nullptr) && (value->ob_type->tp_name != nullptr))
		? value->ob_type->tp_name : "?";
	ThrowNotImplemented("the module-level '" + symbol + "', which is a " + kind +
		"; only a number can be folded into a kernel, so pass it as an argument");
}

TypedExpression Hybridizer::ExpressMathConstant(const std::string& member,
	const std::string& shown)
{
	if (!IsMathConstant(member))
	{
		if (MathFunctionFor(member) != nullptr)
			ThrowNotImplemented(shown + member +
				" used as a value; a device function has no address here, so call it");
		ThrowNotImplemented(shown + member + ", which is not mapped to a device constant");
	}
	// The digits live in the runtime, so pi has one home.
	return TypedExpression::Build(HybType::builtin<double>(),
		"hybpython::pymath::" + member + " ( )");
}

template <> TypedExpression Hybridizer::Express < _expr_kind::Call_kind >(expr_ty expr)
{
	// Before the arguments are expressed, not after. shared() anywhere but
	// the right-hand side of an assignment to a plain name is refused: the
	// declaration it stands for has to be emitted as a statement ahead of
	// whatever uses it, and the assignment path is the only caller that knows
	// where the current statement begins -- the same restriction a list
	// literal and a slice have. Falling through instead would try to
	// transcode the Python body of hybridizer.shared and fail somewhere that
	// explains nothing.
	//
	// The position is the point. This sat below the argument loop at first,
	// and `shared(numpy.float64, 4)[0]` then failed while expressing its
	// first argument -- reporting that numpy is a module and cannot be
	// folded into a kernel, which is true and has nothing to do with what
	// was wrong.
	if (IsSharedAllocation(expr))
		ThrowNotImplemented("shared() anywhere but the right-hand side of an "
			"assignment to a plain name, which is the only place a __shared__ "
			"declaration can be put");

	std::string returnType;

	// TODO : support keywords ??

	asdl_seq* args = expr->v.Call.args;
	int argcount = args == nullptr ? 0 : (int)args->size;
	asdl_seq* keywords = expr->v.Call.keywords;
	const int kwcount = (keywords == nullptr) ? 0 : (int)(keywords->size);

	std::vector<TypedExpression> params;
	std::vector<const char*> paramTypes;

	for (int k = 0; k < argcount; ++k)
	{
		TypedExpression te = Express((expr_ty)args->elements[k]);
		params.push_back(te);
		paramTypes.push_back(params[k]._type->_name.c_str()); // te will be destroyed by the time we iterate, hence _name.c_str()
	}

	if (kwcount != 0)
	{
		// C++ has positions and nothing else, so each keyword is resolved to
		// the slot its name occupies in the callee's parameter list. They used
		// to be read off the AST and dropped, which emitted a call with fewer
		// arguments than the callee declares and made NVRTC complain about the
		// callee.
		expr_ty callee = expr->v.Call.func;
		if (callee->kind != _expr_kind::Name_kind)
			ThrowNotImplemented("a keyword argument on a call that is not to a plain name");
		const std::string calleename = GetNameAsString(callee);
		if (IsBuiltinFunc(calleename))
			// min(a, b=...) and friends: the builtins are mapped to C++ names
			// whose parameters have no Python names to match against.
			ThrowNotImplemented("a keyword argument to the builtin " + calleename);

		std::vector<TypedExpression> byslot(params);
		std::vector<bool> filled(params.size(), true);

		for (int k = 0; k < kwcount; ++k)
		{
			keyword_ty kw = (keyword_ty)(keywords->elements[k]);
			if ((kw == nullptr) || (kw->arg == nullptr))
				// f(**d): the names are not known until run time.
				ThrowNotImplemented("**kwargs at a call site");
			const std::string kwname = UNICODE_TO_STRING(kw->arg);

			int slot = -1;
			for (int p = 0; ; ++p)
			{
				const char* pname = _parameterNameCallback(_handle, calleename.c_str(), p);
				if (pname == nullptr)
					break;
				if (kwname == pname)
				{
					slot = p;
					break;
				}
			}
			if (slot < 0)
				ThrowNotImplemented("the keyword argument '" + kwname + "', which " +
					calleename + " does not declare");
			if ((slot < (int)(filled.size())) && filled[slot])
				ThrowNotImplemented("'" + kwname + "' given twice, once by position and once by keyword");

			if (slot >= (int)(byslot.size()))
			{
				byslot.resize(slot + 1);
				filled.resize(slot + 1, false);
			}
			byslot[slot] = Express(kw->value);
			filled[slot] = true;
		}

		// A gap means a parameter was skipped over, and filling it would need
		// the callee's default value here -- which this does not have, since
		// the callee may not have been transcoded yet. The C++ defaults cover
		// a trailing run, not a hole.
		for (int p = 0; p < (int)(filled.size()); ++p)
		{
			if (filled[p])
				continue;
			const char* pname = _parameterNameCallback(_handle, calleename.c_str(), p);
			ThrowNotImplemented(std::string("a keyword argument that skips over '") +
				((pname == nullptr) ? "?" : pname) + "' -- pass it by position");
		}

		params = byslot;
		paramTypes.clear();
		for (size_t p = 0; p < params.size(); ++p)
			paramTypes.push_back(params[p]._type->_name.c_str());
		argcount = (int)(params.size());
	}

	// A call into the math module, taken before the builtins and before the
	// writer is asked for a return type. `math` is not a symbol the writer has
	// ever heard of, so expressing the attribute's value threw
	// UNKNOWN_SYMBOL_TYPE and math.sqrt(x) failed with a diagnostic that named
	// neither math nor sqrt.
	//
	// Before the builtins on purpose: `from math import pow` shadows the
	// builtin pow, and math.pow is a different function -- it converts to float
	// first and has no three-argument modular form.
	{
		expr_ty callee = expr->v.Call.func;
		std::string member;
		HybType* shadow = nullptr;
		if ((callee->kind == _expr_kind::Attribute_kind) &&
			(callee->v.Attribute.value->kind == _expr_kind::Name_kind))
		{
			const std::string base = GetNameAsString(callee->v.Attribute.value);
			// IsDefined first: a local called math shadows the module, exactly
			// as it does in Python.
			if (!IsDefined(base, &shadow) && (MathModuleNamed(base) != nullptr))
				member = UNICODE_TO_STRING(callee->v.Attribute.attr);
		}
		else if (callee->kind == _expr_kind::Name_kind)
		{
			const std::string base = GetNameAsString(callee);
			if (!IsDefined(base, &shadow))
				member = MathMemberNamed(base);
		}

		if (!member.empty())
			return ExpressMathCall(member, params);
	}

	std::vector<const char*> expectedArgTypes = paramTypes ;

	TypedExpression func;
	{
		char buffer[1024];
		auto tmp = expr->v.Call.func;
		if (tmp->kind == _expr_kind::Name_kind) {
			std::string funcName = GetNameAsString(tmp);

			const char** pt0 = expectedArgTypes.size() > 0 ? &(expectedArgTypes[0]) : nullptr;
			// argcount, not args->size: a keyword argument has been moved into a
			// positional slot by now, so the AST's positional count is too small.
			const int nbargs = argcount;

			// A lambda bound to a local name. Its return type was recorded where
			// it was built, because a C++ lambda's type is unnameable and the
			// writer has never heard of the symbol -- asking it would throw.
			HybType* localret = GetLocalCallableReturnType(funcName);
			HybType* funcType;
			if (localret != nullptr)
			{
				returnType = localret->_name;
				// Its parameters are all thing, by construction. Without this
				// the arguments would be passed unconverted, and thing's
				// constructors are explicit.
				for (size_t p = 0; p < expectedArgTypes.size(); ++p)
					expectedArgTypes[p] = HybType::getthing()->_name.c_str();
			}
			else if (IsDefined(funcName, &funcType))
			{
				if (funcType == HybType::builtinfunction())
					returnType = _functionReturnTypeCallback(_handle, funcName.c_str(), nbargs, pt0);
				else if (funcType == HybType::getthing())
					returnType = HybType::getthing()->_name.c_str();
				else
					returnType = _functionReturnTypeCallback(_handle, funcName.c_str(), nbargs, pt0);
			}
			else
				returnType = _functionReturnTypeCallback(_handle, funcName.c_str(), nbargs, pt0);

			func = TypedExpression::Build(HybType::forge(returnType), funcName);
		}
		else {
			// Anything that is not a Name was read as an Attribute, through the
			// union, without checking. (lambda v: v)(1.0) therefore reinterpreted
			// the lambda's argument list as an expression and followed it, which
			// is a crash rather than a diagnostic.
			if (tmp->kind != _expr_kind::Attribute_kind)
				ThrowNotImplemented(std::string("calling ") + ExprKindName(tmp) +
					" directly; bind it to a name first");

			TypedExpression value = Express(tmp->v.Attribute.value);
			std::string attribute = UNICODE_TO_STRING(tmp->v.Attribute.attr);

			std::string attributeType = GetAttributeType(value._type, attribute)->_name;

			::snprintf(buffer, 1024, "%s.%s", value._value.c_str(), attribute.c_str());

			func = TypedExpression::Build(HybType::forge(attributeType), buffer);
			returnType = func._type->_name;
			expectedArgTypes = paramTypes;
		}
	}

	std::string callLine;
	// is it an intrinsic ?
	std::string intrinsic;
	Hybridizer::IntrinsicKind kind = IsIntrinsic(expr->v.Call.func, &intrinsic);
	if (kind == Hybridizer::IntrinsicKind::INTRINSIC_CONSTANT)
	{
		return TypedExpression::Build(HybType::forge(returnType), intrinsic);
	}
	else if (kind == Hybridizer::IntrinsicKind::INTRINSIC_FUNCTION)
	{
		callLine = intrinsic;
	} 
	else 
	{
#ifndef PYTHON_27
		HybType* sType = this->GetType(func._value);
		// is func a local symbol ? => Don't use symbol mapping
		if ((sType == HybType::forge("function")) || 
			(sType == HybType::forge("builtinfunction")))
			callLine = GetCallSymbolMapping(func._value); 
		else
			callLine = func._value;
#else
		callLine = GetCallSymbolMapping(func._value);
#endif
	}

	callLine += " ( ";
	// A generated function -- its holder's static call -- takes the thread
	// context first, where the target has one.
	const std::string holdercall = "::call";
	const bool generated = (callLine.size() > holdercall.size() + 3) &&
		(callLine.compare(callLine.size() - holdercall.size() - 3, holdercall.size(), holdercall) == 0);
	if (generated && (_dialect->contextArgument != nullptr))
	{
		callLine += _dialect->contextArgument;
		if (argcount != 0)
			callLine += " , ";
	}
	for (int k = 0; k < argcount; ++k)
	{
		if (k != 0) callLine += " , ";
		if (::strcmp(expectedArgTypes[k], paramTypes[k]) != 0)
			callLine += "hybpython::cast<" + std::string(expectedArgTypes[k]) + "," + std::string(paramTypes[k]) + ">::from (" + params[k]._value + ")";
		else
			callLine += params[k]._value;
	}
	callLine += " ) ";

	/*
	const char** pt0 = paramTypes.size() > 0 ? &(paramTypes[0]) : nullptr;
	std::string returntype = func._type->_name;
	std::string funcname = func._value;
	if (funcname == "print")
		returntype = "void";
	else if (funcname == "float")
		returntype = "double";
		*/

	return TypedExpression::Build(HybType::forge(returnType), callLine);
}

HybType* Hybridizer::GetAttributeType(HybType* type, std::string attribute)
{
// check if type is intrinsic type
	std::string intrinName;
	// if type => probably an intrinsic
	IntrinsicKind isintrin = IsIntrinsic(type->_name, &intrinName);
	if (isintrin == IntrinsicKind::INTRINSIC_TYPE)
	{
		PyObject* globals = KernelGlobals();
		if (globals == nullptr)
			throw HybridPythonResult::CANNOT_ACCESS_GLOBALS_DICT;
		PyObject* typeobj = PyDict_GetItemString(globals, type->_name.c_str());
		if (typeobj == nullptr)
			throw HybridPythonResult::CANNOT_FIND_TYPE;
		// look for annotations -- access type
		PyObject* annotations = PyObject_GetAttrString(typeobj, "__annotations__");
		PyObject* attrtype = PyDict_GetItemString(annotations, attribute.c_str());
		if (attrtype != nullptr)
		{
			// attrtype is a type =>
			if (!PyType_Check(attrtype))
				throw HybridPythonResult::CANNOT_FIND_TYPE_ANNOTATION;
			PyObject* name = PyObject_GetAttrString(attrtype, "__qualname__");
			if( !PyUnicode_Check(name))
				throw HybridPythonResult::CANNOT_FIND_TYPE_ANNOTATION;
			std::string attrtypename = UNICODE_TO_STRING(name);
			return HybType::forge(attrtypename);
		}
		else
			throw HybridPythonResult::UNDEFINED_ATTRIBUTE_TYPE_IN_INTRINSIC;
	}
	const char* at = _attributeTypeCallback(_handle, type->_name.c_str(), attribute.c_str());
	if (at == nullptr)
		throw HybridPythonResult::UNKNOWN_ATTRIBUTE_TYPE;

	return HybType::forge(at);
}

HybType* Hybridizer::GetAttributeSetterType(HybType* type, std::string attribute, HybType* rht)
{
	const char* ast = _attributeSetterTypeCallback(_handle, type->_name.c_str(), attribute.c_str(), rht->_name.c_str());
	if (ast == nullptr)
		throw HybridPythonResult::UNKNOWN_ATTRIBUTE_TYPE;

	return HybType::forge(ast);
}

template <> TypedExpression Hybridizer::Express < _expr_kind::Attribute_kind >(expr_ty expr)
{
	char buffer[1024];

	// math.pi and the rest of the constants, before the value is expressed:
	// `math` is not a symbol, so Express on its Name throws before the
	// attribute is ever looked at.
	if (expr->v.Attribute.value->kind == _expr_kind::Name_kind)
	{
		const std::string base = GetNameAsString(expr->v.Attribute.value);
		HybType* shadow = nullptr;
		if (!IsDefined(base, &shadow) && (MathModuleNamed(base) != nullptr))
			return ExpressMathConstant(UNICODE_TO_STRING(expr->v.Attribute.attr), base + ".");
	}

	TypedExpression value = Express(expr->v.Attribute.value);
	std::string attribute = UNICODE_TO_STRING(expr->v.Attribute.attr);

		std::string attributeType;

	// accessing static data => value._type == "type"
	if (value._type == HybType::forge("type"))
	{
		// type name is the value
		attributeType = GetAttributeType(HybType::forge(value._value), attribute)->_name;
	} else {
		attributeType = GetAttributeType(value._type, attribute)->_name;
	}

	std::string intrinsicName;
	Hybridizer::IntrinsicKind intrin = IsIntrinsic(value._value, &intrinsicName);

	// The declared C++ name, not the Python one: they only coincide for
	// threadIdx and its siblings.
	if (intrin == Hybridizer::IntrinsicKind::INTRINSIC_TYPE)
		::snprintf(buffer, 1024, "%s.%s", intrinsicName.c_str(), attribute.c_str());
	else
		::snprintf(buffer, 1024, "%s.get_attribute<%s>(\"%s\")", value._value.c_str(), attributeType.c_str(), attribute.c_str());


	return TypedExpression::Build(HybType::forge(attributeType), buffer);
}

template <> TypedExpression Hybridizer::Express < _expr_kind::BoolOp_kind >(expr_ty expr)
{
	char buffer[1024];
	auto op = expr->v.BoolOp.op;
	assert(expr->v.BoolOp.values->size == 2);
	switch (op) 
	{
		case boolop_ty::And:
			::sprintf(buffer, "(%s) && (%s)", Express((expr_ty) (expr->v.BoolOp.values->elements[0]))._value.c_str(), Express((expr_ty)(expr->v.BoolOp.values->elements[1]))._value.c_str());
			break;
		case boolop_ty::Or:
			::sprintf(buffer, "(%s) || (%s)", Express((expr_ty)(expr->v.BoolOp.values->elements[0]))._value.c_str(), Express((expr_ty)(expr->v.BoolOp.values->elements[1]))._value.c_str());
			break;
	}
	return TypedExpression::Build(HybType::builtin<bool>(), buffer);
}

template <> TypedExpression Hybridizer::Express < _expr_kind::IfExp_kind >(expr_ty expr)
{
	char buffer[1024];

	TypedExpression body = Express(expr->v.IfExp.body);
	expr_ty func = expr->v.IfExp.test;
	if (expr->v.IfExp.orelse == nullptr)
	{
		::snprintf(buffer, 1024, "(%s) ? (%s) : hybridpython::buildnone()", Express(func)._value.c_str(), body._value.c_str());
		return TypedExpression::Build(HybType::getthing(), buffer);
	}
	else {
		TypedExpression orelse = Express(expr->v.IfExp.orelse);
		HybType* inferred = InferType(InferrenceKind::ENCLOSING, body._type, orelse._type);
		// get cast
		int offset = ::snprintf(buffer, 1024, "hybpython::ternary <%s> (%s , ", inferred->_name.c_str(), Express(func)._value.c_str());
		if (body._type != inferred)
			offset += ::snprintf(buffer + offset, 1024 - offset, "hybpython::cast <%s,%s>::from (%s)", inferred->_name.c_str(), body._type->_name.c_str(), body._value.c_str());
		else
			offset += ::snprintf(buffer + offset, 1024 - offset, "%s", body._value.c_str());
		offset += ::snprintf(buffer + offset, 1024 - offset, " , ");
		if (orelse._type != inferred)
			offset += ::snprintf(buffer + offset, 1024 - offset, "hybpython::cast <%s,%s>::from (%s)", inferred->_name.c_str(), orelse._type->_name.c_str(), orelse._value.c_str());
		else
			offset += ::snprintf(buffer + offset, 1024 - offset, "%s", orelse._value.c_str());
		offset += ::snprintf(buffer + offset, 1024 - offset, ")");

		return TypedExpression::Build(inferred, buffer);
	}
}

// Is writing this expression twice the same as writing it once? Only used for
// the middle operands of a chained comparison, where the generated C++ has to
// mention each of them in two links.
static bool IsSafeToRepeat(expr_ty e)
{
	if (e == nullptr)
		return false;

	switch (e->kind)
	{
	case _expr_kind::Name_kind:
	case _expr_kind::Num_kind:
	case _expr_kind::Str_kind:
	case _expr_kind::Bytes_kind:
	case _expr_kind::NameConstant_kind:
		return true;
	case _expr_kind::Attribute_kind:
		// threadIdx.x and friends; the base has to be repeatable too.
		return IsSafeToRepeat(e->v.Attribute.value);
	case _expr_kind::UnaryOp_kind:
		return IsSafeToRepeat(e->v.UnaryOp.operand);
	case _expr_kind::BinOp_kind:
		return IsSafeToRepeat(e->v.BinOp.left) && IsSafeToRepeat(e->v.BinOp.right);
	default:
		// Calls obviously not. Subscripts deliberately not either: reading the
		// same cell twice is not the same thing on a GPU, where another thread
		// may write between the two reads.
		return false;
	}
}

template <> TypedExpression Hybridizer::Express < _expr_kind::Compare_kind >(expr_ty expr)
{
	char buffer[1024];

	expr_ty left = expr->v.Compare.left;
	asdl_int_seq* ops = expr->v.Compare.ops;
	asdl_seq* comparators = expr->v.Compare.comparators;

	if (ops->size != comparators->size || ops->size == 0)
		ThrowNotImplemented();

	// One comparison per operator, joined with &&. The runtime's compare_op
	// takes a single operator and exactly two operands, so a chain has to be
	// built here; what used to be emitted instead gave the first functor no
	// template arguments and the second all of them, which was not valid C++
	// for any chain longer than one link. A single comparison, the only case
	// anyone had tried, happened to come out right.
	//
	// Python evaluates each middle operand once; this writes it into two
	// links. Equivalent only when repeating it has no consequence, so an
	// operand where it might is refused rather than silently doubled.
	for (int k = 0; k + 1 < ops->size; ++k)
	{
		expr_ty middle = (expr_ty)(comparators->elements[k]);
		if (!IsSafeToRepeat(middle))
			ThrowNotImplemented(std::string("a chained comparison whose middle operand is ") +
				ExprKindName(middle) + ", which cannot be written twice");
	}

	std::string result;
	TypedExpression lhs = Express(left);

	for (int k = 0; k < ops->size; ++k)
	{
		TypedExpression rhs = Express((expr_ty)(comparators->elements[k]));
		std::string functor = ExpressCompareOpFunctor((cmpop_ty)((*ops).elements[k]));

		::snprintf(buffer, 1024,
			"hybpython::compare_op<%s<%s , %s>>::compare <%s , %s> ( %s , %s )",
			functor.c_str(),
			lhs._type->_name.c_str(), rhs._type->_name.c_str(),
			lhs._type->_name.c_str(), rhs._type->_name.c_str(),
			lhs._value.c_str(), rhs._value.c_str());

		if (k != 0)
			result += " && ";
		result += buffer;

		lhs = rhs;
	}

	if (ops->size > 1)
		result = "( " + result + " )";

	return TypedExpression::Build(HybType::builtin<bool>(), result);
}

TypedExpression Hybridizer::ExpressIndexed(expr_ty value)
{
	TypedExpression res = Express(value);
	if ((value != nullptr) && (value->kind == _expr_kind::Name_kind))
	{
		// The scopes only: a parameter is defined there, and a typed array is
		// always a parameter.
		HybType* declared = nullptr;
		if (IsDefined(GetNameAsString(value), &declared) && (declared != nullptr) &&
			declared->IsTypedArray())
			res._type = declared;
	}
	return res;
}

const char* Hybridizer::IndexedTypeName(const TypedExpression& value, const TypedExpression& index)
{
	if (value._type->IsTypedArray())
		return value._type->TypedArrayElement()->_name.c_str();
	return _indexerTypeCallback(_handle, value._type->_name.c_str(), index._type->_name.c_str());
}

HybType* Hybridizer::GetElementType(HybType* type)
{
	if (type->IsTypedArray()) return type->TypedArrayElement();
	if (type == HybType::getthing()) return HybType::getthing();
	if (type == HybType::forge("list")) return HybType::getthing();
	if (type == HybType::forge("tuple")) return HybType::getthing();
	ThrowNotImplemented();
}

// out[i, j]. 3.9 deleted ExtSlice, so a multi-axis subscript arrives as an
// index whose value is a plain Tuple; this is the one place that takes it
// apart, for both reading and writing. Returns nullptr when the subscript is
// not a tuple, which is the one-axis case the callers handle themselves.
static asdl_seq* MultiAxisIndex(slice_ty slice)
{
	if ((slice == nullptr) || (slice->kind != _slice_kind::Index_kind))
		return nullptr;
	expr_ty value = slice->v.Index.value;
	if ((value == nullptr) || (value->kind != _expr_kind::Tuple_kind))
		return nullptr;
	return value->v.Tuple.elts;
}

// Two or more axes, which is what a tuple index means. There is no upper bound
// here on purpose: the rank a kernel can actually be handed is capped in one
// place, MAX_NUMPY_DIM in the marshaller, and a subscript of more axes than any
// array has traps on the rank check rather than needing a second copy of that
// constant to live here.
//
// a[i,] is refused rather than treated as a[i]: Python does read them the same
// way, and writing the one-element tuple is far more likely to be a typo than
// an intention.
static int CheckAxes(asdl_seq* elts)
{
	const int n = (elts == nullptr) ? 0 : (int)(elts->size);
	if (n < 2)
	{
		char detail[128];
		::snprintf(detail, 128, "a subscript whose index is a tuple of %d; write a[i]", n);
		ThrowNotImplemented(detail);
	}
	return n;
}

// numpy raises IndexError for a float index, and so must a kernel -- but a
// kernel cannot raise, so this is refused when it is transcoded, which is the
// one moment a message can still reach the user. Left alone, a double index
// on one axis failed in NVRTC with "expression must have integral or unscoped
// enum type" deep in hybpython.cuh, naming neither the kernel nor the index,
// and on two axes it compiled and silently truncated: a[x, 0] = v with x = 0.7
// wrote a[0, 0].
//
// Only a type known now can be refused now. An index typed thing -- anything
// read from an array or passed in unannotated -- holds an int or a float only
// at run time, and py_index_of traps on the float; that is the best a kernel
// can do for it. bool is an integer here, as in Python, where True is 1.
static void CheckIndexType(const TypedExpression& index)
{
	if (index._type->ScalarIndex() < 2)
		return;
	const char* python = (index._type->ScalarIndex() == 3) ? "complex" : "float";
	throw new PythonException(HybridPythonResult::INVALID_ARGUMENT,
		std::string("an array index of type ") + python + " (" + index._type->_name +
		"); as in numpy, only integers are valid indices -- convert it with int(), "
		"or use // where / made it a float");
}

static void CheckIndexTypes(const std::vector<TypedExpression>& axes)
{
	for (const TypedExpression& axis : axes)
		CheckIndexType(axis);
}

// Every index of a tuple subscript, expressed once. Returned rather than
// joined here because the caller needs the first one's type for the element
// type callback, and expressing it a second time to get it would evaluate it
// twice.
std::vector<TypedExpression> Hybridizer::ExpressAxes(asdl_seq* elts)
{
	std::vector<TypedExpression> res;
	const int n = (int)(elts->size);
	for (int k = 0; k < n; ++k)
		res.push_back(Express((expr_ty)(elts->elements[k])));
	return res;
}

// The same list twice over, as the comma-separated types and values that
// indexn_helper's template arguments and call arguments need.
static void JoinAxes(const std::vector<TypedExpression>& axes,
	std::string* types, std::string* values)
{
	for (size_t k = 0; k < axes.size(); ++k)
	{
		if (k != 0)
		{
			*types += ", ";
			*values += " , ";
		}
		*types += axes[k]._type->_name;
		*values += axes[k]._value;
	}
}

template <> TypedExpression Hybridizer::Express < _expr_kind::Subscript_kind >(expr_ty expr)
{
	char buffer[1024];

	slice_ty slice = expr->v.Subscript.slice;

	switch (slice->kind)
	{
	case _slice_kind::Index_kind:
	{
		asdl_seq* axes = MultiAxisIndex(slice);
		if (axes != nullptr)
		{
			CheckAxes(axes);
			std::vector<TypedExpression> idx = ExpressAxes(axes);
			CheckIndexTypes(idx);
			std::string itypes, ivalues;
			JoinAxes(idx, &itypes, &ivalues);
			TypedExpression value = ExpressIndexed(expr->v.Subscript.value);
			// The element type is asked for with the first axis's index type.
			// The callback reads neither of its arguments and hands back thing,
			// so there is nothing better to pass and nothing worse either.
			const char* indexType = IndexedTypeName(value, idx[0]);
			::snprintf(buffer, 1024,
				"hybpython::indexn_helper<%s, %s, %s>::get(%s, %s)",
				value._type->_name.c_str(), indexType, itypes.c_str(),
				value._value.c_str(), ivalues.c_str());
			return TypedExpression::Build(HybType::forge(indexType), buffer);
		}

		TypedExpression index = Express(slice->v.Index.value);
		CheckIndexType(index);
		// A dynamically typed index counts: index_helper is templated on the
		// index type and the runtime's np_at<thing> resolves it, which is why
		// the assignment path -- which never asked this question -- has always
		// accepted one. So `a[n + i] = v` worked and `v = a[n + i]` did not,
		// for any index derived from a kernel parameter, since a parameter is a
		// thing. IsScalar is false for a thing, and the IsString below then
		// threw a bare NOT_IMPLEMENTED from inside the predicate.
		if (index._type->IsScalar() || (index._type == HybType::getthing()))
		{
			TypedExpression value = ExpressIndexed(expr->v.Subscript.value);
			const char* indexType = IndexedTypeName(value, index);
			::snprintf(buffer, 1024, "hybpython::index_helper<%s, %s, %s>::get(%s, %s)",
				value._type->_name.c_str(), index._type->_name.c_str(), indexType, 
				value._value.c_str(), index._value.c_str());
			return TypedExpression::Build(HybType::forge(indexType), buffer);
		}
		else if (index._type->IsString())
		{
			TypedExpression value = Express(expr->v.Subscript.value);
			std::string attrname = index._value;
			attrname = attrname.substr(1, attrname.length() - 2);
			HybType* attrtype = GetAttributeType(value._type, attrname);
			::snprintf(buffer, 1024, "%s . get_attribute < %s > ( \"%s\" )", value._value.c_str(), attrtype->_name.c_str(), attrname.c_str());
			return TypedExpression::Build(attrtype, buffer);
		}
		else
			ThrowNotImplemented(std::string("subscript index of type ") + index._type->_name);
	}
	case _slice_kind::Slice_kind:
		ThrowNotImplemented("a slice anywhere but the right-hand side of an assignment "
			"to a plain name, which is the only place its view can be declared");
	default:
		ThrowNotImplemented(SliceKindName(slice));
	}
}


/*
typedef enum _operator { Add=1, Sub=2, Mult=3, MatMult=4, Div=5, Mod=6, Pow=7,
						 LShift=8, RShift=9, BitOr=10, BitXor=11, BitAnd=12,
						 FloorDiv=13 } operator_ty;
*/
/*
 Add = 1,
		Sub = 2,
		Mult = 3,
		Div = 4,
		Mod = 5,
		Pow = 6,
		LShift = 7,
		RShift = 8,
		BitOr = 9,
		BitXor = 10,
		BitAnd = 11,
		FloorDiv = 12
*/

#ifdef PYTHON_27
static const char* S_BINARY_OPERATOR_FUNCTORS[] = {
		0,
		"hybpython::binaryops::add",
		"hybpython::binaryops::sub",
		"hybpython::binaryops::mul",
		"hybpython::binaryops::div",
		"hybpython::binaryops::mod",
		"hybpython::binaryops::pow",
		"hybpython::binaryops::lshift",
		"hybpython::binaryops::rshift",
		"hybpython::binaryops::bitOr",
		"hybpython::binaryops::bitXor",
		"hybpython::binaryops::bitAnd",
		"hybpython::binaryops::floordiv",
};


// TODO : verify this !!!
static const char* S_ASSIGN_OPERATOR_FUNCTORS[] = {
		0,
		"hybpython::assignops::add",
		"hybpython::assignops::sub",
		"hybpython::assignops::mul",
		"hybpython::assignops::div",
		"hybpython::assignops::mod",
		"hybpython::assignops::pow",
		"hybpython::assignops::lshift",
		"hybpython::assignops::rshift",
		"hybpython::assignops::bitOr",
		"hybpython::assignops::bitXor",
		"hybpython::assignops::bitAnd",
		"hybpython::assignops::floordiv",
};
#else

static const char* S_BINARY_OPERATOR_FUNCTORS[] = {
		0,
		"hybpython::binaryops::add",
		"hybpython::binaryops::sub",
		"hybpython::binaryops::mul",
		0,
		"hybpython::binaryops::div",
		"hybpython::binaryops::mod",
		"hybpython::binaryops::pow",
		"hybpython::binaryops::lshift",
		"hybpython::binaryops::rshift",
		"hybpython::binaryops::bitOr",
		"hybpython::binaryops::bitXor",
		"hybpython::binaryops::bitAnd",
		"hybpython::binaryops::floordiv",
};


// Verified against enum _operator in hybast.h: fourteen entries, 0 at index 0
// and at index 4, where MatMult sits. The @ and @= forms have no functor and
// are refused by the null check at each use -- which they were not, so
// S_ASSIGN_OPERATOR_FUNCTORS[MatMult] went into a %s as a null pointer.
static const char* S_ASSIGN_OPERATOR_FUNCTORS[] = {
		0,
		"hybpython::assignops::add",
		"hybpython::assignops::sub",
		"hybpython::assignops::mul",
		0,
		"hybpython::assignops::div",
		"hybpython::assignops::mod",
		"hybpython::assignops::pow",
		"hybpython::assignops::lshift",
		"hybpython::assignops::rshift",
		"hybpython::assignops::bitOr",
		"hybpython::assignops::bitXor",
		"hybpython::assignops::bitAnd",
		"hybpython::assignops::floordiv",
};
#endif

// The functor for an augmented operator, or a refusal naming the operator.
// Indexing the table without this put a null pointer into a %s, and @= is the
// one operator_ty value with no entry.
static const char* AssignFunctorFor(operator_ty op, const char* which)
{
	const int n = (int)(sizeof(S_ASSIGN_OPERATOR_FUNCTORS) / sizeof(S_ASSIGN_OPERATOR_FUNCTORS[0]));
	const char* functor = ((int)op >= 0 && (int)op < n) ? S_ASSIGN_OPERATOR_FUNCTORS[op] : 0;
	if (functor == 0)
		ThrowNotImplemented(std::string("the augmented assignment ") + which +
			" (operator " + std::to_string((int)op) + ")");
	return functor;
}

static const char* BinaryFunctorFor(operator_ty op, const char* which)
{
	const int n = (int)(sizeof(S_BINARY_OPERATOR_FUNCTORS) / sizeof(S_BINARY_OPERATOR_FUNCTORS[0]));
	const char* functor = ((int)op >= 0 && (int)op < n) ? S_BINARY_OPERATOR_FUNCTORS[op] : 0;
	if (functor == 0)
		ThrowNotImplemented(std::string("the operator behind ") + which +
			" (operator " + std::to_string((int)op) + ")");
	return functor;
}

template <> TypedExpression Hybridizer::Express < _expr_kind::BinOp_kind >(expr_ty expr)
{
	char buffer[1024];

	TypedExpression left = Express(expr->v.BinOp.left);
	TypedExpression right = Express(expr->v.BinOp.right);

	HybType* inferred = InferType((InferrenceKind)((int)(InferrenceKind::OPERATOR_TY_OFFSET) + expr->v.BinOp.op), left._type, right._type);

	if (S_BINARY_OPERATOR_FUNCTORS[expr->v.BinOp.op] == 0)
		ThrowNotImplemented();

	std::string st = "<" + left._type->_name + "," + right._type->_name + "," + inferred->_name + ">" ;

	::snprintf(buffer, 1024, "hybpython::binary_op <%s %s>::eval <> ( %s , %s )", S_BINARY_OPERATOR_FUNCTORS[expr->v.BinOp.op], st.c_str(), left._value.c_str(), right._value.c_str());
	return TypedExpression::Build(inferred, buffer);
}


template <> TypedExpression Hybridizer::Express < _expr_kind::UnaryOp_kind >(expr_ty expr)
{
	expr_ty operand = expr->v.UnaryOp.operand;
	unaryop_ty op = expr->v.UnaryOp.op;
	switch (op) {
		case unaryop_ty::UAdd:
			return Express(operand);
		case unaryop_ty::USub:
			{
				TypedExpression arg = Express(operand);
				char buffer[1024];
				::snprintf(buffer, 1024, "hybpython::unary_op < hybpython::unaryops::minus < %s > >::eval <> ( %s )", arg._type->_name.c_str(), arg._value.c_str());
				return TypedExpression::Build(arg._type, buffer);
			}
		case unaryop_ty::Invert:
			{
				TypedExpression arg = Express(operand);
				char buffer[1024];
				::snprintf(buffer, 1024, "hybpython::unary_op < hybpython::unaryops::invert < %s > >::eval <> ( %s )", arg._type->_name.c_str(), arg._value.c_str());
				return TypedExpression::Build(arg._type, buffer);
			}
		case unaryop_ty::Not:
			{
				TypedExpression arg = Express(operand);
				char buffer[1024];
				::snprintf(buffer, 1024, "hybpython::unary_op < hybpython::unaryops::not_op < %s > >::eval <> ( %s )", arg._type->_name.c_str(), arg._value.c_str());
				return TypedExpression::Build(HybType::builtin<bool>(), buffer);
			}
		default:
			ThrowNotImplemented();
	}
}

// A list or tuple literal, as the backing store plus the thing that refers to
// it. Three statements come out of it rather than one expression, which is why
// it takes the line printer: hybpython::pylist is a view over memory it does
// not own, and the memory has to be declared in the enclosing block.
//
// The elements go in one put() at a time rather than as a braced initializer so
// that each one is converted through hybpython::cast, the same conversion a
// call site uses for an argument.
TypedExpression Hybridizer::ExpressSequenceLiteral(expr_ty expr, LinePrinterCallback cb)
{
	char buffer[1024];

	const bool istuple = (expr->kind == _expr_kind::Tuple_kind);
	asdl_seq* elts = istuple ? expr->v.Tuple.elts : expr->v.List.elts;
	const int n = (elts == nullptr) ? 0 : (int)(elts->size);
	if (n == 0)
		// An empty literal has no element type and nothing a kernel can do with
		// it, since neither append nor a growable list exists in the runtime.
		ThrowNotImplemented(istuple ? "an empty tuple literal" : "an empty list literal");

	char name[128];
	::snprintf(name, 128, "__hyb_%s_%d_%d", istuple ? "tuple" : "list",
		expr->lineno, _literalcounter++);

	if (_dialect->blockParameters != nullptr)
	{
		// In the thread's arena: a thing points at device memory only. The
		// cells, then the pylist view over them (pylist_literal's layout).
		const unsigned at = TakeArena(_threadArena, (unsigned)(24 * n + 16));
		::snprintf(buffer, 1024, "hyb_global hybpython::pylist_literal<%d>& %s = "
			"hybpy_thread_slot<hybpython::pylist_literal<%d>>(%s, %u); %s.init();",
			n, name, n, _dialect->contextArgument, at, name);
	}
	else
		::snprintf(buffer, 1024, "hybpython::pylist_literal<%d> %s;", n, name);
	cb(_handle, buffer);

	HybType* thingtype = HybType::getthing();
	for (int k = 0; k < n; ++k)
	{
		TypedExpression e = Express((expr_ty)(elts->elements[k]));
		std::string value = e._value;
		if (e._type->_name != thingtype->_name)
			value = "hybpython::cast<" + thingtype->_name + "," + e._type->_name +
				">::from (" + value + ")";
		::snprintf(buffer, 1024, "%s.put(%d, %s);", name, k, value.c_str());
		cb(_handle, buffer);
	}

	::snprintf(buffer, 1024, "%s.%s()", name, istuple ? "as_tuple" : "as_list");
	return TypedExpression::Build(thingtype, buffer);
}

// Both of these exist to say where a literal is allowed, rather than to let the
// dispatch default report "list literal" with no hint that it works elsewhere.
template <> TypedExpression Hybridizer::Express<_expr_kind::List_kind>(expr_ty expr)
{
	ThrowNotImplemented("a list literal anywhere but the right-hand side of an "
		"assignment, which is the only place its backing store can be declared");
}

template <> TypedExpression Hybridizer::Express<_expr_kind::Tuple_kind>(expr_ty expr)
{
	ThrowNotImplemented("a tuple literal anywhere but the right-hand side of an "
		"assignment, which is the only place its backing store can be declared");
}

// s = out[0:2]. A slice is a view, so it needs storage in the enclosing block,
// which is why this takes the printer and why -- like a sequence literal -- it
// is only accepted as the right-hand side of an assignment to a name.
//
// The bounds are passed to the runtime rather than resolved here. Python's
// rules for a missing or negative bound need the array's length, which is only
// known on the device, and splitting them across the two sides would put half
// of them in generated code where nobody would find them again.
TypedExpression Hybridizer::ExpressSliceBinding(expr_ty expr, LinePrinterCallback cb)
{
	char buffer[2048];

	slice_ty slice = expr->v.Subscript.slice;
	TypedExpression ar = Express(expr->v.Subscript.value);

	HybType* int64type = HybType::builtin<int64_t>();

	// Each bound is converted to the one integer type the runtime takes, the
	// same way a call site converts an argument.
	std::string bounds[3] = { "0", "0", "1" };
	expr_ty parts[3] = { slice->v.Slice.lower, slice->v.Slice.upper, slice->v.Slice.step };
	for (int k = 0; k < 3; ++k)
	{
		if (parts[k] == nullptr)
			continue;
		TypedExpression e = Express(parts[k]);
		if (e._type->_name != int64type->_name)
			bounds[k] = "hybpython::cast<" + int64type->_name + "," + e._type->_name +
				">::from (" + e._value + ")";
		else
			bounds[k] = e._value;
	}

	char name[128];
	::snprintf(name, 128, "__hyb_slice_%d_%d", expr->lineno, _literalcounter++);

	std::string declared = std::string("hybpython::npview1d ") + name;
	if (_dialect->blockParameters != nullptr)
	{
		cb(_handle, ArenaView(name).c_str());
		declared = name;
	}
	::snprintf(buffer, 2048, "%s = hybpython::npview1d::of_slice(%s, %s, %s, %s, %s, %s);",
		declared.c_str(), ar._value.c_str(),
		bounds[0].c_str(), (slice->v.Slice.lower != nullptr) ? "true" : "false",
		bounds[1].c_str(), (slice->v.Slice.upper != nullptr) ? "true" : "false",
		bounds[2].c_str());
	cb(_handle, buffer);

	::snprintf(buffer, 2048, "%s.as_thing()", name);
	return TypedExpression::Build(HybType::getthing(), buffer);
}

// f = lambda v: v * 2.0, inside a kernel.
//
// Emitted as a C++ lambda bound to the same name, so the call site needs no
// special form: `auto f = [&] (hybpython::thing v) -> hybpython::thing
// { return ...; };` and f(2.0) is f(2.0). The alternative was a local struct
// with a static call(), matching how device functions are emitted -- but a
// static member function cannot capture, so a lambda that read any enclosing
// local would have had to be refused.
//
// Nothing else can emit this: `auto` is not a type the transcoder can put in a
// declaration, so a lambda is bound here or not at all.
HybridPythonResult Hybridizer::ExpressLambdaAssignment(const std::string& name,
	expr_ty lambda, LinePrinterCallback cb)
{
	arguments_ty la = lambda->v.Lambda.args;
	if (la == nullptr)
		ThrowNotImplemented("a lambda with no argument list");
	if (la->vararg != nullptr)
		ThrowNotImplemented("*args on a lambda");
	if (la->kwarg != nullptr)
		ThrowNotImplemented("**kwargs on a lambda");
	if ((la->defaults != nullptr) && (la->defaults->size != 0))
		// A C++ lambda can carry a default, and the value would have to be
		// expressed in the enclosing scope rather than in the lambda's own.
		// Nothing needs it yet.
		ThrowNotImplemented("a default argument on a lambda");
	if ((la->kwonlyargs != nullptr) && (la->kwonlyargs->size != 0))
		ThrowNotImplemented("a keyword-only argument on a lambda");

	if (SymbolKnown(name))
		// `auto name = ...` would redeclare a live symbol, and a lambda has no
		// type that could be assigned into an existing variable.
		ThrowNotImplemented("binding a lambda to '" + name + "', which is already in scope");

	HybType* thingtype = HybType::getthing();

	// The parameters are thing, as a device function's are: a lambda carries no
	// annotations in Python, so there is nothing else to go on.
	std::vector<std::string> pnames;
	EnterFunctionScope();
	const int nbargs = (la->args == nullptr) ? 0 : (int)(la->args->size);
	for (int k = 0; k < nbargs; ++k)
	{
		arg_ty a = (arg_ty)(la->args->elements[k]);
#ifdef PYTHON_27
		std::string pname = UNICODE_TO_STRING(a->Name);
#else
		std::string pname = UNICODE_TO_STRING(a->arg);
#endif
		DefineSymbol(pname, thingtype);
		pnames.push_back(pname);
	}
	// Expressed with the parameters in scope and the enclosing scopes still
	// visible behind them, which is what makes a capture resolve.
	TypedExpression body = Express(lambda->v.Lambda.body);
	LeaveFunctionScope();

	// [&], not [=]: Python reads an enclosing name when the lambda is called
	// rather than when it is written, and a lambda bound to a local cannot
	// outlive the block that local lives in -- so by reference is at once the
	// faithful reading and a safe one.
	std::string line = "auto " + name + " = [&] (";
	for (size_t k = 0; k < pnames.size(); ++k)
	{
		if (k != 0)
			line += " , ";
		line += thingtype->_name + " " + pnames[k];
	}
	line += ") -> " + body._type->_name + " { return " + body._value + "; };";
	cb(_handle, line.c_str());

	// decltype(name), so that a later `g = f` declares g with something that
	// compiles. Nothing else ever has to name a lambda's type.
	DefineSymbol(name, HybType::forge("decltype(" + name + ")"));
	_scopes.front()._callables[name] = body._type;

	return HybridPythonResult::SUCCESS;
}

// Says where a lambda is accepted, rather than letting the dispatch default
// report "Lambda" with no hint that it works at all.
template <> TypedExpression Hybridizer::Express<_expr_kind::Lambda_kind>(expr_ty expr)
{
	ThrowNotImplemented("a lambda anywhere but the right-hand side of an assignment "
		"to a plain name, which is the only place `auto` can be declared");
}

TypedExpression Hybridizer::Express(expr_ty expr)
{
	switch (expr->kind)
	{
	case _expr_kind::Num_kind:			return Express< _expr_kind::Num_kind       >(expr);
	case _expr_kind::Name_kind:			return Express< _expr_kind::Name_kind      >(expr);
	case _expr_kind::BoolOp_kind:		return Express< _expr_kind::BoolOp_kind    >(expr);
	case _expr_kind::Str_kind:			return Express< _expr_kind::Str_kind       >(expr);
	case _expr_kind::Call_kind:			return Express< _expr_kind::Call_kind      >(expr);
	case _expr_kind::Attribute_kind:	return Express< _expr_kind::Attribute_kind >(expr);
	case _expr_kind::IfExp_kind:		return Express< _expr_kind::IfExp_kind     >(expr);
	case _expr_kind::Compare_kind:		return Express< _expr_kind::Compare_kind   >(expr);
	case _expr_kind::Subscript_kind:	return Express< _expr_kind::Subscript_kind >(expr);
	case _expr_kind::BinOp_kind:		return Express< _expr_kind::BinOp_kind     >(expr);
	case _expr_kind::UnaryOp_kind:		return Express< _expr_kind::UnaryOp_kind   >(expr);
	case _expr_kind::Lambda_kind:		return Express< _expr_kind::Lambda_kind    >(expr);
	case _expr_kind::List_kind:			return Express< _expr_kind::List_kind      >(expr);
	case _expr_kind::Tuple_kind:		return Express< _expr_kind::Tuple_kind     >(expr);
#ifndef PYTHON_27
	case _expr_kind::NameConstant_kind:	return Express< _expr_kind::NameConstant_kind     >(expr);
#endif
	default:
		ThrowNotImplemented(ExprKindName(expr));
	}
}

TypedExpression Hybridizer::Express(slice_ty slice)
{
	switch (slice->kind)
	{
		case _slice_kind::Index_kind:
			// A backstop. Both subscript paths take a tuple index apart through
			// MultiAxisIndex before reaching here, so a tuple arriving at this
			// point means a third caller has appeared -- and letting it through
			// would quietly turn a multi-axis subscript into a list indexed by
			// a tuple, now that a tuple literal is an expression this code can
			// build.
			if ((slice->v.Index.value != nullptr) &&
				(slice->v.Index.value->kind == _expr_kind::Tuple_kind))
				ThrowNotImplemented("a multi-axis subscript in a context that does "
					"not handle one");
			return Express(slice->v.Index.value);
		default:
			// a[i:j] needs a slice type in the runtime; a[i, j] needs
			// numpyndarray::offset to handle more than one axis, which its own
			// TODO still says it does not.
			ThrowNotImplemented(SliceKindName(slice));
	}
}

HybridPythonResult Hybridizer::ExpressForIterator(expr_ty target, expr_ty iter)
{
	static char buffer[1024];

	if (target->kind != _expr_kind::Name_kind)
	{
		// ERROR_STACK.push("Not Implemented : expecting a name kind in " __FUNCTION__);
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	std::string itername = GetNameAsString(target) ;

	if (iter->kind != _expr_kind::Call_kind)
	{
		// ERROR_STACK.push("Not Implemented : expecting a call kind in " __FUNCTION__);
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	if ((iter->v.Call.keywords != nullptr) && (iter->v.Call.keywords->size != 0))
	{
		// ERROR_STACK.push("Not Implemented : expecting no keyword in iter call in " __FUNCTION__);
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	if (iter->v.Call.func->kind != _expr_kind::Name_kind)
	{
		// ERROR_STACK.push("Not Implemented : expecting a named function in iter call in " __FUNCTION__);
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}

	asdl_seq * args = iter->v.Call.args;
	if (args == nullptr)
	{
		// ERROR_STACK.push("Not Implemented : expecting non null arg in iter call in " __FUNCTION__);
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}

	// iterator type is pylong unless already defined...
	HybType* iterType = nullptr ;

	if (GetNameAsString(iter->v.Call.func) == "range")
	{
		iterType = HybType::builtin<int64_t>(); // as for now...
	}
	else
	{
		// ERROR_STACK.push("Not Implemented : expecting <range> function in iter call in " __FUNCTION__);
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}

	if (args == nullptr)
	{
		// ERROR_STACK.push("Not Implemented : expecting non null arg in iter call in " __FUNCTION__);
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
	
	const char* itname = itername.c_str();
		
	if (args->size == 1)
	{
		TypedExpression size = Express((expr_ty)(iter->v.Call.args->elements[0]));
		::snprintf(buffer, 1024, "for ( %s  %s = hybpython::cast <%s,hybpython::pylong>::from(0) ; %s < hybpython::cast <%s,%s>::from ( %s ) ; ++ %s )", iterType->_name.c_str(), itname, iterType->_name.c_str(), itname, iterType->_name.c_str(), size._type->_name.c_str(), size._value.c_str(), itname);

		DefineSymbol(itname, iterType);
		
		_kernelsPrinterCallback(_handle, buffer);

		return HybridPythonResult::SUCCESS;
	}
	else if (args->size == 2) {
		TypedExpression start = Express((expr_ty)(iter->v.Call.args->elements[0]));
		TypedExpression upper = Express((expr_ty)(iter->v.Call.args->elements[1]));

		//HybType* 
			//iterType = InferType(InferrenceKind::ENCLOSING, start._type, upper._type);

		DefineSymbol(itname, iterType);

		int offset = ::snprintf(buffer, 1024, "for ( %s %s = ", iterType->_name.c_str(), itname);
		if (start._type != iterType)
			offset += ::snprintf(buffer + offset, 1024 - offset, "hybpython::cast <%s,%s>::from (%s)", iterType->_name.c_str(), start._type->_name.c_str(), start._value.c_str());
		else
			offset += ::snprintf(buffer + offset, 1024 - offset, "%s", start._value.c_str());
		offset += ::snprintf(buffer + offset, 1024 - offset, " ; %s < ", itname);
		if (upper._type != iterType)
			offset += ::snprintf(buffer + offset, 1024 - offset, "hybpython::cast <%s,%s>::from (%s)", iterType->_name.c_str(), upper._type->_name.c_str(), upper._value.c_str());
		else
			offset += ::snprintf(buffer + offset, 1024 - offset, "(%s)", upper._value.c_str());
		offset += ::snprintf(buffer + offset, 1024 - offset, " ; ++ %s ", itname);
		offset += ::snprintf(buffer + offset, 1024 - offset, " ) ");

		_kernelsPrinterCallback(_handle, buffer);

		return HybridPythonResult::SUCCESS;
	}
	else if (args->size == 3) {

		const char* itname = itername.c_str();
		TypedExpression start = Express((expr_ty)(iter->v.Call.args->elements[0]));
		TypedExpression upper = Express((expr_ty)(iter->v.Call.args->elements[1]));
		TypedExpression step = Express((expr_ty)(iter->v.Call.args->elements[2]));

		HybType* iterType = InferType(InferrenceKind::ENCLOSING, start._type, upper._type);
		iterType = InferType(InferrenceKind::ENCLOSING, iterType, step._type);

		DefineSymbol(itname, iterType);

		int offset = ::snprintf(buffer, 1024, "for ( %s %s = ", iterType->_name.c_str(), itname);
		if (start._type != iterType)
			offset += ::snprintf(buffer + offset, 1024 - offset, "hybpython::cast <%s,%s>::from (%s)", iterType->_name.c_str(), start._type->_name.c_str(), start._value.c_str());
		else
			offset += ::snprintf(buffer + offset, 1024 - offset, "%s", start._value.c_str());
		offset += ::snprintf(buffer + offset, 1024 - offset, " ; %s < ", itname);
		if (upper._type != iterType)
			offset += ::snprintf(buffer + offset, 1024 - offset, "hybpython::cast <%s,%s>::from (%s)", iterType->_name.c_str(), upper._type->_name.c_str(), upper._value.c_str());
		else
			offset += ::snprintf(buffer + offset, 1024 - offset, "(%s)", upper._value.c_str());
		offset += ::snprintf(buffer + offset, 1024 - offset, " ; %s += ", itname);
		if (step._type != iterType)
			offset += ::snprintf(buffer + offset, 1024 - offset, "hybpython::cast <%s,%s>::from (%s)", iterType->_name.c_str(), step._type->_name.c_str(), step._value.c_str());
		else
			offset += ::snprintf(buffer + offset, 1024 - offset, "(%s)", step._value.c_str());
		offset += ::snprintf(buffer + offset, 1024 - offset, " ) ");

		_kernelsPrinterCallback(_handle, buffer);

		return HybridPythonResult::SUCCESS;
	}
	else {
		// ERROR_STACK.push("Not Implemented : more that 3 parameters in range " __FUNCTION__);
		throw HybridPythonResult::NOT_IMPLEMENTED;
	}
}

HybridPythonResult Hybridizer::Express(stmt_ty statement, LinePrinterCallback cb)
{
	char buffer[1024];
	try
	{
		switch (statement->kind)
		{
		case _stmt_kind::Return_kind:
			{
				auto value = statement->v.Return.value;
				if (value != nullptr) {
					TypedExpression te = Express(statement->v.Return.value);
#ifndef PYTHON_27
					::snprintf(buffer, 1024, "return hybpython::cast <return_t,%s>::from (%s) ;", te._type->_name.c_str(), te._value.c_str());
#else
					::snprintf(buffer, 1024, "return %s;", te._value.c_str());
#endif
					if (_returnStatementCallback != nullptr)
						_returnStatementCallback(_handle, te._type->_name.c_str());
				}
				else {
					::snprintf(buffer, 1024, "return;");
				}

				cb(_handle, buffer);
				
				// NEED TO STORE THE RETURN TYPE !
				// auto fdef = statement->v.FunctionDef;
				// _defineFunctionReturnCallback(_handle, te._type->_name.c_str(), te._type);
			}
			return HybridPythonResult::SUCCESS;
		case _stmt_kind::Expr_kind:
			{
				TypedExpression te = Express(statement->v.Expr.value);

				::snprintf(buffer, 1024, "%s ;", te._value.c_str());

				cb(_handle, buffer);
			}
			return HybridPythonResult::SUCCESS;
		case _stmt_kind::Assign_kind:
			{
				asdl_seq* targets = statement->v.Assign.targets;
				if (targets->size != 1)
					// multiple assigns not supported yet !!
					ThrowNotImplemented();

				expr_ty target0 = (expr_ty)(targets->elements[0]);

				switch (target0->kind)
				{
				case _expr_kind::Name_kind:
				{
					// don't use Express(target0) because it would search for symbol type => may fail if variable declaration
					std::string assignTarget;

					if (target0->kind == _expr_kind::Name_kind)
						assignTarget = UNICODE_TO_STRING(target0->v.Name.id);
					else
						assignTarget = Express(target0)._value;

					expr_ty source = statement->v.Assign.value;

					// A lambda is bound rather than assigned: it comes out as
					// `auto name = [&](...){...};`, and `auto` is not a type the
					// code below could declare a variable with.
					if (source->kind == _expr_kind::Lambda_kind)
						return ExpressLambdaAssignment(assignTarget, source, cb);

					// A sequence literal and a slice both need backing store
					// declared before the statement that uses it, and this is the
					// only assignment form where that store and the variable it
					// is bound to end up in the same scope.
					TypedExpression rht;
					if (IsSharedAllocation(source))
						// __shared__ is a declaration, so this is the only
						// place it can be written at all.
						rht = ExpressSharedBinding(assignTarget, source, cb);
					else if ((source->kind == _expr_kind::List_kind) ||
						(source->kind == _expr_kind::Tuple_kind))
						rht = ExpressSequenceLiteral(source, cb);
					else if ((source->kind == _expr_kind::Subscript_kind) &&
						(source->v.Subscript.slice != nullptr) &&
						(source->v.Subscript.slice->kind == _slice_kind::Slice_kind))
						rht = ExpressSliceBinding(source, cb);
					else
						rht = Express(source);
					// A typed array is declared under that type and held in a
					// thing; see HybType::typedarray. Only shared() answers one.
					HybType* declaredtype = rht._type;
					if (rht._type->IsTypedArray())
						rht._type = HybType::getthing();
					// IsDefined, not SymbolKnown. Python has no declarations: an
					// assignment to a bare name inside a function binds a local
					// unless the function says `global`, and `global` is refused
					// here -- so the only question is whether this scope has
					// bound the name already.
					//
					// SymbolKnown also says yes for a module-level global of the
					// user's own file, because it falls through to the writer's
					// symbol lookup. A kernel with a local called N, in a module
					// with an N at the top, was therefore assigned to without ever
					// being declared, and NVRTC reported an undefined identifier
					// pointing at the user's own variable. Reading such a global
					// still works: that goes through GetType, not through here.
					//
					// The old code also tested IsDefined separately to choose
					// between declaring and assigning, which could not fire:
					// IsDefined implies SymbolKnown, so inside !SymbolKnown it was
					// always false.
					if (!IsDefined(assignTarget))
					{
						// define symbol
						DefineSymbol(assignTarget, declaredtype);
						::snprintf(buffer, 1024, "%s %s = %s;", LocalTypeName(rht._type).c_str(), assignTarget.c_str(), rht._value.c_str());
						cb(_handle, buffer);
					}
					else {
						// Python rebinds a name; C++ assigns into a variable whose
						// type was fixed at its first binding. So the value is
						// converted to that type the same way an argument is
						// converted at a call site. Without it, `s = 0.0` followed
						// by `s = s + a[i]` -- where the sum comes out as a thing
						// because a[i] does -- reaches NVRTC as an assignment from
						// a thing to a double and fails there, naming the operator
						// rather than the variable.
						HybType* targettype = GetType(assignTarget);
						// A typed array's variable is a thing, so that is what
						// it is assigned as. The declared dtype still stands,
						// and a rebinding to another one is caught where the
						// array is next subscripted.
						if ((targettype != nullptr) && targettype->IsTypedArray())
							targettype = HybType::getthing();
						if ((targettype != nullptr) && (targettype->_name != rht._type->_name))
							rht._value = "hybpython::cast<" + targettype->_name + "," +
								rht._type->_name + ">::from (" + rht._value + ")";
						::snprintf(buffer, 1024, "%s = %s;", assignTarget.c_str(), rht._value.c_str());
						cb(_handle, buffer);
					}

					return HybridPythonResult::SUCCESS;
				}
				case _expr_kind::Attribute_kind:
				{
					TypedExpression value = Express(target0->v.Attribute.value);
					std::string attribute = UNICODE_TO_STRING(target0->v.Attribute.attr);
					TypedExpression rht = Express(statement->v.Assign.value);

					HybType* attributeSetterType = GetAttributeSetterType(value._type, attribute, rht._type);

					::snprintf(buffer, 1024, "%s.set_attribute<%s>(\"%s\", %s);", value._value.c_str(), attributeSetterType->_name.c_str(), attribute.c_str(), rht._value.c_str());
					cb(_handle, buffer);

					return HybridPythonResult::SUCCESS;
				}
				case _expr_kind::Tuple_kind:
				{
					// a, b = x, y. Python evaluates the whole right-hand side before
					// binding anything, which is what makes a, b = b, a a swap, so the
					// values go into temporaries first. Assigning straight through
					// would turn that swap into `a = b; b = b;`.
					expr_ty source = statement->v.Assign.value;
					if (source->kind != _expr_kind::Tuple_kind)
						// a, b = t needs a real tuple to unpack, and the runtime has no
						// tuple type a kernel can take apart yet.
						ThrowNotImplemented(std::string("unpacking from ") + ExprKindName(source));

					asdl_seq* targets_t = target0->v.Tuple.elts;
					asdl_seq* values_t = source->v.Tuple.elts;
					if (targets_t == nullptr || values_t == nullptr ||
						targets_t->size != values_t->size || targets_t->size == 0)
						// Python raises ValueError on a length mismatch at run time; we
						// can see it now, and a kernel cannot raise.
						ThrowNotImplemented("unpacking a tuple of a different length");

					for (int k = 0; k < targets_t->size; ++k)
						if (((expr_ty)(targets_t->elements[k]))->kind != _expr_kind::Name_kind)
							// Nested targets, starred targets, a[i] or self.x on the left:
							// each needs its own store, which is the Name case's business.
							ThrowNotImplemented(std::string("unpacking into ") +
								ExprKindName((expr_ty)(targets_t->elements[k])));

					// Named from the line, so the temporaries of two unpackings in one
					// function cannot collide.
					std::vector<std::string> temps;
					std::vector<HybType*> types;
					for (int k = 0; k < values_t->size; ++k)
					{
						TypedExpression rhs = Express((expr_ty)(values_t->elements[k]));
						char tmpname[128];
						::snprintf(tmpname, 128, "__hyb_unpack_%d_%d", statement->lineno, k);
						::snprintf(buffer, 1024, "%s %s = %s;",
							LocalTypeName(rhs._type).c_str(), tmpname, rhs._value.c_str());
						cb(_handle, buffer);
						temps.push_back(tmpname);
						types.push_back(rhs._type);
					}

					for (int k = 0; k < targets_t->size; ++k)
					{
						expr_ty tk = (expr_ty)(targets_t->elements[k]);
						std::string name = UNICODE_TO_STRING(tk->v.Name.id);
						bool found = IsDefined(name);
						if (!SymbolKnown(name))
						{
							DefineSymbol(name, types[k]);
							if (!found)
								::snprintf(buffer, 1024, "%s %s = %s;",
									LocalTypeName(types[k]).c_str(), name.c_str(), temps[k].c_str());
							else
								::snprintf(buffer, 1024, "%s = %s;", name.c_str(), temps[k].c_str());
						}
						else
							::snprintf(buffer, 1024, "%s = %s;", name.c_str(), temps[k].c_str());
						cb(_handle, buffer);
					}

					return HybridPythonResult::SUCCESS;
				}
				case _expr_kind::Subscript_kind:
				{
					asdl_seq* axes = MultiAxisIndex(target0->v.Subscript.slice);
					if (axes != nullptr)
					{
						CheckAxes(axes);
						TypedExpression ar = ExpressIndexed(target0->v.Subscript.value);
						std::vector<TypedExpression> idx = ExpressAxes(axes);
						CheckIndexTypes(idx);
						std::string itypes, ivalues;
						JoinAxes(idx, &itypes, &ivalues);
						TypedExpression rht = Express(statement->v.Assign.value);

						::snprintf(buffer, 1024,
							"hybpython::indexn_helper<%s, %s, %s>::set(%s, %s, %s);",
							ar._type->_name.c_str(), rht._type->_name.c_str(),
							itypes.c_str(),
							ar._value.c_str(), rht._value.c_str(), ivalues.c_str());
						cb(_handle, buffer);

						return HybridPythonResult::SUCCESS;
					}

					if ((target0->v.Subscript.slice != nullptr) &&
						(target0->v.Subscript.slice->kind == _slice_kind::Slice_kind))
						// out[0:2] = v broadcasts over the slice in Python, which
						// is a loop this would have to invent -- and out[0:2] = w
						// copies element by element, which is another. Reading a
						// slice works; writing one is a statement, not a store.
						ThrowNotImplemented("assigning to a slice; Python broadcasts or "
							"copies over it, which is a loop rather than a store");

					TypedExpression ar = ExpressIndexed(target0->v.Subscript.value);
					TypedExpression slice = Express(target0->v.Subscript.slice);
					CheckIndexType(slice);
					TypedExpression rht = Express(statement->v.Assign.value);

					::snprintf(buffer, 1024, "hybpython::index_helper<%s, %s, %s>::set(%s, %s, %s);",
						ar._type->_name.c_str(), slice._type->_name.c_str(), rht._type->_name.c_str(),
						ar._value.c_str(), slice._value.c_str(), rht._value.c_str());
					cb(_handle, buffer);

					return HybridPythonResult::SUCCESS;
				}
				default:
					ThrowNotImplemented();
				}
			}
		case _stmt_kind::AugAssign_kind:
			{
				expr_ty target = statement->v.AugAssign.target;
				operator_ty op = statement->v.AugAssign.op;
				expr_ty value = statement->v.AugAssign.value;

				switch (target->kind)
				{
					case _expr_kind::Attribute_kind:
					{
						TypedExpression rht = Express(value);
						TypedExpression lht = Express(target);

						std::string st_op = BinaryFunctorFor(op, "self.x op= y");

						TypedExpression value = Express(target->v.Attribute.value);
						std::string attribute = UNICODE_TO_STRING(target->v.Attribute.attr);

						HybType* attributeSetterType = GetAttributeSetterType(value._type, attribute, rht._type);

						HybType* addType = InferType((InferrenceKind)((int)(InferrenceKind::OPERATOR_TY_OFFSET) + op), lht._type, rht._type);
						std::string op_template = "<" + lht._type->_name + ", " + rht._type->_name + ", " + addType->_name + ">";
						::snprintf(buffer, 1024, "%s.set_attribute<%s>(\"%s\", hybpython::binary_op <%s%s>::eval <> (%s , %s));", value._value.c_str(), attributeSetterType->_name.c_str(), attribute.c_str(), st_op.c_str(), op_template.c_str(), lht._value.c_str(), rht._value.c_str());
						cb(_handle, buffer);
						return HybridPythonResult::SUCCESS;
					}
					case _expr_kind::Name_kind:
					{
						TypedExpression rht = Express(value);
						TypedExpression lht = Express(target);
						const char* functor = AssignFunctorFor(op, "x op= y");

						// The result type goes to the functor as well, which is
						// what lets it compute at the inferred type and convert
						// back to the variable's own. Without it the operator was
						// applied in place -- ill-formed as soon as the two types
						// differ, which any numpy read on the right makes true.
						HybType* inferred = InferType(
							(InferrenceKind)((int)(InferrenceKind::OPERATOR_TY_OFFSET) + op),
							lht._type, rht._type);

						std::string st_op = functor;
						st_op += "<" + lht._type->_name + ", " + rht._type->_name +
							", " + inferred->_name + ">";
						::snprintf(buffer, 1024, "hybpython::assign_op<%s>::eval<%s, %s>(%s, %s);", st_op.c_str(), lht._type->_name.c_str(), rht._type->_name.c_str(), lht._value.c_str(), rht._value.c_str());
						cb(_handle, buffer);
						return HybridPythonResult::SUCCESS;
					}
					case _expr_kind::Subscript_kind:
					{
						TypedExpression ar = ExpressIndexed(target->v.Subscript.value);
						TypedExpression slice = Express(target->v.Subscript.slice);
						CheckIndexType(slice);
						TypedExpression rht = Express(statement->v.AugAssign.value);

						// The element type, not the right-hand side's: a[i] op= y
						// reads a cell of a, and y has nothing to do with what
						// comes out. The TypedExpression below already said so,
						// so the two disagreed -- get<..., double> handing back a
						// pythonview<double> where the operator was told to
						// expect a thing.
						HybType* elementtype = GetElementType(ar._type);

						::snprintf(buffer, 1024, "hybpython::index_helper<%s, %s, %s>::get( %s , %s )",
							ar._type->_name.c_str(), slice._type->_name.c_str(), elementtype->_name.c_str(),
							ar._value.c_str(), slice._value.c_str());

						TypedExpression getindex = TypedExpression::Build(elementtype, buffer);

						HybType* inferred = InferType((InferrenceKind)((int)(InferrenceKind::OPERATOR_TY_OFFSET) + op), getindex._type, rht._type);

						const char* functor = BinaryFunctorFor(op, "a[i] op= y");

						std::string st = "<" + getindex._type->_name + "," + rht._type->_name + "," + inferred->_name + ">";

						// set stores what the operator produced, which is of the
						// inferred type -- not of the right-hand side's. With
						// rht's type here, out[0] += 3.0 declared the cell a
						// double and handed it the thing that add returns.
						::snprintf(buffer, 1024, "hybpython::index_helper < %s , %s , %s >::set ( %s , %s , hybpython::binary_op <%s %s>::eval <> (%s , %s) ) ;",
							ar._type->_name.c_str(), slice._type->_name.c_str(), inferred->_name.c_str(),
							ar._value.c_str(), slice._value.c_str(),

							functor, st.c_str(),
							getindex._value.c_str(), rht._value.c_str());
						cb(_handle, buffer);

						return HybridPythonResult::SUCCESS;
					}
					default:
						ThrowNotImplemented();
				}
			}
		case _stmt_kind::If_kind:
			{
				expr_ty test = statement->v.If.test;
				asdl_seq* body = statement->v.If.body;
                asdl_seq* orelse = statement->v.If.orelse;
				//asdl_seq* orelse = statement->v.If.orelse; // TODO: else if
				::snprintf(buffer, 1024, "if (%s) {", Express(test)._value.c_str());
				cb(_handle, buffer);
				for (int k = 0; k < body->size; ++k) {
					Express((stmt_ty)body->elements[k], cb);
				}
				cb(_handle, "}");
				// Same sequence-versus-pointer trap as While: testing the
				// pointer emitted an empty `else { }` after every if.
				if (orelse != nullptr && orelse->size != 0) {
					cb(_handle, "else {");
					for (int k = 0; k < orelse->size; ++k) {
						Express((stmt_ty)orelse->elements[k], cb);
					}
					cb(_handle, "}");
				}
				return HybridPythonResult::SUCCESS;
			}
		case _stmt_kind::For_kind:
			{
				expr_ty target = statement->v.For.target;
				expr_ty iter = statement->v.For.iter;

				// A for/else body was silently dropped here, which emits a
				// kernel that quietly does less than the Python says. Refusing
				// is the lesser evil until it is implemented.
				asdl_seq* forelse = statement->v.For.orelse;
				if (forelse != nullptr && forelse->size != 0)
					return HybridPythonResult::NOT_IMPLEMENTED;

				std::string itername = GetNameAsString(target);
				ExpressForIterator(target, iter);
				cb(_handle, "{");

				for (int k = 0; k < statement->v.For.body->size; ++k)
				{
					Express((stmt_ty)(statement->v.For.body->elements[k]), cb);
				}
				_kernelsPrinterCallback(_handle, "}");
			}
			return HybridPythonResult::SUCCESS;

		case _stmt_kind::While_kind:
			{
				expr_ty test = statement->v.While.test;
				asdl_seq* body = statement->v.While.body;
				asdl_seq* orelse = statement->v.While.orelse;
				// orelse is a sequence, not an optional node: a while with no
				// else clause still carries an allocated zero-length seq, so
				// testing the pointer rejected every loop. Only the bytecode
				// front-end left it null, which is why this survived.
				if (orelse != nullptr && orelse->size != 0)
					return HybridPythonResult::NOT_IMPLEMENTED;

				TypedExpression ttest = Express(test);
				::snprintf(buffer, 1024, "while (%s) {", ttest._value.c_str());
				cb(_handle, buffer);

				for (int k = 0; k < body->size; ++k)
				{
					Express((stmt_ty)(body->elements[k]), cb);
				}
				cb(_handle, "}");
			}
			return HybridPythonResult::SUCCESS;
		case _stmt_kind::FunctionDef_kind:
			{
				auto functionDef = statement->v.FunctionDef;
				std::string name = GetPyObjectAsString(functionDef.name);

				asdl_seq* args = functionDef.args->args;
				asdl_seq* body = functionDef.body;
#ifndef PYTHON_27
				expr_ty returns = functionDef.returns;
				if (returns == nullptr) {
					throw HybridPythonResult::MISSING_RETURN_TYPE_ANNOTATION;
				}
				std::string returnTypeName = GetNameAsString(returns);
#else
				std::string returnTypeName = HybType::getthing()->_name;
#endif

				EnterFunctionScope();

				int argcount = args == nullptr ? 0 : (int)args->size;
				std::vector<const char*> argTypes;
				std::vector<std::string> argNames;
				for (int k = 0; k < argcount; ++k)
				{
#ifndef PYTHON_27
					arg_ty arg = (arg_ty)(args->elements[k]);
					if (arg->annotation != nullptr) {
						if (arg->annotation->kind != _expr_kind::Name_kind)
							throw HybridPythonResult::NOT_IMPLEMENTED;
					}
					std::string annotation = UNICODE_TO_STRING(arg->annotation->v.Name.id);
					HybType* argType = HybType::forge(annotation);
					argTypes.push_back(argType->_name.c_str());
					std::string argName = UNICODE_TO_STRING(arg->arg);
#else
					HybType* argType = HybType::getthing();
					std::string argName = UNICODE_TO_STRING(((expr_ty)args->elements[k])->v.Name.id);
#endif
					argNames.push_back(argName);
					DefineSymbol(argName.c_str(), argType);
				}

				int offset = ::snprintf(buffer, 1024, "hyb_device %s %s (", returnTypeName.c_str(), name.c_str());

				for (int k = 0; k < argcount; ++k)
				{
					offset += ::snprintf(buffer + offset, 1024 - offset, "%s %s", argTypes[k], argNames[k].c_str());
					if (k < argcount - 1)
						offset += ::snprintf(buffer + offset, 1024 - offset, ", ");
				}
				offset += ::snprintf(buffer + offset, 1024 - offset, ")");

				::snprintf(buffer + offset, 1024 - offset, ";");
				_funcDeclPrinterCallback(_handle, buffer);
				::snprintf(buffer + offset, 1024 - offset, " { ");
				_funcBodyPrinterCallback(_handle, buffer);

				_defineFunctionReturnCallback(_handle, name.c_str(), argcount, argcount > 0 ? &(argTypes[0]) : nullptr, returnTypeName.c_str());

				for (int k = 0; k < body->size; ++k)
				{
					Express((stmt_ty)body->elements[k], _funcBodyPrinterCallback);
				}

				_funcBodyPrinterCallback(_handle, "}");

				LeaveFunctionScope();
			}
			return HybridPythonResult::SUCCESS;
		case _stmt_kind::Assert_kind:
			{
				expr_ty test = statement->v.Assert.test;
				TypedExpression te = Express(statement->v.Assert.test);
				// An AssertionError like any other raise, with the assert's
				// own message when it is a string literal. Built as a string:
				// the test can be longer than the 1024-byte buffer.
				std::string message;
				expr_ty msg = statement->v.Assert.msg;
				if ((msg != nullptr) && (msg->kind == _expr_kind::Str_kind))
					message = GetPyObjectAsString(msg->v.Str.s);
				const std::string line = "if (! ( " + te._value + " ) ) " +
					RaiseStatement("AssertionError", message, statement->lineno);
				cb(_handle, line.c_str());
				return HybridPythonResult::SUCCESS;
			}
		case _stmt_kind::Pass_kind:
			// pass is no op...
			return HybridPythonResult::SUCCESS;

		// raise records which exception it is and leaves the function, and
		// the launcher raises it in Python once the kernel is back; see
		// raise_error in hybpython.cuh. It was a trap, which cost the whole
		// CUDA context. Nothing can catch it on the device: try/except is
		// refused, so a raise always reaches the caller of launch.
		//
		// A bare `raise` has nothing to re-raise here, and says so the way
		// Python does.
		case _stmt_kind::Raise_kind:
			{
				std::string type("RuntimeError");
				std::string message;
				if (statement->v.Raise.exc == nullptr)
					message = "No active exception to reraise";
				DescribeRaised(statement->v.Raise.exc, type, message);
				cb(_handle, RaiseStatement(type, message, statement->lineno).c_str());
			}
			return HybridPythonResult::SUCCESS;

		// break and continue map straight across, because the loops above
		// emit real C++ loops: While_kind emits a while, and For_kind emits a
		// for whose increment lives in the header, not at the end of the
		// body. If a loop is ever rewritten to put the step inside the body,
		// continue stops being correct -- it would skip it.
		//
		// The for/else and while/else forms, where break decides whether the
		// else clause runs, are refused by those cases already, so there is
		// no interaction left to get wrong.
		case _stmt_kind::Break_kind:
			cb(_handle, "break;");
			return HybridPythonResult::SUCCESS;

		case _stmt_kind::Continue_kind:
			cb(_handle, "continue;");
			return HybridPythonResult::SUCCESS;

		case _stmt_kind::AnnAssign_kind:
			{
				// x: int = 1. The annotation is the declared type, which is how
				// FunctionDef already reads parameter annotations: the name is
				// taken as a type name verbatim, so Python's int becomes C++ int
				// and not an arbitrary-precision integer. Without this case the
				// statement was simply not implemented, which made every typed
				// local in a kernel a hard stop.
				expr_ty target = statement->v.AnnAssign.target;
				expr_ty annotation = statement->v.AnnAssign.annotation;
				expr_ty value = statement->v.AnnAssign.value;

				if (target->kind != _expr_kind::Name_kind)
					// self.x: T and a[i]: T declare nothing
					ThrowNotImplemented(std::string("an annotated ") + ExprKindName(target));
				if (annotation == nullptr || annotation->kind != _expr_kind::Name_kind)
					// only a bare type name, no subscripts
					ThrowNotImplemented(std::string("an annotation that is ") + ExprKindName(annotation));

				std::string name = UNICODE_TO_STRING(target->v.Name.id);
				HybType* declared = HybType::forge(UNICODE_TO_STRING(annotation->v.Name.id));

				if (SymbolKnown(name))
					// Re-annotating a live symbol. Python allows it; emitting a
					// second declaration would not compile, and silently ignoring
					// the new type would be worse.
					ThrowNotImplemented("re-annotating '" + name + "', which is already in scope");

				DefineSymbol(name, declared);

				if (value == nullptr)
				{
					// A bare `x: int` binds nothing in Python -- it only records
					// the annotation -- but the declaration is what C++ needs, and
					// the symbol is now in scope for the assignment that follows.
					::snprintf(buffer, 1024, "%s %s;", declared->_name.c_str(), name.c_str());
				}
				else
				{
					TypedExpression rht = Express(value);
					if (rht._type->_name == declared->_name)
						::snprintf(buffer, 1024, "%s %s = %s;",
							LocalTypeName(declared).c_str(), name.c_str(), rht._value.c_str());
					else
						::snprintf(buffer, 1024, "%s %s = hybpython::cast <%s,%s>::from (%s);",
							declared->_name.c_str(), name.c_str(),
							declared->_name.c_str(), rht._type->_name.c_str(), rht._value.c_str());
				}
				cb(_handle, buffer);
			}
			return HybridPythonResult::SUCCESS;
		default:
			ThrowNotImplemented(StmtKindName(statement));
		}
	}
	catch (HybridPythonResult hr)
	{
		throw hr;
	}
}

#pragma endregion

#ifndef PYTHON_27
#pragma region Disassembler

Disassembler::Disassembler(PyObject* code)
{
	PyObject* co_code = PyObject_GetAttrString(code, "co_code"); // bytes
	PyObject* co_consts = PyObject_GetAttrString(code, "co_consts"); // tuple
	PyObject* co_names = PyObject_GetAttrString(code, "co_names"); // tuple
	PyObject* co_argcount = PyObject_GetAttrString(code, "co_argcount"); // int
	PyObject* co_varnames = PyObject_GetAttrString(code, "co_varnames"); // tuple
	PyObject* co_nblocals = PyObject_GetAttrString(code, "co_nlocals"); // int
	PyObject* co_lnotab = PyObject_GetAttrString(code, "co_lnotab"); // bytes
	PyObject* co_stacksize = PyObject_GetAttrString(code, "co_stacksize"); // int
	PyObject* co_firstlineno = PyObject_GetAttrString(code, "co_firstlineno"); // int
	PyObject* co_filename = PyObject_GetAttrString(code, "co_filename"); // str
	PyObject* co_name = PyObject_GetAttrString(code, "co_name"); // str

	_name = UNICODE_TO_STRING(co_name);

	// get the code
	_code = (unsigned char*) PyBytes_AsString(co_code);
	_codelen = (int)PyBytes_Size(co_code);

	// get constants
	for (Py_ssize_t k = 0; k < PyTuple_Size(co_consts); ++k)
	{
		expr_ty res = new _expr(); _exprtobecleaned.push_back(res);
		res->lineno = -1;
		PyObject* cst = PyTuple_GetItem(co_consts, k);
		if (PyLong_Check(cst))
		{
			res->kind = _expr_kind::Num_kind;
			res->v.Num.n = cst;
		}
		else if (PyFloat_Check(cst))
		{
			res->kind = _expr_kind::Num_kind;
			res->v.Num.n = cst;
		}
		else if (PyUnicode_Check(cst))
		{
			res->kind = _expr_kind::Str_kind;
			res->v.Str.s = cst;
		}
		else if (cst == Py_None)
		{
			res->kind = _expr_kind::Constant_kind;
			res->v.Constant.value = cst;
		}
		else
			ThrowNotImplemented();
		_constants.push_back(res);
	}

	// get globals
	for (Py_ssize_t k = 0; k < PyTuple_Size(co_names); ++k)
	{
		_globals.push_back(PyTuple_GetItem(co_names, k));
	}

	// parameter count
	_argcount = HybPy_LongAsInt(co_argcount);

	// variable names
	for (Py_ssize_t k = 0; k < PyTuple_Size(co_varnames); ++k)
	{
		_varnames.push_back(PyTuple_GetItem(co_varnames, k));
	}

	// build the closure tuple -- don't use values directly !!
	_closureTuple = new _expr();
	_exprtobecleaned.push_back(_closureTuple);
	_closureTuple->kind = _expr_kind::Name_kind;
	_closureTuple->v.Name.ctx = _expr_context::Param;
	_closureTuple->v.Name.id = PyUnicode_FromStringAndSize("__closure__", ::strlen("__closure__"));

	// nb locals
	_nblocals = HybPy_LongAsInt(co_nblocals);

	// SANITY CHECK
	if (_nblocals != _varnames.size())
		throw HybridPythonResult::DISASM_VARCOUNT_MISMATCH;

	// debugging stuff
	_firstlineno = HybPy_LongAsInt(co_firstlineno);
	_lnotab = (unsigned char*)PyBytes_AsString(co_lnotab);
	_filename = UNICODE_TO_STRING(co_filename);
}

unaryop_ty GetUnaryOperation(Disassembler::OpCodes code)
{
	switch (code)
	{
		case Disassembler::OpCodes::UNARY_INVERT: return unaryop_ty::Invert;
		case Disassembler::OpCodes::UNARY_NEGATIVE: return unaryop_ty::USub;
		case Disassembler::OpCodes::UNARY_POSITIVE: return unaryop_ty::UAdd;
		case Disassembler::OpCodes::UNARY_NOT: return unaryop_ty::Not;
		default:
			ThrowNotImplemented();
	}
}

operator_ty GetBinaryOperation(Disassembler::OpCodes code)
{
	switch (code)
	{
		case Disassembler::OpCodes::BINARY_POWER:		return operator_ty::Pow;
		case Disassembler::OpCodes::BINARY_MULTIPLY:	return operator_ty::Mult;
		case Disassembler::OpCodes::BINARY_MODULO:		return operator_ty::Mod;
		case Disassembler::OpCodes::BINARY_ADD:			return operator_ty::Add;
		case Disassembler::OpCodes::BINARY_SUBTRACT:	return operator_ty::Sub;
		case Disassembler::OpCodes::BINARY_FLOOR_DIVIDE:return operator_ty::FloorDiv;
		case Disassembler::OpCodes::BINARY_TRUE_DIVIDE:	return operator_ty::Div;
		case Disassembler::OpCodes::BINARY_LSHIFT:		return operator_ty::LShift;
		case Disassembler::OpCodes::BINARY_RSHIFT:		return operator_ty::RShift;
		case Disassembler::OpCodes::BINARY_AND:			return operator_ty::BitAnd;
		case Disassembler::OpCodes::BINARY_XOR:			return operator_ty::BitXor;
		case Disassembler::OpCodes::BINARY_OR:			return operator_ty::BitOr;
		case Disassembler::OpCodes::INPLACE_POWER:		return operator_ty::Pow;
		case Disassembler::OpCodes::INPLACE_MULTIPLY:	return operator_ty::Mult;
		case Disassembler::OpCodes::INPLACE_MODULO:		return operator_ty::Mod;
		case Disassembler::OpCodes::INPLACE_ADD:		return operator_ty::Add;
		case Disassembler::OpCodes::INPLACE_SUBTRACT:	return operator_ty::Sub;
		case Disassembler::OpCodes::INPLACE_FLOOR_DIVIDE:return operator_ty::FloorDiv;
		case Disassembler::OpCodes::INPLACE_TRUE_DIVIDE:return operator_ty::Div;
		case Disassembler::OpCodes::INPLACE_LSHIFT:		return operator_ty::LShift;
		case Disassembler::OpCodes::INPLACE_RSHIFT:		return operator_ty::RShift;
		case Disassembler::OpCodes::INPLACE_AND:		return operator_ty::BitAnd;
		case Disassembler::OpCodes::INPLACE_XOR:		return operator_ty::BitXor;
		case Disassembler::OpCodes::INPLACE_OR:			return operator_ty::BitOr;
		default:
			ThrowNotImplemented();
	}
}

asdl_seq* Disassembler::alloc_asdl_seq(int size)
{
	asdl_seq* res = (asdl_seq*)::malloc(sizeof(asdl_seq) + size * sizeof(void*));
	_asdl_seqtobecleaned.push_back(res);
	res->size = size;
	return res;
}

asdl_int_seq* Disassembler::alloc_asdl_int_seq(int size)
{
	asdl_int_seq* res = (asdl_int_seq*)::malloc(sizeof(asdl_int_seq) + size * sizeof(int));
	_asdl_int_seqtobecleaned.push_back(res);
	res->size = size;
	return res;
}

template<>
stmt_ty Disassembler::alloc<stmt_ty>()
{
	stmt_ty res = new _stmt();
	_stmttobecleaned.push_back(res);
	return res;
}

template<>
expr_ty Disassembler::alloc<expr_ty>()
{
	expr_ty res = new _expr();
	_exprtobecleaned.push_back(res);
	return res;
}

template<>
slice_ty Disassembler::alloc<slice_ty>()
{
	slice_ty res = new _slice();
	_slicestobecleaned.push_back(res);
	return res;
}

template<>
arguments_ty Disassembler::alloc<arguments_ty>()
{
	arguments_ty res = new _arguments();
	_argliststobecleaned.push_back(res);
	return res;
}

template<>
arg_ty Disassembler::alloc<arg_ty>()
{
	arg_ty res = new _arg();
	_argstobecleaned.push_back(res);
	return res;
}

/// returns nullptr if statements is empty vector
asdl_seq* Disassembler::BuildASDLSequence(const std::vector<stmt_ty>& statements)
{
	if (statements.size() == 0) return nullptr;
	asdl_seq* res = alloc_asdl_seq((int)statements.size());
	for (int k = 0; k < statements.size(); ++k)
	{
		res->elements[k] = (void*)(statements[k]);
	}
	return res;
}

// empty returns an empty sequence
asdl_seq* Disassembler::BuildASDLSequence(const std::vector<expr_ty>& expressions)
{
	asdl_seq* res = alloc_asdl_seq((int)expressions.size());
	for (int k = 0; k < expressions.size(); ++k)
	{
		res->elements[k] = (void*)(expressions[k]);
	}
	return res;
}


Disassembler::AndCondition GetCommonConditions(const Disassembler::OrCondition& c)
{
	Disassembler::AndCondition res;
	if (c._conds.size() == 0) return res;
	for (int k = 0; k < c._conds[0]._conds.size(); ++k)
	{
		Disassembler::Condition candidate = c._conds[0]._conds[k];
		bool all = true;
		for (int j = 1; j < c._conds.size(); ++j)
		{
			if (!(c._conds[j].has(candidate))) all = false;
		}
		if (all)
			res &= candidate;
	}
	return res;
}

#if 0  // deprecated
enum branchkind
{
	branch_if,		// entering if
	branch_else,	// entering else
	branch_endif,	// leaving if
	branch_endelse,	// leaving else
	branch_multi,	// multiple branches...
};

// group statements so that front block is current condition
void Disassembler::GroupStatements()
{
	if (_blocks.front()._cond == _currentconditions)
		return;

	// identify branch type
	AndCondition commoncurrent = GetCommonConditions(_currentconditions);
	AndCondition commonfront = GetCommonConditions(_blocks.front()._cond);

	if (commoncurrent.issub(commonfront))
	{
		// entering if => add block
		_blocks.push_front(StatementBlock(_currentconditions));
		return;
	} 
	Condition ifcond;
	if (commoncurrent.complements(commonfront, &ifcond))
	{
		// entering else => add block
		_blocks.push_front(StatementBlock(_currentconditions));
		return;
	}

	// try merge two parts of stack
	if (_blocks.size() <= 1)
		throw HybridPythonResult::DISASM_INTERNAL_STACK_ERROR;

	AndCondition commonnext = GetCommonConditions(_blocks[1]._cond);
	if (commonnext.complements(commonfront, &ifcond))
	{
		// both entries are an ifelse
		if (!(ifcond.direct)) 
			throw HybridPythonResult::NOT_IMPLEMENTED; // TODO
		
		OrCondition ifbranchcond = _blocks[1]._cond;
		OrCondition elsebranchcond = _blocks[0]._cond;
		
		AndCondition branchingcause; branchingcause &= ifcond;
		AndCondition branchingcausebar; branchingcausebar &= ifcond.bar();

		OrCondition basecond = ifbranchcond.knowing(branchingcause);

		// verify real branching..
		if (basecond != elsebranchcond.knowing(branchingcausebar))
			throw HybridPythonResult::DISASM_INTERNAL_STACK_ERROR;

		// create the ifelse
		stmt_ty ifstmt = alloc<stmt_ty>();
		ifstmt->lineno = -1;
		ifstmt->kind = _stmt_kind::If_kind;
		ifstmt->v.If.test = ifcond.cond;
		ifstmt->v.If.orelse = BuildASDLSequence(_blocks[0]._statements);
		ifstmt->v.If.body = BuildASDLSequence(_blocks[1]._statements);


		// pop two blocks
		_blocks.pop_front();
		_blocks.pop_front();

		// empty ?
		if (ifstmt->v.If.body == nullptr)
		{
			if (ifstmt->v.If.orelse != nullptr)
				throw HybridPythonResult::NOT_IMPLEMENTED; // TODO : revert condition
			else
			{
				// simply poped empty blocks
				GroupStatements();
				return;
			}
		}
		// if front block has proper condition => insert statement
		if (_blocks.front()._cond == basecond)
		{
			_blocks.front()._statements.push_back(ifstmt);
		}
		else {
			// create a block
			StatementBlock sb = StatementBlock(basecond);
			sb._statements.push_back(ifstmt);
			_blocks.push_front(sb);
		}

		// continue grouping
		GroupStatements();
		return;
	}
	if (commonfront.issub(commonnext))
	{
		// simple if, find branching cause
		if (_blocks[0]._statements.size() == 0)
		{
			_blocks.pop_front();
			GroupStatements();
			return;
		}

		AndCondition branchingcause = commonfront.knowing(commonnext);
		if (branchingcause._conds.size() != 1)
			throw HybridPythonResult::DISASM_INTERNAL_STACK_ERROR;

		OrCondition ifbranchcond = _blocks[0]._cond;
		OrCondition basecond = ifbranchcond.knowing(branchingcause);

		if (_blocks[1]._cond != basecond)
			throw HybridPythonResult::DISASM_INTERNAL_STACK_ERROR; // TODO ?

		ifcond = branchingcause._conds[0];
		if (!(ifcond.direct))
			throw HybridPythonResult::NOT_IMPLEMENTED; // TODO

		// create the if
		stmt_ty ifstmt = alloc<stmt_ty>();
		ifstmt->lineno = -1;
		ifstmt->kind = _stmt_kind::If_kind;
		ifstmt->v.If.test = ifcond.cond;
		ifstmt->v.If.body = BuildASDLSequence(_blocks[0]._statements);
		ifstmt->v.If.orelse = nullptr;

		_blocks.pop_front();

		_blocks.front()._statements.push_back(ifstmt);

		// continue grouping
		GroupStatements();
		return;
	}
	
	// current is less restrictive
	throw HybridPythonResult::NOT_IMPLEMENTED;
}

void Disassembler::AddStatement(stmt_ty stmt)
{
	GroupStatements();

	// are we in same block ?
	if (_blocks.front()._cond == _currentconditions)
	{
		_blocks.front()._statements.push_back(stmt);
		return;
	}
}

#endif

void Disassembler::AddBGNode(const BGNode& node)
{
	_branchinggraph[node._index] = node;
}

#pragma region Stack Operations

[[noreturn]] static void ThrowInternalStackError()
{
	throw HybridPythonResult::DISASM_INTERNAL_STACK_ERROR;
}

Disassembler::StackEntry Disassembler::StackEntry::Merge(Disassembler::StackEntry a, Disassembler::StackEntry b)
{
	Disassembler::StackEntry result = a;
	for (auto kv = b._entry.begin(); kv != b._entry.end(); ++kv)
	{
		auto found = result._entry.find(kv->first);
		if (found == result._entry.end())
			result._entry[kv->first] = kv->second;
		else
			// verify same : same condition, two different stack values ???
			if (found->second != kv->second)
				ThrowInternalStackError();
	}
	return result;
}

Disassembler::ExprStack Disassembler::StackMerge(const Disassembler::ExprStack& predicted, const Disassembler::ExprStack& current)
{
	Disassembler::ExprStack result;
	// both should be same size
	if (current._stack.size() != predicted._stack.size())
		ThrowInternalStackError();
	// process each entry
	auto pter = predicted._stack.begin();
	auto cter = current._stack.begin();
	while (pter != predicted._stack.end())
	{
		result._stack.push_back(Disassembler::StackEntry::Merge(*pter, *cter));
		++pter; ++cter;
	}
	return result;
}

void Disassembler::StackPushFront(expr_ty expr)
{
	StackEntry se;
	se._entry[_currentconditions] = expr;
	_stack._stack.push_front(se);
}


template<typename T>
std::pair<Disassembler::Condition, std::pair<T, T>> GetDifferentiator(
	const std::pair<Disassembler::OrCondition, T>& left,
	const std::pair<Disassembler::OrCondition, T>& right)
{
	// get common conditions
	Disassembler::AndCondition commonleft = GetCommonConditions(left.first);
	Disassembler::AndCondition commonright = GetCommonConditions(right.first);
	
	std::vector<Disassembler::Condition> differentiators;
	// find the one that is opposite, and return it
	for (int k = 0; k < commonleft._conds.size(); ++k)
	{
		Disassembler::Condition c = commonleft._conds[k].bar();
		if (commonright.has(c))
			differentiators.push_back(c);
	}
	if (differentiators.size() != 1)
		ThrowInternalStackError();

	return std::pair<Disassembler::Condition, std::pair<T, T>>(differentiators[0],
		std::pair<T, T>(right.second, left.second));
}

#include <set>

expr_ty Disassembler::BuildBoolopFromConds(const AndCondition& conds)
{
	if (conds._conds.size() == 0)
		ThrowInternalStackError();
	if (conds._conds.size() == 1)
		return conds._conds[0].cond;

	int i = 1; 
	bool direct = conds._conds[0].direct;
	for (; i < conds._conds.size() - 1; ++i)
	{
		if (conds._conds[i].direct != direct) break;
	}
	// we have the size of the expression
	expr_ty boolop = alloc<expr_ty>();
	boolop->lineno = _currentline;
	boolop->kind = _expr_kind::BoolOp_kind;
	boolop->v.BoolOp.op = direct ? _boolop::And : _boolop::Or;

	AndCondition remain;
	std::vector<expr_ty> vals ;
	for (int k = 0 ; k < conds._conds.size(); ++k)
	{
		if (k < i)
			vals.push_back(conds._conds[k].cond);
		else
			remain &= conds._conds[k];
	}
	// append last
	vals.push_back(BuildBoolopFromConds(remain));
	boolop->v.BoolOp.values = BuildASDLSequence(vals);

	return boolop;
}

expr_ty Disassembler::BuildIfExprFromStackEntry(const Disassembler::StackEntry& entry, const OrCondition& current)
{
	if (entry._entry.size() == 0)
		ThrowInternalStackError();
	if (entry._entry.size() == 1)
	{
		// TODO: check "_current"
		std::pair<OrCondition, expr_ty> top = *(entry._entry.begin());
		return top.second;
	}
	if (entry._entry.size() == 2)
	{
		// trivial split
		// get the differentiating expression
		std::pair<OrCondition, expr_ty> left = *(entry._entry.begin());
		std::pair<OrCondition, expr_ty> right = *(++(entry._entry.begin()));

		// get differentiator -- first, is true on condition, condition is direct
		// => first has c and second has c_bar in all entries
		std::pair<Condition, std::pair<expr_ty, expr_ty>> differentiator = GetDifferentiator(left, right);
		// TODO: verify remaining conds are _currentcondition ?

		// is condition one of the expressions ?
		if ((differentiator.first.cond == differentiator.second.first) ||
			(differentiator.first.cond == differentiator.second.second))
		{
			// it is a boolean operation -> build a condition list
			// get common condition for multiple entry and/or
			AndCondition commonleft = GetCommonConditions(left.first);
			AndCondition commonright = GetCommonConditions(right.first);
			// remove current
			AndCondition commoncurrent = GetCommonConditions(current);
			commonleft = commonleft.knowing(commoncurrent);
			commonright = commonright.knowing(commoncurrent);

			Condition delta;
			if (!(commonleft.complements(commonright, &delta)))
				ThrowInternalStackError();

			AndCondition condlist = commonleft;

			// append to condlist last condition
			if (commonleft.has(Condition(left.second, true)) || commonleft.has(Condition(left.second, false)))
				{ condlist = commonright; condlist &= Condition(right.second); }
			else if (condlist.has(Condition(right.second, true)) || condlist.has(Condition(right.second, false)))
				{ condlist = commonleft; condlist &= Condition(left.second); }
			else
				ThrowInternalStackError();

			// Generate expression from condlist
			expr_ty boolop = BuildBoolopFromConds(condlist);
			return boolop;
			
			/*
			// => and
			if ((differentiator.first.direct) && (differentiator.first.cond == differentiator.second.second))
			{
				std::vector<expr_ty> values ; 
				values.push_back(differentiator.second.second);
				values.push_back(differentiator.second.first);
				// we have second .and. first
				expr_ty andexpr = alloc<expr_ty>();
				andexpr->lineno = _currentline;
				andexpr->kind = _expr_kind::BoolOp_kind;
				andexpr->v.BoolOp.op = boolop_ty::And;
				andexpr->v.BoolOp.values = BuildASDLSequence(values);

				return andexpr;
			}
			// or
			else if ((differentiator.first.direct) && (differentiator.first.cond == differentiator.second.first))
			{
				std::vector<expr_ty> values;
				values.push_back(differentiator.second.first);
				values.push_back(differentiator.second.second);
				// we have second .and. first
				expr_ty orexpr = alloc<expr_ty>();
				orexpr->lineno = _currentline;
				orexpr->kind = _expr_kind::BoolOp_kind;
				orexpr->v.BoolOp.op = boolop_ty::Or;
				orexpr->v.BoolOp.values = BuildASDLSequence(values);

				return orexpr;
			}
			else
				ThrowNotImplemented();*/
		} else {
			expr_ty ifexpr = alloc<expr_ty>();
			ifexpr->lineno = _currentline;
			ifexpr->kind = _expr_kind::IfExp_kind;
			ifexpr->v.IfExp.test = differentiator.first.cond;
			ifexpr->v.IfExp.body = differentiator.first.direct ? differentiator.second.first : differentiator.second.second;
			ifexpr->v.IfExp.orelse = differentiator.first.direct ? differentiator.second.second : differentiator.second.first;

			return ifexpr;
		}
	}
	int size = (int) entry._entry.size();
	// process in vectors for perf reasons
	std::vector<OrCondition> keys;
	std::vector<expr_ty> values;
	for (auto iter = entry._entry.begin(); iter != entry._entry.end(); ++iter)
	{
		keys.push_back(iter->first);
		values.push_back(iter->second);
	}
	// foreach entry of stack, get common condition
	std::vector<AndCondition> commons;
	for (int k = 0; k < size; ++k)
	{
		commons.push_back(GetCommonConditions(keys[k]));
	}
	// get all the conditions in one set
	std::set<Condition> allconds;
	for (int k = 0; k < size; ++k)
	{
		for (int j = 0; j < commons[k]._conds.size(); ++j)
		{
			allconds.insert(commons[k]._conds[j]);
		}
	}
	// finally, for each cond, count C and Cbar
	// if sum is size => split expression
	for (auto iter = allconds.begin(); iter != allconds.end(); ++iter)
	{
		int c_count = 0;
		int cbar_count = 0;
		for (int k = 0; k < size; ++k)
		{
			if (commons[k].has(*iter)) ++c_count;
			if (commons[k].has(iter->bar())) ++cbar_count;
		}
		if ((c_count + cbar_count) == size)
		{
			Condition differentiator = *iter;
			// use the direct one
			differentiator.direct = true;

			// build two stack entries
			Disassembler::StackEntry c_entry;
			Disassembler::StackEntry cbar_entry;
			for (int k = 0; k < size; ++k)
			{
				if (commons[k].has(differentiator))
					c_entry._entry[keys[k]] = values[k];
				else if (commons[k].has(differentiator.bar()))
					cbar_entry._entry[keys[k]] = values[k];
				else
					ThrowInternalStackError();
			}
			OrCondition c_current = current, cbar_current = current;
			c_current &= differentiator;
			cbar_current &= differentiator.bar();

			// express both sides
			expr_ty c_expr = BuildIfExprFromStackEntry(c_entry, c_current);
			expr_ty cbar_expr = BuildIfExprFromStackEntry(cbar_entry, cbar_current);

			// build the if expression
			expr_ty ifexpr = alloc<expr_ty>();
			ifexpr->lineno = _currentline;
			ifexpr->kind = _expr_kind::IfExp_kind;
			ifexpr->v.IfExp.test = differentiator.cond;
			ifexpr->v.IfExp.body = c_expr ;
			ifexpr->v.IfExp.orelse = cbar_expr ;

			return ifexpr;
		}
	}
	// FAILURE IF HERE => could not find any differentiator
	ThrowInternalStackError();
}

expr_ty Disassembler::StackPopFront()
{
	Disassembler::StackEntry entry = _stack._stack.front();
	_stack._stack.pop_front();

	expr_ty res = BuildIfExprFromStackEntry(entry, _currentconditions);

	if (res->kind == _expr_kind::IfExp_kind)
	{
		// unwind BG up to test index
		int testbytecodeloc = GetBytecodeLocation(res->v.IfExp.test);
		if (testbytecodeloc < 0)
			ThrowInternalStackError();
		int todelete = (int)_branchinggraph.rbegin()->first ; 
		while (todelete >= testbytecodeloc)
		{
			unsigned prev = (--(_branchinggraph.find(todelete)))->first;
			_branchinggraph.erase(todelete);
			todelete = prev;
		}
	}
	else if (res->kind == _expr_kind::BoolOp_kind)
	{
		// unwind BG up to cond index
		int testbytecodeloc = _currentline;
		for (int k = 0; k < res->v.BoolOp.values->size; ++k)
		{
			int loc = GetBytecodeLocation((expr_ty)(res->v.BoolOp.values->elements[k]));
			if (loc < testbytecodeloc) testbytecodeloc = loc;
		}
		int todelete = (int)_branchinggraph.rbegin()->first;
		while (todelete >= testbytecodeloc)
		{
			unsigned prev = (--(_branchinggraph.find(todelete)))->first;
			_branchinggraph.erase(todelete);
			todelete = prev;
		}
	}

	return res;
}

#pragma endregion

bool IsLoopStatement(_stmt_kind v)
{
	if (v == _stmt_kind::For_kind) return true;
	if (v == _stmt_kind::While_kind) return true;
	return false;
}

void Disassembler::AppendCode(unsigned char* codes, int& index)
{
	BGNode node;
	node._index = index;
	node._cond = _currentconditions;
	node._sourceline = _currentline;

	_stackforward = true; // default behavior, unless we have unconditional jump...
	int currentindex = index;
	// https://docs.python.org/3.6/library/dis.html
	Disassembler::OpCodes op = (Disassembler::OpCodes)(codes[index++]);

	unsigned int oparg = codes[index++];

	switch (op)
	{

		#pragma region LOAD/STORE

		case Disassembler::OpCodes::LOAD_DEREF:
			{
				unsigned offset = oparg;
				// we load subscript of the '__closure__' tuple
				expr_ty expr = alloc<expr_ty>();
				expr->lineno = _currentline;
				expr->kind = _expr_kind::Subscript_kind;
				expr->v.Subscript.ctx = expr_context_ty::Load;
				expr->v.Subscript.slice = alloc<slice_ty>();
				expr->v.Subscript.slice->kind = _slice_kind::Index_kind;
				expr_ty slice = alloc<expr_ty>();
				slice->lineno = _currentline;
				slice->kind = _expr_kind::Num_kind;
				slice->v.Num.n = PyLong_FromLong(offset);
				expr->v.Subscript.slice->v.Index.value = slice;
				expr->v.Subscript.value = _closureTuple;
				StackPushFront(expr) ;
				return;
			}

		case Disassembler::OpCodes::LOAD_FAST:
			{
				unsigned offset = oparg;
				expr_ty expr = alloc<expr_ty>();
				expr->lineno = _currentline;
				expr->kind = _expr_kind::Name_kind;
				expr->v.Name.ctx = expr_context_ty::Load;
				expr->v.Name.id = _varnames[offset];
				_expressionsByteCodeLocations[expr] = node._index;
				StackPushFront(expr);
				return;
			}
		case Disassembler::OpCodes::STORE_FAST:
			{
				unsigned offset = oparg;

				expr_ty target = alloc<expr_ty>();
				target->lineno = _currentline;
				target->kind = _expr_kind::Name_kind;
				target->v.Name.ctx = expr_context_ty::Store;
				target->v.Name.id = _varnames[offset];

				stmt_ty store = nullptr;
				// also handle inplace
				expr_ty value = StackPopFront();
				if (IsInplace(value))
				{
					if (value->kind != _expr_kind::BinOp_kind)
						ThrowNotImplemented();
					store = alloc<stmt_ty>();
					store->lineno = _currentline;
					store->kind = _stmt_kind::AugAssign_kind;
					store->v.AugAssign.op = value->v.BinOp.op;
					store->v.AugAssign.target = target;
					// seems that inspect does not set augstore... target->v.Name.ctx = expr_context_ty::AugStore;
					store->v.AugAssign.value = value->v.BinOp.right;
				} 
				else 
				{

					store = alloc<stmt_ty>();
					store->lineno = _currentline;
					store->kind = _stmt_kind::Assign_kind;
					store->v.Assign.targets = alloc_asdl_seq(1);
					store->v.Assign.targets->elements[0] = target;
					store->v.Assign.value = value;
				}
				node._kind = BGNode_type::block;
				node.Block._statements.push_back(store);

				AddBGNode(node);

				return;
			}
		case Disassembler::OpCodes::LOAD_CONST:
			{
				unsigned offset = oparg;
				StackPushFront(_constants[offset]);
				return;
			}

		case Disassembler::OpCodes::LOAD_GLOBAL:
			{
				unsigned offset = oparg;
				expr_ty expr = alloc<expr_ty>();
				expr->lineno = _currentline;
				expr->kind = _expr_kind::Name_kind;
				expr->v.Name.ctx = expr_context_ty::Load;
				expr->v.Name.id = _globals[offset];
				_expressionsByteCodeLocations[expr] = node._index;
				StackPushFront(expr);
				return;
			}

		case Disassembler::OpCodes::LOAD_ATTR:
			{
				unsigned offset = oparg;
				expr_ty expr = alloc<expr_ty>();
				expr->lineno = _currentline;
				expr->kind = _expr_kind::Attribute_kind;
				expr->v.Attribute.value = StackPopFront();
				expr->v.Attribute.ctx = expr_context_ty::Load;
				expr->v.Attribute.attr = _globals[offset];
				_expressionsByteCodeLocations[expr] = node._index;
				StackPushFront(expr);
				return;
			}

		case Disassembler::OpCodes::STORE_SUBSCR:
			{
				stmt_ty store = alloc<stmt_ty>();
	
				expr_ty slice = StackPopFront();
				expr_ty ar = StackPopFront();
				expr_ty value = StackPopFront();

				expr_ty subscr = alloc<expr_ty>();
				subscr->lineno = _currentline;
				subscr->kind = _expr_kind::Subscript_kind;
				subscr->v.Subscript.ctx = expr_context_ty::Store;
				subscr->v.Subscript.slice = alloc<slice_ty>();
				subscr->v.Subscript.slice->kind = _slice_kind::Index_kind;
				subscr->v.Subscript.slice->v.Index.value = slice;
				subscr->v.Subscript.value = ar;

				if (IsInplace(value))
				{
					if (value->kind != _expr_kind::BinOp_kind)
						ThrowNotImplemented();
					store = alloc<stmt_ty>();
					store->lineno = _currentline;
					store->kind = _stmt_kind::AugAssign_kind;
					store->v.AugAssign.op = value->v.BinOp.op;
					store->v.AugAssign.target = subscr;
					store->v.AugAssign.value = value->v.BinOp.right;
				}
				else
				{
					store->lineno = _currentline;
					store->kind = _stmt_kind::Assign_kind;
					store->v.Assign.value = value;
					store->v.Assign.targets = alloc_asdl_seq(1);
					store->v.Assign.targets->elements[0] = subscr;
				}

				node._kind = BGNode_type::block;
				node.Block._statements.push_back(store);

				AddBGNode(node);
	
				return;
			}

		#pragma endregion

		#pragma region Binary

		case Disassembler::OpCodes::COMPARE_OP:
			{
				cmpop_ty cmpop;
				switch (oparg)
				{
				case 0: cmpop = cmpop_ty::Lt; break;
				case 4: cmpop = cmpop_ty::Gt; break;
				case 3: cmpop = cmpop_ty::NotEq; break;
				case 2: cmpop = cmpop_ty::Eq; break;
				case 1: cmpop = cmpop_ty::LtE; break;
				case 5: cmpop = cmpop_ty::GtE; break;
				default: 
					throw HybridPythonResult::NOT_IMPLEMENTED;
				}

				expr_ty cmp = alloc<expr_ty>();
				cmp->lineno = _currentline;
				cmp->kind = _expr_kind::Compare_kind;
				cmp->v.Compare.ops = alloc_asdl_int_seq(1);
				cmp->v.Compare.comparators = alloc_asdl_seq(1);

				cmp->v.Compare.ops->elements[0] = cmpop;
				cmp->v.Compare.comparators->elements[0] = StackPopFront();
				cmp->v.Compare.left = StackPopFront();

				_expressionsByteCodeLocations[cmp] = node._index;

				StackPushFront(cmp);

				return;
			}


		case Disassembler::OpCodes::BINARY_POWER:
		case Disassembler::OpCodes::BINARY_MULTIPLY:
		case Disassembler::OpCodes::BINARY_MODULO:
		case Disassembler::OpCodes::BINARY_ADD:
		case Disassembler::OpCodes::BINARY_SUBTRACT:
		case Disassembler::OpCodes::BINARY_FLOOR_DIVIDE:
		case Disassembler::OpCodes::BINARY_TRUE_DIVIDE:
		case Disassembler::OpCodes::BINARY_LSHIFT:
		case Disassembler::OpCodes::BINARY_RSHIFT:
		case Disassembler::OpCodes::BINARY_AND:
		case Disassembler::OpCodes::BINARY_XOR:
		case Disassembler::OpCodes::BINARY_OR:
			{
				expr_ty expr = alloc<expr_ty>();
				expr->lineno = _currentline;
				expr->kind = _expr_kind::BinOp_kind;
				expr->v.BinOp.op = GetBinaryOperation(op);
				expr->v.BinOp.right = StackPopFront();
				expr->v.BinOp.left = StackPopFront();

				_expressionsByteCodeLocations[expr] = node._index;
				
				StackPushFront(expr);

				return;
			}

		case Disassembler::OpCodes::BINARY_SUBSCR:
			{
				expr_ty slice = StackPopFront();
				expr_ty ar = StackPopFront();

				expr_ty subscr = alloc<expr_ty>();
				subscr->lineno = _currentline;
				subscr->kind = _expr_kind::Subscript_kind;
				subscr->v.Subscript.ctx = expr_context_ty::Load;
				subscr->v.Subscript.slice = alloc<slice_ty>();
				subscr->v.Subscript.slice->kind = _slice_kind::Index_kind;
				subscr->v.Subscript.slice->v.Index.value = slice; // TODO: check slice type ???
				subscr->v.Subscript.value = ar;

				_expressionsByteCodeLocations[subscr] = node._index;

				StackPushFront(subscr);

				return;
			}

		#pragma endregion

		#pragma region Unary

		case Disassembler::OpCodes::UNARY_POSITIVE:
		case Disassembler::OpCodes::UNARY_NEGATIVE:
		case Disassembler::OpCodes::UNARY_NOT:
		case Disassembler::OpCodes::UNARY_INVERT:
			{
				expr_ty expr = alloc<expr_ty>();
				expr->lineno = _currentline;
				expr->kind = _expr_kind::UnaryOp_kind;
				expr->v.UnaryOp.op = GetUnaryOperation(op);
				expr->v.UnaryOp.operand = StackPopFront();

				_expressionsByteCodeLocations[expr] = node._index;

				StackPushFront(expr);

				return;
			}

		#pragma endregion

		case Disassembler::OpCodes::RETURN_VALUE:
			{
				stmt_ty stmt = alloc<stmt_ty>();
				
				stmt->lineno = _currentline;
				stmt->kind = _stmt_kind::Return_kind;
				stmt->v.Return.value = StackPopFront();

				node._kind = BGNode_type::block;
				node.Block._statements.push_back(stmt);

				AddBGNode(node);

				_stackforward = false;
				
				return;
			}

		case Disassembler::OpCodes::CALL_FUNCTION:
			{
				// https://docs.python.org/3.6/library/dis.html#opcode-CALL_FUNCTION
				expr_ty call = alloc<expr_ty>();
				call->lineno = _currentline;
				call->kind = _expr_kind::Call_kind;
				std::vector<expr_ty> args;
				for (int k = 0; k < (int)oparg; ++k)
				{
					// last argument at top of stack
					args.insert(args.begin(), StackPopFront());
				}
				call->v.Call.func = StackPopFront();
				call->v.Call.keywords = alloc_asdl_seq(0); // empty sequence expected, not nullptr
				call->v.Call.args = BuildASDLSequence(args);

				StackPushFront(call);

				return;
			}

		case Disassembler::OpCodes::NOP:
			{
				return;
			}

		#pragma region inplace

		case Disassembler::OpCodes::INPLACE_FLOOR_DIVIDE:
		case Disassembler::OpCodes::INPLACE_TRUE_DIVIDE: 
		case Disassembler::OpCodes::INPLACE_SUBTRACT:
		case Disassembler::OpCodes::INPLACE_MULTIPLY:
		case Disassembler::OpCodes::INPLACE_MODULO:
		case Disassembler::OpCodes::INPLACE_POWER:
		case Disassembler::OpCodes::INPLACE_LSHIFT:
		case Disassembler::OpCodes::INPLACE_RSHIFT:
		case Disassembler::OpCodes::INPLACE_AND:
		case Disassembler::OpCodes::INPLACE_XOR:
		case Disassembler::OpCodes::INPLACE_OR:
		case Disassembler::OpCodes::INPLACE_ADD:
			{
				expr_ty expr = alloc<expr_ty>();
				expr->lineno = _currentline;
				expr->kind = _expr_kind::BinOp_kind;
				expr->v.BinOp.op = GetBinaryOperation(op);
				expr->v.BinOp.right = StackPopFront();
				expr->v.BinOp.left = StackPopFront();

				_expressionsByteCodeLocations[expr] = node._index;
				RegisterInplace(expr);

				StackPushFront(expr);

				return;
			}
		
		case Disassembler::OpCodes::INPLACE_MATRIX_MULTIPLY:
			ThrowNotImplemented();

		#pragma endregion

		#pragma region jump operations
		case Disassembler::OpCodes::JUMP_IF_FALSE_OR_POP:
			{
				unsigned offset = oparg;

				// extract the condition => construct the if expr if necessary
				expr_ty condition = StackPopFront();
				
				// create the condition object
				Condition truecond, falsecond;
				truecond.direct = true;
				truecond.cond = condition;
				falsecond.direct = false;
				falsecond.cond = condition;
				OrCondition falseconditionset = _currentconditions;
				falseconditionset &= falsecond;
				_currentconditions &= truecond;

				// add the condition with false cond at target
				ExprStack targetstack = _stack;
				StackEntry se ; se._entry[falseconditionset] = condition;
				targetstack._stack.push_front(se);
				// at target, set the stack
				_stackbyoffset[offset] = targetstack;

				_conditionsbyoffset[offset] |= falseconditionset;

				node._kind = BGNode_type::branch;
				node.Branch._cond = falsecond;
				node.Branch._target = offset;

				AddBGNode(node);

				return;
			}
		case Disassembler::OpCodes::JUMP_IF_TRUE_OR_POP:
			{
				unsigned offset = oparg;

				// extract the condition => construct the if expr if necessary
				expr_ty condition = StackPopFront();

				// create the condition object
				Condition truecond, falsecond;
				truecond.direct = true;
				truecond.cond = condition;
				falsecond.direct = false;
				falsecond.cond = condition;
				OrCondition trueconditionset = _currentconditions;
				trueconditionset &= truecond;
				_currentconditions &= falsecond;

				// add the condition with false cond at target
				ExprStack targetstack = _stack;
				StackEntry se; se._entry[trueconditionset] = condition;
				targetstack._stack.push_front(se);
				// at target, set the stack
				_stackbyoffset[offset] = targetstack;

				_conditionsbyoffset[offset] |= trueconditionset;

				node._kind = BGNode_type::branch;
				node.Branch._cond = truecond;
				node.Branch._target = offset;

				AddBGNode(node);

				return;
			}
		case Disassembler::OpCodes::POP_JUMP_IF_FALSE:
			{
				unsigned offset = oparg;
				expr_ty condition = StackPopFront();
								
				// get jump target : offset -> save stack status...
				_stackbyoffset[offset] = _stack;
				
				// add a condition
				Condition truecond, falsecond;
				truecond.direct = true;
				truecond.cond = condition;
				falsecond.direct = false;
				falsecond.cond = condition;

				OrCondition falseconditionset = _currentconditions;
				falseconditionset &= falsecond;
				_currentconditions &= truecond;

				_conditionsbyoffset[offset] |= falseconditionset;

				node._kind = BGNode_type::branch;
				node.Branch._cond = falsecond;
				node.Branch._target = offset;

				AddBGNode(node);

				return;
			}
		case Disassembler::OpCodes::POP_JUMP_IF_TRUE:
			{
				unsigned offset = oparg;
				expr_ty condition = StackPopFront();

				// get jump target : offset -> save stack status...
				_stackbyoffset[offset] = _stack;

				// add a condition
				Condition truecond, falsecond;
				truecond.direct = true;
				truecond.cond = condition;
				falsecond.direct = false;
				falsecond.cond = condition;

				OrCondition trueconditionset = _currentconditions;
				trueconditionset &= truecond;
				_currentconditions &= falsecond;

				_conditionsbyoffset[offset] |= trueconditionset;

				node._kind = BGNode_type::branch;
				node.Branch._cond = truecond;
				node.Branch._target = offset;

				AddBGNode(node);

				return;
			}
		case Disassembler::OpCodes::JUMP_FORWARD:
			{
				// 6 JUMP_FORWARD             2 (to 10)
				unsigned target = oparg + index;

				// target conditions and stacks need to be aligned !
				if (_conditionsbyoffset.find(target) != _conditionsbyoffset.end())
					_conditionsbyoffset[target] |= _currentconditions;
				else
					_conditionsbyoffset[target] = _currentconditions;
				if (_stackbyoffset.find(target) != _stackbyoffset.end())
					_stackbyoffset[target] = StackMerge(_stackbyoffset[target], _stack);
				else
					_stackbyoffset[target] = _stack;

				node._kind = BGNode_type::branch;
				node.Branch._cond = Condition(nullptr);
				node.Branch._target = target;

				AddBGNode(node);

				// no stack forwarding after this instruction !
				_stackforward = false;

				return;
			}

		case Disassembler::OpCodes::JUMP_ABSOLUTE:
			{	
				unsigned target = oparg;

				node._kind = BGNode_type::branch;
				node.Branch._cond = Condition(nullptr);
				node.Branch._target = target;

				AddBGNode(node);

				// if jump downwards, this is an if (end of if block)
				if ((int)target > index)
				{

					// target conditions and stacks need to be aligned !
					if (_conditionsbyoffset.find(target) != _conditionsbyoffset.end())
						_conditionsbyoffset[target] |= _currentconditions;
					else
						_conditionsbyoffset[target] = _currentconditions;
					if (_stackbyoffset.find(target) != _stackbyoffset.end())
						_stackbyoffset[target] = StackMerge(_stackbyoffset[target], _stack);
					else
						_stackbyoffset[target] = _stack;

					// no stack forwarding after this instruction !
					_stackforward = false;
				}
				else {
					// this is a loop end => 
					_stackforward = false;
				}
				return;
			}

		#pragma endregion

		#pragma region Loops

		case Disassembler::OpCodes::BREAK_LOOP:
			{
				stmt_ty brk = alloc<stmt_ty>();
				brk->lineno = _currentline;
				brk->kind = _stmt_kind::Break_kind;

				node._kind = BGNode_type::loopevent;
				node.Loopevent._kind = BGNode_loopevent::loop_break;
				node.Loopevent.LoopBreak._stmt = brk;

				AddBGNode(node);

				return;
			}

		case Disassembler::OpCodes::SETUP_LOOP:
			{
				unsigned endloop = index + oparg;

				node._kind = BGNode_type::loopevent;
				node.Loopevent._kind = BGNode_loopevent::loop_start;
				node.Loopevent.LoopStart._endloop = endloop;

				AddBGNode(node);

				#if 0
				Loop l; 
				l.startindex = index;
				l.endindex = endloop;
				l._cond = _currentconditions;
				
				// prepare a statement - begin with a while
				stmt_ty loop = alloc<stmt_ty>();
				loop->lineno = _currentline;
				// set to while by default => FOR_ITER op code will change type.
				loop->kind = _stmt_kind::While_kind;

				l._stmt = loop;

				_loops.push_front(l); // link between current block stack entry and loops

				AddStatement(loop);
				#endif
				return;
			}

		case Disassembler::OpCodes::GET_ITER:
			{
				node._kind = BGNode_type::loopevent;
				node.Loopevent._kind = BGNode_loopevent::loop_getiter;
				node.Loopevent.GetIter._range = StackPopFront();

				AddBGNode(node);

				// done
				return ;
			}

		case Disassembler::OpCodes::FOR_ITER:
			{
				// TODO: here current block should be empty... (besides for statement)

				// push stack to target -- its actually the FOR_ITER that does the jump.
				unsigned target = oparg + index;
				// target conditions and stacks need to be aligned !
				if (_conditionsbyoffset.find(target) != _conditionsbyoffset.end())
					_conditionsbyoffset[target] |= _currentconditions;
				else
					_conditionsbyoffset[target] = _currentconditions;
				if (_stackbyoffset.find(target) != _stackbyoffset.end())
					_stackbyoffset[target] = StackMerge(_stackbyoffset[target], _stack);
				else
					_stackbyoffset[target] = _stack;

				node._kind = BGNode_type::loopevent;
				node.Loopevent._kind = BGNode_loopevent::loop_foriter;
				node.Loopevent.ForIter._endloop = target;

				// TODO : handle large argument (more than 256 args+locals)
				// next instruction should be a STORE => get it !
				switch (codes[index])
				{
					case Disassembler::OpCodes::STORE_FAST:
						{
							expr_ty target = alloc<expr_ty>();
							target->lineno = _currentline;
							target->kind = _expr_kind::Name_kind;
							target->v.Name.ctx = expr_context_ty::Store;
							target->v.Name.id = _varnames[codes[index + 1]];

							node.Loopevent.ForIter._target = target;

							break;
						}
					default: 
						throw HybridPythonResult::NOT_IMPLEMENTED;
				}
				index += 2; // INSTRUCTION IS CONSUMED HERE => VERIFY IT IS OKAY OTHER PLACES...
				
				// verify loop end ? => there shall be a POP_BLOCK there anyway...

				AddBGNode(node);

				return;
			}

		case Disassembler::OpCodes::POP_BLOCK:
			{
				node._kind = BGNode_type::loopevent;
				node.Loopevent._kind = BGNode_loopevent::loop_end;
				
				AddBGNode(node);

				return;

				/*
				// get the loop
				Loop l = _loops.front();
				std::vector<stmt_ty> body;

				switch (l._stmt->kind)
				{
					case _stmt_kind::While_kind:
						{
							// unwind blocks to while : should be an empty block, and a block with the condition
							StatementBlock sb = _blocks.front(); _blocks.pop_front() ;
							if (sb._statements.size() != 0)
								throw HybridPythonResult::DISASM_INTERNAL_STACK_ERROR;
							if (_blocks.front()._statements.size() == 0)
								throw HybridPythonResult::DISASM_INTERNAL_STACK_ERROR;
							StatementBlock body = _blocks.front(); _blocks.pop_front();

							stmt_ty loopstmt = _blocks.front()._statements.back();
							if (loopstmt != l._stmt)
								throw HybridPythonResult::DISASM_INTERNAL_STACK_ERROR;

							// get the condition
							AndCondition loopcond = GetCommonConditions(body._cond);
							AndCondition basecond = GetCommonConditions(_blocks.front()._cond);

							if (!loopcond.issub(basecond))
								throw HybridPythonResult::DISASM_INTERNAL_STACK_ERROR;

							AndCondition discr = loopcond.knowing(basecond);
							if (discr._conds.size() != 1)
								throw HybridPythonResult::DISASM_INTERNAL_STACK_ERROR;

							if (!(discr._conds[0].direct))
								throw HybridPythonResult::NOT_IMPLEMENTED;

							OrCondition check = _blocks.front()._cond;
							check &= discr._conds[0];
							if (body._cond != check)
								throw HybridPythonResult::DISASM_INTERNAL_STACK_ERROR;

							loopstmt->v.While.test = discr._conds[0].cond;
							loopstmt->v.While.body = BuildASDLSequence(body._statements);
							loopstmt->v.While.orelse = nullptr; // may be filled-in later on.

							// repush the else block 
							_blocks.push_front(sb);
							return;
						}
					case _stmt_kind::For_kind:
						{
							StatementBlock body = _blocks.front(); _blocks.pop_front();

							stmt_ty loopstmt = _blocks.front()._statements.back();
							if (loopstmt != l._stmt)
								throw HybridPythonResult::DISASM_INTERNAL_STACK_ERROR;
							
							loopstmt->v.For.body = BuildASDLSequence(body._statements);
							loopstmt->v.For.orelse = nullptr; // may be filled-in later on.

							// block for else 
							_blocks.push_front(StatementBlock(_currentconditions));
							return;
						}
					default:
						throw HybridPythonResult::NOT_IMPLEMENTED;
				}
				*/
			}
		#pragma endregion

		#pragma region Stack operations

		case Disassembler::OpCodes::ROT_THREE:
			{
				// TODO: make sure conditions are the same
				StackEntry st0 = _stack._stack.front(); _stack._stack.pop_front();
				StackEntry st1 = _stack._stack.front(); _stack._stack.pop_front();
				StackEntry st2 = _stack._stack.front(); _stack._stack.pop_front();

				_stack._stack.push_front(st0);
				_stack._stack.push_front(st2);
				_stack._stack.push_front(st1);

				return;
			}

		case Disassembler::OpCodes::ROT_TWO:
		{
			// TODO: make sure conditions are the same
			StackEntry st0 = _stack._stack.front(); _stack._stack.pop_front();
			StackEntry st1 = _stack._stack.front(); _stack._stack.pop_front();

			_stack._stack.push_front(st0);
			_stack._stack.push_front(st1);

			return;
		}

		case Disassembler::OpCodes::DUP_TOP_TWO:
			{
				// TODO: make sure conditions are the same
				StackEntry st0 = _stack._stack.front(); _stack._stack.pop_front();
				StackEntry st1 = _stack._stack.front(); _stack._stack.pop_front();

				_stack._stack.push_front(st1);
				_stack._stack.push_front(st0);
				_stack._stack.push_front(st1);
				_stack._stack.push_front(st0);

				return;
			}

		case Disassembler::OpCodes::DUP_TOP:
			{
				StackEntry st0 = _stack._stack.front();
				
				_stack._stack.push_front(st0);

				return;
			}

		case Disassembler::OpCodes::POP_TOP:
			{
				// expression statement
				expr_ty front = StackPopFront();

				stmt_ty stmt = alloc<stmt_ty>();
				stmt->lineno = _currentline;
				stmt->kind = _stmt_kind::Expr_kind;
				stmt->v.Expr.value = front;

				node._kind = BGNode_type::block;
				node.Block._statements.push_back(stmt);

				AddBGNode(node);

				return;
			}

		#pragma endregion

		case Disassembler::OpCodes::RAISE_VARARGS:
			{
				unsigned count = oparg;
				
				stmt_ty stmt = alloc<stmt_ty>();
				stmt->lineno = _currentline;
				stmt->kind = _stmt_kind::Raise_kind;
				stmt->v.Raise.cause = nullptr;
				stmt->v.Raise.exc = StackPopFront();

				node._kind = BGNode_type::block;
				node.Block._statements.push_back(stmt);

				AddBGNode(node);

				return;
			}

		case Disassembler::OpCodes::BINARY_MATRIX_MULTIPLY:
		case Disassembler::OpCodes::GET_AITER:
		case Disassembler::OpCodes::GET_ANEXT:
		case Disassembler::OpCodes::BEFORE_ASYNC_WITH:
		case Disassembler::OpCodes::DELETE_SUBSCR:
		case Disassembler::OpCodes::GET_YIELD_FROM_ITER:
		case Disassembler::OpCodes::PRINT_EXPR:
		case Disassembler::OpCodes::LOAD_BUILD_CLASS:
		case Disassembler::OpCodes::YIELD_FROM:
		case Disassembler::OpCodes::GET_AWAITABLE:
		case Disassembler::OpCodes::WITH_CLEANUP_START:
		case Disassembler::OpCodes::WITH_CLEANUP_FINISH:
		case Disassembler::OpCodes::IMPORT_STAR:
		case Disassembler::OpCodes::SETUP_ANNOTATIONS:
		case Disassembler::OpCodes::YIELD_VALUE:
		case Disassembler::OpCodes::END_FINALLY:
		case Disassembler::OpCodes::POP_EXCEPT:
		case Disassembler::OpCodes::HAVE_ARGUMENT:
		//case Disassembler::OpCodes::STORE_NAME:
		case Disassembler::OpCodes::DELETE_NAME:
		case Disassembler::OpCodes::UNPACK_SEQUENCE:
		case Disassembler::OpCodes::UNPACK_EX:
		case Disassembler::OpCodes::STORE_ATTR:
		case Disassembler::OpCodes::DELETE_ATTR:
		case Disassembler::OpCodes::STORE_GLOBAL:
		case Disassembler::OpCodes::DELETE_GLOBAL:
		case Disassembler::OpCodes::LOAD_NAME:
		case Disassembler::OpCodes::BUILD_TUPLE:
		case Disassembler::OpCodes::BUILD_LIST:
		case Disassembler::OpCodes::BUILD_SET:
		case Disassembler::OpCodes::BUILD_MAP:
		case Disassembler::OpCodes::IMPORT_NAME:
		case Disassembler::OpCodes::IMPORT_FROM:
		case Disassembler::OpCodes::CONTINUE_LOOP:
		case Disassembler::OpCodes::SETUP_EXCEPT:
		case Disassembler::OpCodes::SETUP_FINALLY:
		case Disassembler::OpCodes::DELETE_FAST:
		case Disassembler::OpCodes::STORE_ANNOTATION:
		case Disassembler::OpCodes::MAKE_FUNCTION:
		case Disassembler::OpCodes::BUILD_SLICE:
		case Disassembler::OpCodes::LOAD_CLOSURE:
		case Disassembler::OpCodes::STORE_DEREF:
		case Disassembler::OpCodes::DELETE_DEREF:
		case Disassembler::OpCodes::CALL_FUNCTION_KW:
		case Disassembler::OpCodes::CALL_FUNCTION_EX:
		case Disassembler::OpCodes::SETUP_WITH:
		case Disassembler::OpCodes::EXTENDED_ARG:
		case Disassembler::OpCodes::LIST_APPEND:
		case Disassembler::OpCodes::SET_ADD:
		case Disassembler::OpCodes::MAP_ADD:
		case Disassembler::OpCodes::LOAD_CLASSDEREF:
		case Disassembler::OpCodes::BUILD_LIST_UNPACK:
		case Disassembler::OpCodes::BUILD_MAP_UNPACK:
		case Disassembler::OpCodes::BUILD_MAP_UNPACK_WITH_CALL:
		case Disassembler::OpCodes::BUILD_TUPLE_UNPACK:
		case Disassembler::OpCodes::BUILD_SET_UNPACK:
		case Disassembler::OpCodes::SETUP_ASYNC_WITH:
		case Disassembler::OpCodes::FORMAT_VALUE:
		case Disassembler::OpCodes::BUILD_CONST_KEY_MAP:
		case Disassembler::OpCodes::BUILD_STRING:
		case Disassembler::OpCodes::BUILD_TUPLE_UNPACK_WITH_CALL:
			ThrowNotImplemented();
		default:
			ThrowNotImplemented();
	};
}

void Disassembler::MergeBlockStatements()
{
	// merge block statements of same condition
	for (auto iter = _branchinggraph.begin(); iter != _branchinggraph.end(); ++iter)
	{
		if (iter->second._kind == BGNode_type::block)
		{
			// push to next if exists
			auto next = iter; ++next;
			if ((next->second._kind == BGNode_type::block) &&
				(next->second._cond == iter->second._cond))
			{
				for (int k = 0; k < next->second.Block._statements.size(); ++k)
				{
					iter->second.Block._statements.push_back(next->second.Block._statements[k]);
				}
				next->second.Block._statements = iter->second.Block._statements;
				iter->second.Block._statements.clear();
			}
		}
	}
}

void Disassembler::FeedArriveFrom()
{
	// feed arrive from
	for (auto iter = _branchinggraph.begin(); iter != _branchinggraph.end(); ++iter)
	{
		switch (iter->second._kind)
		{
		case BGNode_type::block:
		{
			// next is fed with arrive from
			auto next = iter;
			++next;
			if (next != _branchinggraph.end())
				next->second._arrivefrom.push_back(iter->first);
		}
		break;
		case BGNode_type::branch:
		{
			unsigned target = iter->second.Branch._target;
			auto entry = _branchinggraph.lower_bound(target);
			/* TODO: necessary ??? / check arrive from
			if (entry->first != target)
			{
				// check arrive in first statement
				if (entry->second._kind != BGNode_type::block)
					throw HybridPythonResult::DISASM_INTERNAL_STACK_ERROR;
			}*/
			entry->second._arrivefrom.push_back(iter->first);
			// if conditional jump, 
			if (iter->second.Branch._cond.cond != nullptr)
			{
				// next is fed with arrive from
				auto next = iter;
				++next;
				if (next != _branchinggraph.end())
					next->second._arrivefrom.push_back(iter->first);
			}
		}
		break;
		case BGNode_type::loopevent:
		{
			switch (iter->second.Loopevent._kind)
			{
			case BGNode_loopevent::loop_foriter:
				// may go to end of loop
			{
				unsigned target = iter->second.Loopevent.ForIter._endloop;
				auto entry = _branchinggraph.lower_bound(target);
				entry->second._arrivefrom.push_back(iter->first);
			}
			// jumpover to next case : also go to next instruction -- FOR_ITER is like a conditional jump.
			case BGNode_loopevent::loop_getiter:
			case BGNode_loopevent::loop_end: // when foriter is done, it jumps to loop_end, as while does
			case BGNode_loopevent::loop_start:
			{
				// next is fed with arrive from
				auto next = iter;
				++next;
				if (next != _branchinggraph.end())
					next->second._arrivefrom.push_back(iter->first);
			}
			break;
			case BGNode_loopevent::loop_break:
				// cannot do anything at this stage, need location stack
				break;
			}
		}
		break;
		default:
			ThrowInternalStackError();
		}
		if (iter->second._kind != BGNode_type::branch) continue;
	}
}

void Disassembler::RemoveUnreachableCode()
{
	// remove code that arrives from nowhere (can occur when jump targets are optimized
	std::vector<unsigned> removekeys;
	auto iter = _branchinggraph.begin(); 
	// skip root entry that arrives from nowhere by construction
	++iter;
	for (; iter != _branchinggraph.end(); ++iter)
	{
		if (iter->second._arrivefrom.size() == 0) removekeys.push_back(iter->first);
	}
	for (int k = 0; k < removekeys.size(); _branchinggraph.erase(removekeys[k++])) {}
}

Disassembler::BGNodeLocationOption Disassembler::BGNodeLocationScenario::reduce()
{
	if (_options.size() < 1)
		ThrowInternalStackError();
	// merge entries
	while (_options.size() != 1)
	{
		bool found = false;
		for (int k = 0 ; k < _options.size() ; ++k)
		{
			for (int j = k+1 ; j < _options.size() ; ++j)
			{
				if (_options[k].complements(_options[j]))
				{
					_options[k]._location.pop_front();
					_options.erase(_options.begin() + j);
					found = true;
					break;
				}
			}
		}
		if (!found) // cannot be reduced.
			ThrowInternalStackError();
	}
	return _options[0];
}

void Disassembler::AssignLocations()
{
	// first entry gets "allpath" scenario
	_branchinggraph.begin()->second._locscenario.addoption(BGNodeLocationOption());

	// push scenarii and process arrive from
	unsigned previndex = 0;
	std::deque<unsigned> loopends; // stack of loop ends.
	for (auto iter = _branchinggraph.begin(); iter != _branchinggraph.end(); previndex = iter->first, ++iter)
	{
		// merge scenario options
		iter->second._location = iter->second._locscenario.reduce();

		// push location to targets
		switch (iter->second._kind)
		{
			case BGNode_type::block:
				{
					// assign to next
					auto next = iter; ++next;
					if (next != _branchinggraph.end())
						next->second._locscenario.addoption(iter->second._location);
				}
				break;
			case BGNode_type::branch:
				{
					// get target
					unsigned target = iter->second.Branch._target;
					if (target > iter->first)
					{
						auto found = _branchinggraph.lower_bound(target);
						BGNodeLocationOption jumpopt = iter->second._location;
						BGNodeLocationOption contopt = iter->second._location;
						if (iter->second.Branch._cond.cond != nullptr)
						{
							// if (cond.direct == false => if, otherwise notimpl
							if (iter->second.Branch._cond.direct)
							{
								jumpopt._location.push_front(BGNodeLocation::loc_if(iter->first));
								contopt._location.push_front(BGNodeLocation::loc_else(iter->first));
							} else {
								jumpopt._location.push_front(BGNodeLocation::loc_else(iter->first));
								contopt._location.push_front(BGNodeLocation::loc_if(iter->first));
							}
							auto next = iter; ++next;
							if (next != _branchinggraph.end())
								next->second._locscenario.addoption(contopt);
						}
						if (found != _branchinggraph.end())
							found->second._locscenario.addoption(jumpopt);
					}
					else {
						// if non conditional, continue statement => no-op, otherwise, next
						if (iter->second.Branch._cond.cond != nullptr)
						{
							// if (cond.direct == false => if, otherwise notimpl
							if (iter->second.Branch._cond.direct)
								ThrowNotImplemented();
							BGNodeLocationOption contopt = iter->second._location;
							contopt._location.push_front(BGNodeLocation::loc_if(iter->first));
							auto next = iter; ++next;
							if (next != _branchinggraph.end())
								next->second._locscenario.addoption(contopt);
						}
					}
				}
				break;
			case BGNode_type::loopevent:
				{
					switch (iter->second.Loopevent._kind)
					{
						case BGNode_loopevent::loop_start:
							{
								BGNodeLocationOption enter = iter->second._location;
								unsigned bodystart;
								// if followed by foriter => for
								auto next = iter; ++next;
								if (next->second._kind == BGNode_type::loopevent)
								{
									// FOR LOOP - start,getiter,foriter
									if (next->second.Loopevent._kind != BGNode_loopevent::loop_getiter)
										ThrowInternalStackError();
									auto foriter = next; ++foriter;
									bodystart = foriter->first;
								} else {
									// WHILE LOOP
									bodystart = next->first;
								}
								unsigned endloop = iter->second.Loopevent.LoopStart._endloop;
								loopends.push_back(endloop);
								enter._location.push_front(BGNodeLocation::loc_loop(iter->first, endloop, bodystart));
								if (next != _branchinggraph.end())
									next->second._locscenario.addoption(enter);
								auto found = _branchinggraph.lower_bound(endloop);
								if (found != _branchinggraph.end())
									found->second._locscenario.addoption(iter->second._location);

								break;
							}
						case BGNode_loopevent::loop_foriter:
							{
								unsigned endbody = iter->second.Loopevent.ForIter._endloop;
								BGNodeLocationOption leave = iter->second._location;
								if (leave.front()._kind != BGNodeLocation_type::loc_loop)
									ThrowInternalStackError();
								leave._location.pop_front();
								auto found = _branchinggraph.lower_bound(endbody);
								if (found != _branchinggraph.end())
									found->second._locscenario.addoption(leave);
								// also assign to next. => no break
							}
						case BGNode_loopevent::loop_getiter:
						case BGNode_loopevent::loop_break:
							{
								// assign to next
								auto next = iter; ++next;
								if (next != _branchinggraph.end())
									next->second._locscenario.addoption(iter->second._location);
							}
							// nothing here
							break;
						case BGNode_loopevent::loop_end:
							{
								// nothing to do here !
							}
							break;
						default:
							ThrowInternalStackError();
					}
				}
				break;
			default:
				ThrowInternalStackError();
		}
	}

	// assign locations 
}

void Disassembler::Process()
{
	_stackforward = false;
	_prevlnotab = 0;
	_currentline = _firstlineno;
	_currentlnotab = _lnotab;

	_currentconditions = OrCondition::all();
	_conditionsbyoffset[0] = _currentconditions;

	for (int index = 0; index < _codelen; )
	{
		// maintain line number
		if (((int)(*_currentlnotab) + _prevlnotab) == index)
		{
			_prevlnotab = index;
			_currentline += _currentlnotab[1];
			_currentlnotab += 2;
		}
		// stack forwarding operations
		if (_stackforward)
		{
			if (_stackbyoffset.find(index) != _stackbyoffset.end())
				_stackbyoffset[index] = StackMerge(_stackbyoffset[index], _stack);
			else
				_stackbyoffset[index] = _stack;

			// condition forwarding ...
			if (_conditionsbyoffset.find(index) != _conditionsbyoffset.end())
				_conditionsbyoffset[index] |= _currentconditions;
			else
				_conditionsbyoffset[index] = _currentconditions;
		}
		_stack = _stackbyoffset[index]; // should be empty at first iteration
		_currentconditions = _conditionsbyoffset[index]; // should be empty at first iteration

		// close loops 

		AppendCode(_code, index);
	}

	MergeBlockStatements();
	FeedArriveFrom();
	RemoveUnreachableCode();
	AssignLocations();

}

std::pair<unsigned,unsigned> Disassembler::GetLocationRange(const BGNodeLocationOption& loc, unsigned from, unsigned to)
{
	if (loc.size() == 0) return std::pair<unsigned, unsigned>(from, to);
	// from should be valid and have proper location
	auto iter = _branchinggraph.find(from);
	if (iter == _branchinggraph.end())
		ThrowInternalStackError();

	while (iter->second._location.issub(loc))
	{
		++iter ;
		if (iter->first > to)
			return std::pair<unsigned,unsigned>(from,to);
	}
	// rewind once => inclusive
	--iter;
	return std::pair<unsigned, unsigned>(from,iter->first);
}

std::vector<stmt_ty> Disassembler::ExtractBlock(unsigned from, unsigned to)
{
	if (to < from) return std::vector<stmt_ty>();
	if (_branchinggraph.find(from) == _branchinggraph.end())
		ThrowInternalStackError();

	std::vector<stmt_ty> result ;
	
	// base location of the whole block.
	BGNodeLocationOption loc = _branchinggraph[from]._location;
	unsigned index = from;

	while (index <= to)
	{
		auto current = _branchinggraph.find(index);

		// get the location
		auto location = current->second._location;

		// different location ?
		if (location != loc)
		{
			ThrowInternalStackError();
		}
		// while location is the same, accumulate
		else //  (location == loc)
		{
			switch (current->second._kind)
			{
				case BGNode_type::block:
					{
						for (int k = 0; k < current->second.Block._statements.size(); ++k)
						{
							// ==== STMT ====
							result.push_back(current->second.Block._statements[k]);
							// ==== STMT ====
						}
						// go to the next index
						index = (++current)->first;
						continue;
					}
				case BGNode_type::branch:
					{
						// can be a continue statement
						if (current->second.Branch._target < index)
						{
							// location needs to be the same
							if (location != loc)
								ThrowInternalStackError();

							bool found = false;
							// look for loop in stack
							for (auto iter = location._location.begin(); iter != location._location.end(); ++iter)
							{
								if (iter->_kind == BGNodeLocation_type::loc_loop)
								{
									if (_branchinggraph.lower_bound(current->second.Branch._target)->first == iter->v.Loop.bodystart)
									{
										found = true;

										break;
									}
								}
							}
							if (!found)
								ThrowInternalStackError();

							// do we have a condition ?
							if (current->second.Branch._cond.cond != nullptr)
							{
								// conditionnally jump to upper, means the condition is down-till end of loop body
								auto ifbodynode = current; ++ifbodynode;
								std::vector<stmt_ty> ifblock = ExtractBlock(ifbodynode->first, to);

								// build the if statement 
								stmt_ty ifstmt = alloc<stmt_ty>();
								ifstmt->lineno = current->second._sourceline;
								ifstmt->kind = _stmt_kind::If_kind;
								if (current->second.Branch._cond.direct) // cond is the cond of the jump => reversed !
									ThrowInternalStackError();
								ifstmt->v.If.test = current->second.Branch._cond.cond;
								ifstmt->v.If.body = BuildASDLSequence(ifblock);
								ifstmt->v.If.orelse = nullptr;

								// ==== STMT ====
								result.push_back(ifstmt);
								// ==== STMT ====

								auto next = _branchinggraph.lower_bound(to);
								if (next->first <= to) ++next;
								index = next->first;
								continue;

							} else {
								stmt_ty cont = alloc<stmt_ty>();
								cont->lineno = current->second._sourceline;
								cont->kind = _stmt_kind::Continue_kind;

								// ==== STMT ====
								result.push_back(cont);
								// ==== STMT ====
							}
							// go to the next index
							index = (++current)->first;
							continue;
						}
						else if (current->second.Branch._cond.cond == nullptr)
						{
							// no if statement => verify last statement
							if (index == to)
							{
								// break the loop
								index = to+1;
								continue;
							} else 
								ThrowInternalStackError();
						}
						// if statement
						else {
							auto ifloc = location;
							auto elseloc = location;
							ifloc._location.push_front(BGNodeLocation::loc_if(current->first));
							elseloc._location.push_front(BGNodeLocation::loc_else(current->first));
							
							// get its range
							// go to next instruction
							unsigned ifstart = (++(_branchinggraph.lower_bound(from)))->first;
							std::pair<unsigned,unsigned> ifrange = GetLocationRange(ifloc, ifstart, to);
							unsigned elsestart = (++(_branchinggraph.lower_bound(ifrange.second)))->first;
							std::pair<unsigned,unsigned> elserange = GetLocationRange(elseloc, elsestart, to);

							std::vector<stmt_ty> ifblock = ExtractBlock(ifrange.first, ifrange.second);
							std::vector<stmt_ty> elseblock = ExtractBlock(elserange.first, elserange.second);

							stmt_ty stmt = nullptr;

							// if else block is Raise => may be an assert
							if ((elseblock.size() == 1) && (elseblock[0]->kind == _stmt_kind::Raise_kind))
							{
								expr_ty exc = elseblock[0]->v.Raise.exc;
								if ((exc->kind != _expr_kind::Name_kind) &&
									(exc->kind != _expr_kind::Call_kind)) ThrowNotImplemented();

								std::string excname;
								if (exc->kind == _expr_kind::Name_kind) excname = UNICODE_TO_STRING(exc->v.Name.id);
								else if (exc->kind == _expr_kind::Call_kind) excname = UNICODE_TO_STRING(exc->v.Call.func->v.Name.id);
								// TODO : more assertions for function call...
								if (excname != std::string("AssertionError")) ThrowNotImplemented();
								if (ifblock.size() != 0) ThrowNotImplemented();
								// Build the assert statement
								stmt_ty asrt = alloc<stmt_ty>();
								asrt->lineno = current->second._sourceline;
								asrt->kind = _stmt_kind::Assert_kind;
								asrt->v.Assert.msg = exc->kind == _expr_kind::Call_kind ? (expr_ty)(exc->v.Call.args->elements[0]) : nullptr;
								asrt->v.Assert.test = current->second.Branch._cond.cond;

								stmt = asrt;
							}
							else
							{
								// build the if statement 
								stmt_ty ifstmt = alloc<stmt_ty>();
								ifstmt->lineno = current->second._sourceline;
								ifstmt->kind = _stmt_kind::If_kind;
								if (current->second.Branch._cond.direct) // cond is the cond of the jump => reversed !
									ThrowInternalStackError();
								ifstmt->v.If.test = current->second.Branch._cond.cond;
								ifstmt->v.If.body = BuildASDLSequence(ifblock);
								ifstmt->v.If.orelse = BuildASDLSequence(elseblock);

								stmt = ifstmt;
							}

							// ==== STMT ====
							result.push_back(stmt);
							// ==== STMT ====

							// go to next index
							index = (++(_branchinggraph.lower_bound(elserange.second)))->first;
							continue;
						}
					}
				case BGNode_type::loopevent:
				{
					// which loop event
					switch (current->second.Loopevent._kind)
					{
					case BGNode_loopevent::loop_end:
					{
						// this may happen at the end of while loops => empty statement
						index = (++current)->first;
						continue;
					}
					case BGNode_loopevent::loop_break:
					{
						// ==== STMT ====
						result.push_back(current->second.Loopevent.LoopBreak._stmt);
						// ==== STMT ====

						index = (++current)->first;
						continue;
					}
					case BGNode_loopevent::loop_start:
					{
						// next instruction has the loop range
						auto loopfirst = current; ++loopfirst;
						std::pair<unsigned, unsigned> looprange = GetLocationRange(loopfirst->second._location, loopfirst->first, to);
						if (loopfirst->second._kind == BGNode_type::loopevent)
						{
							if (loopfirst->second.Loopevent._kind != BGNode_loopevent::loop_getiter)
								ThrowInternalStackError();
							// FOR LOOP
							auto getiternode = loopfirst++;
							auto foriternode = loopfirst++;
							auto bodyfirst = loopfirst;

							std::pair<unsigned, unsigned> bodyrange = GetLocationRange(bodyfirst->second._location, 
										bodyfirst->first, 
										foriternode->second.Loopevent.ForIter._endloop);
							std::vector<stmt_ty> body = ExtractBlock(bodyrange.first, bodyrange.second);

							// remove last continue statement -- if not removed by unreachable code statement
							if (body.back()->kind == _stmt_kind::Continue_kind)
								body.pop_back();

							// ORELSE IS TODO 

							stmt_ty forstmt = alloc<stmt_ty>();
							forstmt->lineno = current->second._sourceline;
							forstmt->kind = _stmt_kind::For_kind;
							forstmt->v.For.target = foriternode->second.Loopevent.ForIter._target;
							forstmt->v.For.iter = getiternode->second.Loopevent.GetIter._range;
							forstmt->v.For.body = BuildASDLSequence(body);
							forstmt->v.For.orelse = nullptr;
							
							// ==== STMT ====
							result.push_back(forstmt);
							// ==== STMT ====

							auto found = _branchinggraph.lower_bound(looprange.second);
							++found;
							// TODO: verify loop is popped !
							index = found->first;
							continue;
						}
						else
						{
							expr_ty cond = nullptr;
							// condition ?
							if (loopfirst->second._kind == BGNode_type::branch)
							{
								if (loopfirst->second.Branch._cond.direct)
									ThrowNotImplemented();
								cond = loopfirst->second.Branch._cond.cond;
								++loopfirst;
							}

							std::pair<unsigned, unsigned> bodyrange = GetLocationRange(loopfirst->second._location, loopfirst->first, looprange.second);
							std::vector<stmt_ty> body = ExtractBlock(bodyrange.first, bodyrange.second);
							// remove last continue statement -- if not removed by unreachable code statement
							if (body.back()->kind == _stmt_kind::Continue_kind)
								body.pop_back();

							// ORELSE IS TODO: std::pair<unsigned, unsigned> elserange = GetLocationRange(

							stmt_ty whilestmt = alloc<stmt_ty>();
							whilestmt->lineno = current->second._sourceline;
							whilestmt->kind = _stmt_kind::While_kind;
							whilestmt->v.While.test = cond;
							whilestmt->v.While.body = BuildASDLSequence(body);
							whilestmt->v.While.orelse = nullptr;

							// ==== STMT ====
							result.push_back(whilestmt) ;
							// ==== STMT ====

							auto found = _branchinggraph.lower_bound(looprange.second);
							++found;
							// TODO: verify loop is popped !
							index = found->first;
							continue;
						}
					}
					default:
						ThrowInternalStackError();
				}
			}
			}
		}
	}

	#if 0
	std::deque<BGNodeLocation> loc = _branchinggraph[from]._location._location;

	unsigned index = from;

	while (index <= to)
	{
		auto current = _branchinggraph.find(index);
		switch (current->second._kind)
		{
			case BGNode_type::block:
				{
					for (int k = 0; k < current->second.Block._statements.size(); ++k)
					{
						// ==== STMT ====
						result.push_back(current->second.Block._statements[k]);
						// ==== STMT ====
					}
					// go to the next index
					index = (++current)->first;
					continue;
				}
			case BGNode_type::branch:
				{
					// no condition, up jump => its a continue...
					if (current->second.Branch._cond.cond == nullptr)
					{
						if (current->second.Branch._target > index)
						{
							// its a down jump => last instruction of if block => skip and return !
							if (index != to)
								ThrowInternalStackError();

							index = (++current)->first;
							break;

						} else {
							// rewind and look for loop
							int loopstart = -1;
							for (auto iter = loc.begin(); iter != loc.end() ; ++iter)
							{
								if (iter->_kind == BGNodeLocation_type::loc_loop)
									loopstart = iter->v.Loop.start;
							}
							if (loopstart == -1)
								ThrowInternalStackError();
							if ((int)(current->second.Branch._target) == loopstart)
							{
								// continue statement
								stmt_ty cont = alloc<stmt_ty>();
								cont->lineno = current->second._sourceline;
								cont->kind = _stmt_kind::Continue_kind;

								// ==== STMT ====
								result.push_back(cont);
								// ==== STMT ====

								// go to the next index
								index = (++current)->first;
								continue;
							} else
								ThrowInternalStackError();
						}
					} 
					// condition here => entering an if
					else 
					{
						// there is condition => entering an if, next should be an if
						auto next = current; ++next;
						if (next->second._location.front()._kind != BGNodeLocation_type::loc_if)
							ThrowInternalStackError();
						if (!(BGNodeLocation::ispartof(loc, next->second._location._location)))
							ThrowInternalStackError();

						// get the span of the if
						auto ifloc = next->second._location._location;
						auto subseq = next; ++subseq;
						while (BGNodeLocation::ispartof(ifloc, subseq->second._location._location)) ++subseq;
						// get the previous index
						--subseq;
						// extract the if block
						std::vector<stmt_ty> ifblock = ExtractBlock(next->first, subseq->first);
						// if ifblock is empty => (ternary operator) => return empty
						if (ifblock.size() == 0)
						{
							// go to the next index
							index = (++subseq)->first;
							continue;
						}
						
						// check if an elseblock exists
						std::vector<stmt_ty> elseblock;
						next = ++subseq;
						if ((next->second._location.size() >= 1) &&
							(next->second._location.front()._kind == BGNodeLocation_type::loc_else))
						{
							if (!(BGNodeLocation::ispartof(loc, next->second._location._location)))
								ThrowInternalStackError();
							auto elseloc = next->second._location._location;
							while (BGNodeLocation::ispartof(elseloc, subseq->second._location._location)) ++subseq;
							--subseq;

							// extract the else block
							elseblock = ExtractBlock(next->first, subseq->first);
						}

						// build the if block
						stmt_ty ifstmt = alloc<stmt_ty>();
						ifstmt->lineno = current->second._sourceline;
						ifstmt->kind = _stmt_kind::If_kind;
						if (current->second.Branch._cond.direct) // cond is the cond of the jump => reversed !
							ThrowInternalStackError();
						ifstmt->v.If.test = current->second.Branch._cond.cond;
						ifstmt->v.If.body = BuildASDLSequence(ifblock);
						ifstmt->v.If.orelse = BuildASDLSequence(elseblock);

						// ==== STMT ====
						result.push_back(ifstmt);
						// ==== STMT ====

						// go to the next index
						index = (++subseq)->first;
						continue;
					}
				}
			case BGNode_type::loopevent:
				{
					// which loop event
					switch (current->second.Loopevent._kind)
					{
						case BGNode_loopevent::loop_end:
							{
								// this may happen at the end of while loops => empty statement
								index = (++current)->first;
								continue;
							}
						case BGNode_loopevent::loop_break:
							{
								// ==== STMT ====
								result.push_back(current->second.Loopevent.LoopBreak._stmt);
								// ==== STMT ====

								index = (++current)->first;
								continue;
							}
						case BGNode_loopevent::loop_start:
							{
								// entering loop prelude -> we know the end... (after the orelse)
								unsigned loopfullend = current->second.Loopevent.LoopStart._endloop;
								
								auto next = current ; ++next;
								
								auto looploc = next->second._location;

								// branch => While
								if (next->second._kind == BGNode_type::branch)
								{
									if (next->second.Branch._cond.cond == nullptr)
										ThrowInternalStackError();

									// body has the same loc as the next entry
									auto bodystart = next; ++bodystart;
									auto bodyloc = bodystart->second._location._location;
									auto subseq = bodystart; ++subseq;
									while (BGNodeLocation::ispartof(bodyloc, subseq->second._location._location)) ++subseq;
									--subseq;

									std::vector<stmt_ty> body = ExtractBlock(bodystart->first, subseq->first);

									++subseq ;
									// here, should be loopevent::end
									if (subseq->second._kind != BGNode_type::loopevent)
										ThrowInternalStackError();
									if (subseq->second.Loopevent._kind != BGNode_loopevent::loop_end)
										ThrowInternalStackError();

									// go to next iteration == consume loopend
									++subseq;
									// extract orelse (needs testing)
									auto orelsestart = subseq;
									auto orelseloc = orelsestart->second._location;

									subseq = _branchinggraph.lower_bound(loopfullend);
									--subseq;

									std::vector<stmt_ty> orelse = ExtractBlock(orelsestart->first, subseq->first);

									// build the statement
									stmt_ty whilestmt = alloc<stmt_ty>();
									whilestmt->lineno = current->second._sourceline;
									whilestmt->kind = _stmt_kind::While_kind;
									if (!(next->second.Branch._cond.direct))
										throw HybridPythonResult::NOT_IMPLEMENTED;
									whilestmt->v.While.test = next->second.Branch._cond.cond;
									whilestmt->v.While.body = BuildASDLSequence(body);
									whilestmt->v.While.orelse = BuildASDLSequence(orelse);

									// ==== STMT ====
									result.push_back(whilestmt);
									// ==== STMT ====

									index = (++subseq)->first;
									continue;
								}
								// loopevent => For
								else if (next->second._kind == BGNode_type::loopevent)
								{
									// FOR, but expecting get_iter followed by for_iter
									if (next->second.Loopevent._kind != BGNode_loopevent::loop_getiter)
										ThrowInternalStackError();
									auto getiter = next;

									// consume getiter
									++next;
									if (next->second._kind != BGNode_type::loopevent)
										ThrowInternalStackError();
									if (next->second.Loopevent._kind != BGNode_loopevent::loop_foriter)
										ThrowInternalStackError();
									auto foriter = next;

									auto looploc = next->second._location._location;
									auto bodystart = next; ++bodystart;
									auto subseq = bodystart;
									while (BGNodeLocation::ispartof(looploc, subseq->second._location._location)) ++subseq;
									--subseq ;

									// here, should be loopevent::end
									if (subseq->second._kind != BGNode_type::loopevent)
										ThrowInternalStackError();
									if (subseq->second.Loopevent._kind != BGNode_loopevent::loop_end)
										ThrowInternalStackError();

									// subseq shall be loopend => don't take it
									--subseq;

									std::vector<stmt_ty> body = ExtractBlock(bodystart->first, subseq->first);

									// go back to loopend
									++subseq;
									// go to next iteration == consume loopend
									++subseq; 
									// extract orelse (needs testing)
									auto orelsestart = subseq;
									auto orelseloc = orelsestart->second._location;

									subseq = _branchinggraph.lower_bound(loopfullend);
									--subseq;

									std::vector<stmt_ty> orelse = ExtractBlock(orelsestart->first, subseq->first);

									// build the statement
									stmt_ty forstmt = alloc<stmt_ty>();
									forstmt->lineno = current->second._sourceline;
									forstmt->kind = _stmt_kind::For_kind;
									forstmt->v.For.target = foriter->second.Loopevent.ForIter._target;
									forstmt->v.For.iter = getiter->second.Loopevent.GetIter._range;
									forstmt->v.For.body = BuildASDLSequence(body);
									forstmt->v.For.orelse = BuildASDLSequence(orelse);

									// ==== STMT ====
									result.push_back(forstmt);
									// ==== STMT ====

									index = (++subseq)->first;
									continue ;
								}
								else
									ThrowNotImplemented();
							}
						default:
							ThrowInternalStackError();
					}
				}
			default:
				ThrowInternalStackError();
		}
	}
	#endif

	return result;
}

stmt_ty Disassembler::GetFunctionDeclStatement()
{
	stmt_ty func = alloc<stmt_ty>();
	func->lineno = _firstlineno;
	func->kind = _stmt_kind::FunctionDef_kind;

	arguments_ty args = alloc<arguments_ty>();
	func->v.FunctionDef.args = args;
	if (_argcount != 0)
	{
		args->args = alloc_asdl_seq(_argcount);
		for (Py_ssize_t k = 0; k < args->args->size; ++k)
		{
			arg_ty arg = alloc<arg_ty>();
			arg->annotation = nullptr; // CAVEAT : cannot recover annotations from compiled code !
			arg->lineno = _firstlineno;
			arg->arg = _varnames[k];
			args->args->elements[k] = arg;
		}
	}
	else
		args->args = nullptr;
	args->defaults = nullptr; // cannot have defaults here
	args->kwarg = nullptr;
	args->kwonlyargs = nullptr;
	args->kw_defaults = nullptr;
	args->vararg = nullptr;

	std::vector<stmt_ty> block = ExtractBlock(_branchinggraph.begin()->first, _branchinggraph.rbegin()->first);

	// check if last statement is return none, in which case, remove statement (to fit with inspect for comparisons...)
	if ((block.back()->kind == _stmt_kind::Return_kind) &&
		(block.back()->v.Return.value->kind == _expr_kind::Constant_kind) &&
		(block.back()->v.Return.value->v.Constant.value == Py_None))
	{
		block.pop_back();
	}

	func->v.FunctionDef.body = BuildASDLSequence(block);

	func->v.FunctionDef.name = HybPy_UnicodeFromASCII(_name.c_str(), _name.size());
	func->v.FunctionDef.returns = nullptr;

	return func;
}


#pragma endregion
#endif