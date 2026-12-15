// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT

#pragma once

#include "transcoder/HybType.h"
#include "ast/HybAst.h"
#include "transcoder/InferenceKind.h"
#include "core/Errors.h"
#include "core/TargetDialect.h"
#include "transcoder/Scope.h"

/*
typedef enum _operator { Add=1, Sub=2, Mult=3, MatMult=4, Div=5, Mod=6, Pow=7,
						 LShift=8, RShift=9, BitOr=10, BitXor=11, BitAnd=12,
						 FloorDiv=13 } operator_ty;
*/

/// The globals of the function being transcoded: what its names -- intrinsics,
/// math, numpy, intrinsic types -- resolve against.
///
/// Not PyEval_GetGlobals(). That is the globals of whoever *called*
/// processfunction, which is the kernel's own module only when the call is
/// written in the same file. A helper in another module (a decorator, a small
/// Kernel class, a library) saw its own globals instead, found none of the
/// kernel's imports, and produced an untyped kernel that NVRTC rejected with
/// "class uint3 has no member get_attribute".
///
/// Falls back to PyEval_GetGlobals() when nothing is pinned, so a path that
/// does not go through KernelGlobalsScope behaves as before.
PyObject* KernelGlobals();

/// Pins KernelGlobals() to `function`'s __globals__ for the lifetime of the
/// object, and restores the previous value after, so a nested transcode does
/// not leave the outer one pointing at the wrong module. A callable that is
/// not a plain function (a bound method, a builtin) pins nothing.
struct KernelGlobalsScope
{
	explicit KernelGlobalsScope(PyObject* function);
	~KernelGlobalsScope();
	KernelGlobalsScope(const KernelGlobalsScope&) = delete;
	KernelGlobalsScope& operator=(const KernelGlobalsScope&) = delete;
private:
	PyObject* previous;
};

typedef void(_cdecl *LinePrinterCallback)(void* handle, const char* line);
typedef const char*(_cdecl *TypeNameCallback)(void* handle, const char* symbol);

/// The value bound to a module-level name, or null when the name is not one
/// the kernel may read as a constant -- which includes a function, whose name
/// goes through the symbol map instead, and a name the module does not have.
///
/// A PyObject and not a formatted string on purpose: the transcoder already
/// knows how to spell a number as C++, in Express<Num_kind>, and a second
/// copy of that in the writer is a second place for the format to be wrong.
typedef PyObject*(_cdecl *GlobalValueCallback)(void* handle, const char* symbol);
typedef const char*(_cdecl *SymbolMapCallback)(void* handle, const char* symbol);
typedef const char*(_cdecl *FunctionReturnTypeCallback)(void* handle, const char* symbol, int argcount, const char** args);
/// Name of the index-th positional parameter of symbol, or nullptr past the
/// end or when the callee is not a known Python function. Only keyword
/// arguments need it: C++ has positions and nothing else.
typedef const char*(_cdecl *ParameterNameCallback)(void* handle, const char* symbol, int index);
typedef const char*(_cdecl *AttributeTypeCallback)(void* handle, const char* valuetype, const char* attribute);
typedef const char*(_cdecl *IndexerTypeCallback)(void* handle, const char* parentType, const char* indexerType);
typedef const char*(_cdecl *AttributeSetterTypeCallback)(void* handle, const char* valuetype, const char* attribute, const char* rht_type);
typedef const char*(_cdecl *InferTypeCallback)(void* handle, InferenceKind infer, const char* left, const char* right);
typedef void(_cdecl *DefineFunctionReturnCallback)(void* handle, const char* symbol, int argcount, const char** args, const char* returntype);
typedef void(_cdecl *ReturnStatementCallback)(void* handle, const char* returntype);

struct TypedExpression
{
	// Initialized, because resolving keyword arguments resizes a vector of
	// these and fills the slots out of order.
	HybType* _type = nullptr;
	std::string _value;

	static TypedExpression Build(HybType* type, std::string value)
	{
		TypedExpression res;
		res._type = type;
		res._value = value;
		return res;
	}
};

#include <string>
#include <vector>
#include <map>
#include <list>
#include <deque>
#include <set>

std::string GetNameAsString(expr_ty expr);
std::string GetPyObjectAsString(PyObject* o);
void nullPrinterCallback(void* handle, const char* line);

struct Transcoder
{
	// client-side handle
	void* _handle;

	// The GPU language being written; set by the writer that owns this.
	const TargetDialect* _dialect = nullptr;

	// callbacks
	LinePrinterCallback _funcDeclPrinterCallback;
	LinePrinterCallback _funcBodyPrinterCallback;
	LinePrinterCallback _kernelsPrinterCallback;
	TypeNameCallback _typeNameCallback;
	GlobalValueCallback _globalValueCallback;
	SymbolMapCallback _symbolMapCallback;
	FunctionReturnTypeCallback _functionReturnTypeCallback;
	ParameterNameCallback _parameterNameCallback;
	IndexerTypeCallback _indexerTypeCallback;
	AttributeTypeCallback _attributeTypeCallback;
	AttributeSetterTypeCallback _attributeSetterTypeCallback;
	InferTypeCallback _inferTypeCallback;
	DefineFunctionReturnCallback _defineFunctionReturnCallback;
	ReturnStatementCallback _returnStatementCallback;

	// express 
	TypedExpression Express(expr_ty expr);
	TypedExpression Express(slice_ty slice);

	/// Declares the backing store for a list or tuple literal through cb and
	/// returns the thing that refers to it. Not reachable from Express(expr_ty):
	/// a literal needs statements emitted ahead of the one that uses it, and
	/// only a caller that knows where the current statement begins can place
	/// them. The assignment path is that caller.
	TypedExpression ExpressSequenceLiteral(expr_ty expr, LinePrinterCallback cb);

	/// Every index of a tuple subscript, each expressed once.
	std::vector<TypedExpression> ExpressAxes(asdl_seq* elts);

	/// One Python number as a C++ literal. Shared by a numeric literal in the
	/// source and a module-level constant, so both are spelled the same way.
	TypedExpression ExpressNumericObject(PyObject* o);

	/// A module-level name read inside a kernel: its value, folded in as a
	/// literal, or a refusal naming the symbol and what it is bound to.
	TypedExpression ExpressGlobalValue(const std::string& symbol, PyObject* value);

	/// Declares a block's shared memory and returns the thing that refers to
	/// it. Takes the printer for the same reason ExpressSequenceLiteral does,
	/// and more so: __shared__ is a storage qualifier on a declaration, so
	/// there is no expression this could be.
	TypedExpression ExpressSharedBinding(const std::string& name,
		expr_ty call, LinePrinterCallback cb);

	/// True when the call is hybridizer.shared, by identity against the shipped
	/// module rather than by name.
	bool IsSharedAllocation(expr_ty call);

	/// A call to a member of the math module, already-expressed arguments in
	/// hand. Refuses by name every member that is not mapped, which is most of
	/// the reason this is a function and not a line at the call site.
	TypedExpression ExpressMathCall(const std::string& member,
		const std::vector<TypedExpression>& params);

	/// math.pi and the other constants. `shown` is how the user spelled the
	/// way in ("math." or ""), so a refusal quotes their own code back.
	TypedExpression ExpressMathConstant(const std::string& member,
		const std::string& shown);

	/// Declares the storage for a slice of a one-axis array and returns the
	/// thing that refers to it. Takes the printer for the same reason
	/// ExpressSequenceLiteral does: a view needs memory it does not own.
	TypedExpression ExpressSliceBinding(expr_ty expr, LinePrinterCallback cb);

	/// Binds a lambda to a local name: `auto name = [&](...) -> T {...};`.
	/// Takes the printer for the same reason ExpressSequenceLiteral does -- it
	/// emits a statement, and there is no type a lambda could be declared with.
	HybridPythonResult ExpressLambdaAssignment(const std::string& name,
		expr_ty lambda, LinePrinterCallback cb);

	/// Distinguishes two literals written on the same line. Must have an
	/// initializer: Transcoder has a non-trivial default constructor, so
	/// new Transcoder() leaves plain members indeterminate rather than zeroed.
	int _literalcounter = 0;

	// The arenas a target whose dialect has blockParameters (Metal) takes
	// storage from: bytes handed out so far, one arena per thread and one per
	// block. Offsets are fixed when the code is generated, so every thread
	// finds its storage at the same place in its own arena, and every
	// function of a module takes from the same count -- two device functions
	// never share a cell, unless one is recursive.
	unsigned _threadArena = 0;
	unsigned _groupArena = 0;

	/// The offset in `arena` of `bytes` more, 16-aligned.
	static unsigned TakeArena(unsigned& arena, unsigned bytes);

	/// The type a local of type `type` is declared with: its name, except
	/// for a string under a dialect with a stringType.
	std::string LocalTypeName(HybType* type);

	// How many if, for and while bodies the statement being expressed sits
	// in, below the top level of its function; see BindLocal.
	int _blockDepth = 0;
	// The declarations BindLocal moved out of the top-level statement being
	// expressed, for the writer to put ahead of it; taken, and cleared, by
	// HybridPython_TakeHoistedDeclarations.
	std::vector<std::string> _hoisted;

	struct NestedBlock
	{
		Transcoder* _t;
		explicit NestedBlock(Transcoder* t) : _t(t) { ++_t->_blockDepth; }
		~NestedBlock() { --_t->_blockDepth; }
	};

	/// Binds the local `name`, of C++ type `type`, for the first time, to
	/// `value` -- or declares it alone when `value` is empty. At the top of a
	/// function that is a declaration where the statement stands. A Python
	/// local bound inside an if, for or while body lives on past it -- into
	/// the else branch, after the loop -- and a C++ declaration there would
	/// not, so it goes ahead of the top-level statement instead, and the
	/// binding is an assignment.
	void BindLocal(const std::string& type, const std::string& name,
		const std::string& value, LinePrinterCallback cb);

	/// The declaration of a view called `name` in the thread's arena.
	std::string ArenaView(const std::string& name);

	/// Throws NOT_IMPLEMENTED, naming the target and its reason, when the
	/// dialect refuses `name` -- a builtin, or "math.<name>".
	void ThrowIfRefused(const std::string& name);

	// for code organization purposes.
	template <_expr_kind kind> TypedExpression Express(expr_ty expr);
	HybridPythonResult Express(stmt_ty stmt, LinePrinterCallback cp);
	HybridPythonResult ExpressForIterator(expr_ty target, expr_ty iter);

	HybType* InferType(InferenceKind kind, HybType* left, HybType* right);

	std::list<Scope> _scopes; // first is inner-most

	bool IsBuiltinFunc(std::string symbol);


	// function is intrinsic if has a __hybrid_cuda__intrinsic_function__ or __hybrid_cuda__intrinsic_constant__
	// attribute
	enum IntrinsicKind
	{
		NOT_INTRINSIC = 0,
		INTRINSIC_FUNCTION = 1,
		INTRINSIC_CONSTANT = 2, // skip parameters and parenthesis
		INTRINSIC_TYPE = 3, // don't use get_attr
	};
	IntrinsicKind IsIntrinsic(const std::string& name, std::string* intrinsicname);
	/// The C++ name an intrinsic's attribute gives for the target being
	/// written; refuses, naming the intrinsic, when it gives none.
	std::string IntrinsicSpelling(const std::string& name, PyObject* spelling);
	IntrinsicKind IsIntrinsic(expr_ty function, std::string* intrinsicname);
	bool IsDefined(std::string symbol, HybType** found = nullptr)
	{
		// python built-in symbols
		if (IsBuiltinFunc(symbol))
		{
			if (found != nullptr)
				*found = HybType::builtinfunction();
			return true;
		}

		for (auto iter = _scopes.begin(); iter != _scopes.end(); ++iter)
		{
			HybType* type = (*iter).GetSymbolType(symbol);
			if (type != nullptr)
			{
				if (found != nullptr)
					*found = type;
				return true;
			}
		}
		return false;
	}

	// get the type of a symbol
	HybType* GetType(std::string symbol)
	{
		HybType* res;
		if (IsDefined(symbol, &res)) 
			return res;
		const char* tn = _typeNameCallback(_handle, symbol.c_str());
		if (tn == nullptr)
			// Named, because this is the most common refusal in the whole front
			// end and it used to arrive as the bare code 3. "unknown symbol
			// type" tells whoever hit it nothing; the name tells them which of
			// their own identifiers the kernel could not see, which is almost
			// always a missing import or a typo.
			throw new PythonException(HybridPythonResult::UNKNOWN_SYMBOL_TYPE,
				"'" + symbol + "' is not a name this kernel can see -- a local, "
				"a parameter, a module-level constant, or something imported in "
				"the module the function is written in");
		return HybType::forge(tn); 
	}

	HybType* GetElementType(HybType* t);

	/// The value a subscript is applied to. Express, except that a name
	/// declared as a typed array keeps that type instead of decaying to a
	/// thing -- which is the one place the declared type is wanted.
	TypedExpression ExpressIndexed(expr_ty value);
	/// The type name `value[index]` comes out as.
	const char* IndexedTypeName(const TypedExpression& value, const TypedExpression& index);
	HybType* GetAttributeType(HybType* t, std::string attribute);
	HybType* GetAttributeSetterType(HybType* t, std::string attribute, HybType* rht);

	/// What a lambda bound to this name returns, or nullptr when the symbol is
	/// not one. Walks the scopes inner to outer, like IsDefined.
	HybType* GetLocalCallableReturnType(const std::string& symbol)
	{
		for (auto iter = _scopes.begin(); iter != _scopes.end(); ++iter)
		{
			auto found = (*iter)._callables.find(symbol);
			if (found != (*iter)._callables.end())
				return found->second;
		}
		return nullptr;
	}

	// return true if symbol is known
	bool SymbolKnown(std::string symbol)
	{
		if (IsDefined(symbol)) return true;
		return _typeNameCallback(_handle, symbol.c_str()) != nullptr;
	}

	void DefineSymbol(std::string symbol, HybType* type)
	{
		// TODO: get more information in location to avoid typing conflict !
		_scopes.front().DefineSymbol(symbol, type);
	}

	/// A parameter of the function being read is annotated In.
	void DefineInput(const std::string& symbol) { _scopes.front()._inputs.insert(symbol); }

	/// Refuses a store into `target` -- a[i], a[i][j], a[i, j] -- when what
	/// is under its subscripts is the name of a parameter annotated In, and
	/// that name is not shadowed by an inner scope. Only the name is looked
	/// at: an In array handed to a device function that writes it, or bound
	/// to another local first, is not followed.
	void CheckNotInput(expr_ty target);

	void EnterFunctionScope() { _scopes.push_front(Scope()); }
	void LeaveFunctionScope() { _scopes.pop_front(); }

	std::string GetCallSymbolMapping(std::string symbol);
};