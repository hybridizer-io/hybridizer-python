// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
#pragma once
#include "core/msvc_compat.h"

[[noreturn]] extern void ThrowNotImplemented();

#include <string>
#include <map>

struct HybType
{
	std::string _name;
	int _scalarIndex;

	inline HybType() {}
	inline HybType(std::string name, int scalarindex = -1) 
	{
		_name = name;
		_scalarIndex = scalarindex;
	}

	template <typename T>
	static HybType* builtin();
	static HybType* builtinfunction();
	static HybType* forge(std::string name);
	static inline HybType* getthing() { return &thing; }

	#pragma region python builtin types

private:
	static HybType thing;
	static HybType logical;
	static HybType numeric_int;
	static HybType numeric_long;
	static HybType numeric_ulong;
	static HybType numeric_float;
	static HybType numeric_complex;
	static HybType str;

	static std::map<std::string, HybType*> sm_generated_builtins;
	static std::map<std::string, HybType*> sm_forged;

public:

	#pragma endregion

	static inline HybType* scalar(int i) {
		HybType res;
		res._scalarIndex = i;
		switch (i)
		{
		case 1:
			return &numeric_int;
		case 2:
			return &numeric_float;
		case 3:
			return &numeric_complex;
		default:
			ThrowNotImplemented();
		}
	}

	inline bool IsScalar() const
	{
		return _scalarIndex > 0;
	}

	inline bool IsString() const 
	{
		if (_name == "hybpython::string") return true;
		if (_name == "const char*") return true;
		// Everything else is not a string, the dynamic type included. This
		// used to throw a bare NOT_IMPLEMENTED for any type whose scalar
		// index is -1 -- which is hybpython::thing -- so asking a predicate
		// a question about a thing aborted the transcode from inside the
		// predicate, with no message to say which construct had asked.
		return false;
	}

	bool operator==(const HybType& a) const { return _name == a._name; }
	bool operator!=(const HybType& a) const { return _name != a._name; }

	inline int ScalarIndex() const
	{
		return _scalarIndex;
	}

	// A numpy array whose element type an annotation gave: a parameter written
	// `a: NDArray[numpy.float32]`. The name is hybpython::nparray<float>, which
	// the runtime specialises index_helper on, and the C++ variable is a thing
	// all the same -- so this type is what a name is *declared* as, and only a
	// subscript ever sees it. Everywhere else the name is a thing.
	static HybType* typedarray(const std::string& celltype);
	bool IsTypedArray() const;
	// What a subscript of it comes out as: double, a 64-bit integer or bool,
	// which is what np_typed<cell>::value_t is in the runtime.
	HybType* TypedArrayElement() const;

private:
	static HybType* generatedbuiltin(std::string name, int scalarindex);
};

struct complex
{
	double real;
	double imag;
};


