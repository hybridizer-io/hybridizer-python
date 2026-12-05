// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
#pragma once

#include "core/ImportPython.h"
#include <string>
#include <vector>
#include <map>

#include "transcoder/HybType.h"

/// repository for types used in the function -- including runtime type defs.
struct TypeHurd
{
	HybType* GetType(PyObject* typeobj);
	HybType* GetType(std::string name);
};

/// one parameter of a transcoded function
struct CUDAFunctionArg
{
	std::string name;
	HybType* type;

	/// What the annotation declared, where that says more than `type` does:
	/// for `a: NDArray[numpy.float32]`, `type` is thing -- which is what the
	/// C++ parameter is and what a call site converts to -- and this is
	/// hybpython::nparray<float>, which the body's subscripts are typed by
	/// and the launcher checks the argument against. The same as `type` for
	/// every other parameter.
	HybType* declared;

	/// The C++ the Python default value expresses to, already converted to
	/// `type`, or empty when the parameter has no default. It lives on the
	/// parameter rather than in a table beside it on purpose: the parallel
	/// lists in this code base are what kept falling out of step with what
	/// they were supposed to describe.
	std::string defaultvalue;

	CUDAFunctionArg(std::string n, HybType* ty, std::string dflt = std::string(),
		HybType* decl = nullptr)
		: name(n), type(ty), declared((decl != nullptr) ? decl : ty), defaultvalue(dflt) {}
};

/// arguments to a function
struct CUDAFunctionArgs
{
	std::vector<CUDAFunctionArg> args;

	int size() const { return (int)(args.size()); }

	/// How many arguments a call site must pass. Python puts defaults on the
	/// last parameters, so the required ones are the leading run without one.
	int required() const
	{
		int n = (int)(args.size());
		while ((n > 0) && !args[n - 1].defaultvalue.empty())
			--n;
		return n;
	}
};

struct CUDAFunction
{
protected:
	std::string name;

public:
	virtual void setname(std::string inputname)
	{
		name = inputname;
	}

	const std::string& getname() const { return name; }

	TypeHurd hurd;
	CUDAFunctionArgs args;

	std::vector<std::string> statements;
};

/// __global__ device-side function
struct CUDAGlobalFunction : public CUDAFunction
{
};

struct CUDAFunctorDef : public CUDAFunction
{
	std::string holdertypename;

	virtual void setname(std::string inputname)
	{
		holdertypename = inputname;
		name = inputname + "::call";
	}
	HybType* returntype;

	virtual PyObject* getcapture() { return nullptr; }
};

/// __device__ device-side function
struct CUDADeviceFunction : public CUDAFunctorDef
{
	PyObject* function;

	virtual PyObject* getcapture() { return nullptr; }
};

/// function generated from a lambda
struct CUDALambdaFunction : public CUDAFunctorDef
{
	PyObject* lambda;

	virtual PyObject* getcapture() 
	{
		PyObject* res = PyObject_GetAttrString(lambda, "__closure__");
		if (res == Py_None)
			return nullptr;
		return res;
	}
};