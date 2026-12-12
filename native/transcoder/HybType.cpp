// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
#include "transcoder/HybType.h"

HybType HybType::thing = HybType("hybpython::thing", -1);
HybType HybType::logical = HybType("bool", 0);
HybType HybType::numeric_long = HybType("hybpython::pylong", 1);
HybType HybType::numeric_ulong = HybType("hybpython::pyulong", 1);
HybType HybType::numeric_int = HybType("int", 1);
HybType HybType::numeric_float = HybType("double", 2);
HybType HybType::numeric_complex = HybType("hybpython::complex", 3);
HybType HybType::str = HybType("hybpython::string", -1);

std::map<std::string, HybType*> HybType::sm_generated_builtins;
std::map<std::string, HybType*> HybType::sm_forged;

HybType* HybType::generatedbuiltin(std::string name, int scalarindex)
{
	auto found = sm_generated_builtins.find(name);
	if (found == sm_generated_builtins.end())
	{
		HybType* res = new HybType(name, scalarindex);
		sm_generated_builtins[name] = res;
		return res;
	}
	else
		return (*found).second;
}

HybType* HybType::builtinfunction()
{
	return forge("builtinfunction");
}

HybType* HybType::forge(std::string name)
{
	// builtin types
	if (name == numeric_int._name) return &numeric_int;
	if (name == numeric_long._name) return &numeric_long;
	if (name == numeric_ulong._name) return &numeric_ulong;
	if (name == numeric_float._name) return &numeric_float;
	if (name == numeric_complex._name) return &numeric_complex;
	if (name == thing._name) return &thing;
	if (name == logical._name) return &logical;
	if (name == str._name) return &str;

	// builtin type aliases
	if (name == "int") return &numeric_int;
	if (name == "float") return &numeric_float;
	if (name == "complex") return &numeric_complex;
	if (name == "str") return &str;

	// TODO : more
	if (sm_generated_builtins.find(name) != sm_generated_builtins.end())
		return sm_generated_builtins[name];
		
	auto found = sm_forged.find(name);
	if (found == sm_forged.end())
	{
		HybType* res = new HybType(name, -1);
		sm_forged[name] = res;
		return res;
	}
	else
		return (*found).second;
}

// builtin-mapped - https://docs.python.org/3/library/stdtypes.html
template<>  HybType* HybType::builtin<bool>() { return &HybType::logical; }
// Python's int is arbitrary precision; the runtime models it as
// hybpython::pylong, a 64-bit integer. numeric_int ("int") is the C++ int,
// which is what a `x: int` annotation forges and what the CUDA intrinsics
// are declared with -- a different thing, and the two were conflated here.
// Every integer literal was typed "int" while being emitted as
// hybpython::pylong(...), so index_helper<thing, int, ...> was handed an
// int64_t and overload resolution in the runtime had to guess.
template<>  HybType* HybType::builtin<int64_t>() { return &HybType::numeric_long; }
template<>  HybType* HybType::builtin<double>() { return &HybType::numeric_float; }
template<>  HybType* HybType::builtin<complex>() { return &HybType::numeric_complex; }

// others
template<>  HybType* HybType::builtin<void>() { return generatedbuiltin("void", -1); }
template<>  HybType* HybType::builtin<void*>() { return generatedbuiltin("void*", -1); }
template<>  HybType* HybType::builtin<const char*>() { return generatedbuiltin("const char*", -1); }

// other scalars
template<>  HybType* HybType::builtin<int>() { return generatedbuiltin("int", 1); }
template<>  HybType* HybType::builtin<float>() { return generatedbuiltin("float", 2); }

// After the specialisations above, which these use.
static const std::string TYPED_ARRAY_PREFIX = "hybpython::nparray<";

HybType* HybType::typedarray(const std::string& celltype)
{
	return forge(TYPED_ARRAY_PREFIX + celltype + ">");
}

bool HybType::IsTypedArray() const
{
	return _name.compare(0, TYPED_ARRAY_PREFIX.size(), TYPED_ARRAY_PREFIX) == 0;
}

HybType* HybType::TypedArrayElement() const
{
	const std::string cell = _name.substr(TYPED_ARRAY_PREFIX.size(),
		_name.size() - TYPED_ARRAY_PREFIX.size() - 1);
	if ((cell == "double") || (cell == "float"))
		return builtin<double>();
	if (cell == "bool")
		return builtin<bool>();
	return builtin<int64_t>();
}
