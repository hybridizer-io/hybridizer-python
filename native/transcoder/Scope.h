// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT

#pragma once

#include "transcoder/HybType.h"
#include "core/Errors.h"

#include <map>
#include <set>
#include <string>

struct Scope
{
	std::map<std::string, HybType*> _symbols;

	// What a lambda bound to a local name returns. Beside _symbols rather than
	// in it: a lambda's own type is decltype(name), which says nothing about
	// its result, and a call site has no other way to learn it. Scoped like a
	// symbol, because that is what a lambda is here -- a local variable.
	std::map<std::string, HybType*> _callables;

	// The parameters of this scope's function annotated In, which a store
	// is refused into (Transcoder::CheckNotInput). A name, not an object:
	// what the parameter is passed on to is not followed.
	std::set<std::string> _inputs;

	void DefineSymbol(std::string symbol, HybType* type)
	{
		if (_symbols.find(symbol) != _symbols.end())
		{
			if (_symbols[symbol]->_name != type->_name)
				// TODO: check if this is an error...
				throw HybridPythonResult::MULTIPLE_SYMBOL_TYPES;
		}
		else
			_symbols[symbol] = type;
	}

	HybType* GetSymbolType(std::string symbol)
	{
		auto found = _symbols.find(symbol);
		if (found != _symbols.end())
			return found->second;
		return nullptr;
	}
};
