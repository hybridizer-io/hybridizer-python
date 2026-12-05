// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
#pragma once

// Loading a vendor's library at run time, the same way for every backend:
// dlopen on Linux and macOS, LoadLibraryEx on Windows. Each backend lists its
// libraries' names and the directories worth trying; this does the rest.

#include <string>
#include <vector>

namespace hybpy
{
	namespace dyn
	{
		typedef void* Library;   // a dlopen handle, or an HMODULE

		// Loads `name` (a bare name or a path); null with `error` set if not.
		Library Open(const std::string& name, std::string* error);
		void* Symbol(Library lib, const char* name);
		// The directory a loaded library came from, or empty. `symbol` is one
		// of its functions, which is how dladdr finds it.
		std::string DirectoryOf(Library lib, void* symbol);
		// The path separator to join a directory and a file name with.
		const char* Separator();

		// The first of `names` that loads, trying each bare (the loader's own
		// search, and a library the package preloaded) and then under each of
		// `dirs`. On failure every attempt is appended to `why`.
		Library OpenFirst(const std::vector<std::string>& names,
			const std::vector<std::string>& dirs, std::string* why);

		// Binds one function pointer; on failure appends the name to `missing`.
		template <typename F>
		bool Bind(Library lib, const char* name, F& slot, std::string* missing)
		{
			slot = reinterpret_cast<F>(Symbol(lib, name));
			if (slot == nullptr)
			{
				*missing += missing->empty() ? "" : ", ";
				*missing += name;
				return false;
			}
			return true;
		}
	}
}
