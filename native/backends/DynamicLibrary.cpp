// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT

#include "backends/DynamicLibrary.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace hybpy
{
	namespace dyn
	{
#if defined(_WIN32)
		Library OpenSystem(const char* name)
		{
			return (Library)::LoadLibraryExA(name, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
		}

		Library Open(const std::string& name, std::string* error)
		{
			// The default directories plus every os.add_dll_directory the
			// package made, which is where a pip-installed runtime and a
			// toolkit's bin directory are put (src/hybridizer/__init__.py).
			HMODULE lib = ::LoadLibraryExA(name.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
			if (lib == nullptr)
				*error = "Windows error " + std::to_string((unsigned long)::GetLastError());
			return (Library)lib;
		}

		void* Symbol(Library lib, const char* name)
		{
			return (void*)::GetProcAddress((HMODULE)lib, name);
		}

		std::string DirectoryOf(Library lib, void* /*symbol*/)
		{
			char path[MAX_PATH] = { 0 };
			const DWORD n = ::GetModuleFileNameA((HMODULE)lib, path, MAX_PATH);
			if ((n == 0) || (n >= MAX_PATH))
				return std::string();
			std::string p(path, n);
			const size_t cut = p.find_last_of("\\/");
			return (cut == std::string::npos) ? std::string() : p.substr(0, cut);
		}

		const char* Separator() { return "\\"; }
#else
		Library Open(const std::string& name, std::string* error)
		{
			// RTLD_GLOBAL is not needed: nothing else resolves against these.
			Library lib = ::dlopen(name.c_str(), RTLD_NOW | RTLD_LOCAL);
			if (lib == nullptr)
			{
				const char* e = ::dlerror();
				*error = (e != nullptr) ? e : "unknown error";
			}
			return lib;
		}

		void* Symbol(Library lib, const char* name)
		{
			return ::dlsym(lib, name);
		}

		std::string DirectoryOf(Library /*lib*/, void* symbol)
		{
			Dl_info info;
			if ((symbol == nullptr) || (::dladdr(symbol, &info) == 0) || (info.dli_fname == nullptr))
				return std::string();
			std::string p(info.dli_fname);
			const size_t cut = p.find_last_of('/');
			return (cut == std::string::npos) ? std::string() : p.substr(0, cut);
		}

		const char* Separator() { return "/"; }
#endif

		Library OpenFirst(const std::vector<std::string>& names,
			const std::vector<std::string>& dirs, std::string* why, std::string* chosen)
		{
			std::string tried;
			for (const std::string& name : names)
			{
				std::vector<std::string> paths(1, name);
				for (const std::string& d : dirs)
					paths.push_back(d + "/" + name);
				for (const std::string& path : paths)
				{
					std::string error;
					Library lib = Open(path, &error);
					if (lib != nullptr)
					{
						if (chosen != nullptr)
							*chosen = name;
						return lib;
					}
					tried += "\n  " + path + ": " + error;
				}
			}
			*why += tried;
			return nullptr;
		}
	}
}
