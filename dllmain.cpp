// dllmain.cpp : Defines the entry point for the DLL application.
#include "stdafx.h"

// Windows-only entry point. On ELF/Mach-O targets the extension module is
// initialized through PyInit__hybridizer (CUDAPython.cpp) and this file
// compiles to an empty translation unit.
#ifdef _WIN32

BOOL APIENTRY DllMain( HMODULE hModule,
                       DWORD  ul_reason_for_call,
                       LPVOID lpReserved
					 )
{
	switch (ul_reason_for_call)
	{
	case DLL_PROCESS_ATTACH:
	case DLL_THREAD_ATTACH:
	case DLL_THREAD_DETACH:
	case DLL_PROCESS_DETACH:
		break;
	}
	return TRUE;
}

#endif  // _WIN32
