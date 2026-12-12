// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
#pragma once

#include "ast/HybAst.h"
#include "core/Errors.h"
#include "core/TargetDialect.h"

#include <set>
#include <string>

// A user's identifier that means something else to the target's compiler --
// a C++ keyword (`new`, `template`, `double`), an MSL qualifier or type
// (`kernel`, `half`), a macro or a name of the runtime header (`hyb_global`,
// `threadIdx`) -- is written with a prefix: `new` becomes `__hyb_new`. Only
// those: IsReservedName (core/TargetDialect.h) says which, per target, and
// every other name is written as the user spelled it, so the source of a
// kernel without one does not change.
//
// The renaming is done once, on the syntax tree of each function before it is
// transcoded, rather than wherever the transcoder writes a name: there are a
// dozen such places (declarations, loops, unpacking, lambdas, prototypes, the
// entry's argument block), and one forgotten would declare a variable under
// one spelling and use it under the other. Everything downstream sees the
// target's spelling. What the user is shown goes back the other way:
// kernelname is the Python name, the entry point's own name is under
// "entrypoint" when it differs, and messages are respelled (PythonSpelling).
//
// The prefix is the generated code's own (__hyb, __hybargs, __hyb_tid...), so
// a name of the user's that begins with __hyb could collide with a renamed one
// or with the generated code's; it is refused instead, with the name and the
// function in the message.

// What every renamed identifier begins with.
extern const char* const kReservedPrefix;

// `name` as it is written for `dialect`: itself, or prefixed when reserved.
std::string TargetSpelling(const TargetDialect* dialect, const std::string& name);

// Renames, in place, every identifier of `function` (a FunctionDef) that names
// one of its locals -- a parameter, an assigned name, a loop or unpacking
// target, a lambda's parameter -- and is reserved for `dialect`. A name that
// is not bound in the function (a module-level constant, a device function,
// threadIdx, math, a builtin), an attribute (`a.shape`, `math.sin`) and a
// keyword argument's name (matched against the callee's Python parameters)
// are left alone, as are annotations. The function's own name is not
// renamed: the caller spells the entry point with TargetSpelling. `entry`
// says that name is the kernel's, which is then refused if it begins with
// __hyb, like any local of the function. Each name renamed is added to
// `renamed`. Throws a PythonException* on a refused name.
void RenameReservedNames(stmt_ty function, const TargetDialect* dialect, bool entry,
	std::set<std::string>* renamed);

// `text` with each renamed identifier in `renamed` spelled back as the user
// wrote it, for a message.
std::string PythonSpelling(const std::string& text, const std::set<std::string>& renamed);

// The same, applied to the exception in flight (null when it is not a
// PythonException) and to every message on the error stack.
void RespellErrors(PythonException* exception, const std::set<std::string>& renamed);
