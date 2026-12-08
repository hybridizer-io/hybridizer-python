// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
//
// The renaming of a user's identifiers that the target reserves; see
// ReservedNames.h for what and why.

#include "core/Python.h"
#include "transcoder/ReservedNames.h"

#include <cstring>
#include <map>
#include <stack>
#include <vector>

const char* const kReservedPrefix = "__hyb_";

// What the user's names may not begin with: the generated code's own names
// (__hyb, __hybargs, __hybarena, __hyb_tid, __hyb_list_<line>_<n>...) and the
// renamed spelling of a reserved one all do.
static const char kGeneratedPrefix[] = "__hyb";

std::string TargetSpelling(const TargetDialect* dialect, const std::string& name)
{
	if (IsReservedName(dialect, name.c_str()))
		return kReservedPrefix + name;
	return name;
}

namespace
{
	// An identifier's text. Null-safe, and any Unicode kind: a name the
	// transcoder cannot read is its business, not this pass's.
	std::string Text(PyObject* identifier)
	{
		if ((identifier == nullptr) || !PyUnicode_Check(identifier))
			return std::string();
		const char* utf8 = PyUnicode_AsUTF8(identifier);
		if (utf8 == nullptr)
		{
			PyErr_Clear();
			return std::string();
		}
		return std::string(utf8);
	}

	// The renamed identifier, interned once for the life of the process: the
	// tree it is put into belongs to an arena that holds references to its own
	// identifiers only, and the reserved names are a few hundred at most.
	PyObject* Interned(const std::string& text)
	{
		static std::map<std::string, PyObject*> interned;
		auto found = interned.find(text);
		if (found != interned.end())
			return found->second;
		PyObject* o = PyUnicode_InternFromString(text.c_str());
		if (o == nullptr)
		{
			PyErr_Clear();
			throw new PythonException(HybridPythonResult::NULL_POINTER_EXCEPTION,
				"could not allocate the identifier " + text);
		}
		interned[text] = o;
		return o;
	}

	// Python's scopes, as far as a kernel has them: the function, and each
	// lambda and comprehension inside it. A name is local where some scope
	// binds it -- a parameter, an assignment or a loop target anywhere in it
	// -- and global (a module-level name, a builtin) where none does. Renaming
	// is a function of the name alone, so an inner scope that reads a local of
	// an outer one spells it as the outer one does.
	class Renamer
	{
		const TargetDialect* _dialect;
		std::string _function;
		std::set<std::string>* _renamed;
		std::vector<std::set<std::string>> _scopes;

	public:
		Renamer(const TargetDialect* dialect, const std::string& function, std::set<std::string>* renamed)
			: _dialect(dialect), _function(function), _renamed(renamed) {}

		// A name the generated code could not tell from its own.
		void Refuse(const std::string& name) const
		{
			if (name.compare(0, sizeof(kGeneratedPrefix) - 1, kGeneratedPrefix) != 0)
				return;
			throw new PythonException(HybridPythonResult::INVALID_ARGUMENT,
				"'" + name + "' in " + _function + ": a name beginning with __hyb is reserved for "
				"the code hybridizer generates -- rename it");
		}

		// The identifier for a name bound in the current scopes, renamed when
		// the target reserves it.
		PyObject* Renamed(PyObject* identifier)
		{
			const std::string name = Text(identifier);
			if (name.empty() || !IsReservedName(_dialect, name.c_str()))
				return identifier;
			_renamed->insert(name);
			return Interned(kReservedPrefix + name);
		}

		bool Local(const std::string& name) const
		{
			for (const std::set<std::string>& scope : _scopes)
				if (scope.count(name) != 0)
					return true;
			return false;
		}

		// A name read or written: renamed if it is one of the scopes'.
		PyObject* Spelled(PyObject* identifier)
		{
			const std::string name = Text(identifier);
			if (name.empty() || !Local(name))
				return identifier;
			return Renamed(identifier);
		}

		// ---- what a scope binds -------------------------------------------

		static void BindTarget(std::set<std::string>& bound, expr_ty target)
		{
			if (target == nullptr)
				return;
			switch (target->kind)
			{
			case _expr_kind::Name_kind:
				bound.insert(Text(target->v.Name.id));
				break;
			case _expr_kind::Tuple_kind:
				BindTargets(bound, target->v.Tuple.elts);
				break;
			case _expr_kind::List_kind:
				BindTargets(bound, target->v.List.elts);
				break;
			case _expr_kind::Starred_kind:
				BindTarget(bound, target->v.Starred.value);
				break;
			default:
				// a[i] = ..., a.x = ...: a store into something, not a binding.
				break;
			}
		}

		static void BindTargets(std::set<std::string>& bound, asdl_seq* targets)
		{
			for (Py_ssize_t k = 0; k < asdl_seq_LEN(targets); ++k)
				BindTarget(bound, (expr_ty)asdl_seq_GET(targets, k));
		}

		static void BindArg(std::set<std::string>& bound, arg_ty a)
		{
			if (a != nullptr)
				bound.insert(Text(a->arg));
		}

		static void BindArguments(std::set<std::string>& bound, arguments_ty args)
		{
			if (args == nullptr)
				return;
			for (Py_ssize_t k = 0; k < asdl_seq_LEN(args->args); ++k)
				BindArg(bound, (arg_ty)asdl_seq_GET(args->args, k));
			BindArg(bound, args->vararg);
			for (Py_ssize_t k = 0; k < asdl_seq_LEN(args->kwonlyargs); ++k)
				BindArg(bound, (arg_ty)asdl_seq_GET(args->kwonlyargs, k));
			BindArg(bound, args->kwarg);
		}

		// The names a block of statements binds, nested blocks included and
		// nested scopes (a def's body, a lambda, a comprehension) not.
		// `global` and `nonlocal` go to `declared`, which the caller removes.
		static void BindStatements(std::set<std::string>& bound, std::set<std::string>& declared,
			asdl_seq* body)
		{
			for (Py_ssize_t k = 0; k < asdl_seq_LEN(body); ++k)
			{
				stmt_ty s = (stmt_ty)asdl_seq_GET(body, k);
				if (s == nullptr)
					continue;
				switch (s->kind)
				{
				case _stmt_kind::FunctionDef_kind:
					bound.insert(Text(s->v.FunctionDef.name));
					break;
				case _stmt_kind::AsyncFunctionDef_kind:
					bound.insert(Text(s->v.AsyncFunctionDef.name));
					break;
				case _stmt_kind::ClassDef_kind:
					bound.insert(Text(s->v.ClassDef.name));
					break;
				case _stmt_kind::Delete_kind:
					BindTargets(bound, s->v.Delete.targets);
					break;
				case _stmt_kind::Assign_kind:
					BindTargets(bound, s->v.Assign.targets);
					break;
				case _stmt_kind::AugAssign_kind:
					BindTarget(bound, s->v.AugAssign.target);
					break;
				case _stmt_kind::AnnAssign_kind:
					BindTarget(bound, s->v.AnnAssign.target);
					break;
				case _stmt_kind::For_kind:
					BindTarget(bound, s->v.For.target);
					BindStatements(bound, declared, s->v.For.body);
					BindStatements(bound, declared, s->v.For.orelse);
					break;
				case _stmt_kind::AsyncFor_kind:
					BindTarget(bound, s->v.AsyncFor.target);
					BindStatements(bound, declared, s->v.AsyncFor.body);
					BindStatements(bound, declared, s->v.AsyncFor.orelse);
					break;
				case _stmt_kind::While_kind:
					BindStatements(bound, declared, s->v.While.body);
					BindStatements(bound, declared, s->v.While.orelse);
					break;
				case _stmt_kind::If_kind:
					BindStatements(bound, declared, s->v.If.body);
					BindStatements(bound, declared, s->v.If.orelse);
					break;
				case _stmt_kind::With_kind:
				case _stmt_kind::AsyncWith_kind:
				{
					asdl_seq* items = (s->kind == _stmt_kind::With_kind) ? s->v.With.items : s->v.AsyncWith.items;
					for (Py_ssize_t j = 0; j < asdl_seq_LEN(items); ++j)
					{
						withitem_ty item = (withitem_ty)asdl_seq_GET(items, j);
						if (item != nullptr)
							BindTarget(bound, item->optional_vars);
					}
					BindStatements(bound, declared,
						(s->kind == _stmt_kind::With_kind) ? s->v.With.body : s->v.AsyncWith.body);
					break;
				}
				case _stmt_kind::Try_kind:
					BindStatements(bound, declared, s->v.Try.body);
					for (Py_ssize_t j = 0; j < asdl_seq_LEN(s->v.Try.handlers); ++j)
					{
						excepthandler_ty h = (excepthandler_ty)asdl_seq_GET(s->v.Try.handlers, j);
						if (h == nullptr)
							continue;
						if (h->name != nullptr)
							bound.insert(Text(h->name));
						BindStatements(bound, declared, h->body);
					}
					BindStatements(bound, declared, s->v.Try.orelse);
					BindStatements(bound, declared, s->v.Try.finalbody);
					break;
				case _stmt_kind::Global_kind:
				case _stmt_kind::Nonlocal_kind:
				{
					asdl_seq* names = (s->kind == _stmt_kind::Global_kind) ? s->v.Global.names : s->v.Nonlocal.names;
					for (Py_ssize_t j = 0; j < asdl_seq_LEN(names); ++j)
						declared.insert(Text((PyObject*)asdl_seq_GET(names, j)));
					break;
				}
				default:
					// An import binds too, but the transcoder refuses one in a
					// kernel; left unrenamed, its alias and its uses agree.
					break;
				}
			}
		}

		// ---- one scope ----------------------------------------------------

		// A function or a lambda: what it binds becomes a scope, its parameters
		// are renamed and its body read inside it. Defaults and annotations
		// belong to the enclosing scope and are not read here.
		void Function(arguments_ty args, asdl_seq* body, expr_ty lambdabody)
		{
			std::set<std::string> bound, declared;
			BindArguments(bound, args);
			BindStatements(bound, declared, body);
			for (const std::string& name : declared)
				bound.erase(name);
			for (const std::string& name : bound)
				Refuse(name);

			_scopes.push_back(bound);
			if (args != nullptr)
			{
				for (Py_ssize_t k = 0; k < asdl_seq_LEN(args->args); ++k)
					Parameter((arg_ty)asdl_seq_GET(args->args, k));
				Parameter(args->vararg);
				for (Py_ssize_t k = 0; k < asdl_seq_LEN(args->kwonlyargs); ++k)
					Parameter((arg_ty)asdl_seq_GET(args->kwonlyargs, k));
				Parameter(args->kwarg);
			}
			Statements(body);
			Expression(lambdabody);
			_scopes.pop_back();
		}

		void Parameter(arg_ty a)
		{
			if (a != nullptr)
				a->arg = Renamed(a->arg);
		}

		// What a function's defaults are: expressions of the enclosing scope.
		void Defaults(arguments_ty args)
		{
			if (args == nullptr)
				return;
			Expressions(args->defaults);
			Expressions(args->kw_defaults);
		}

		// A comprehension: its targets are its own; the first iterable is
		// evaluated in the enclosing scope, everything else inside.
		void Comprehension(asdl_seq* generators, expr_ty first, expr_ty second)
		{
			std::set<std::string> bound;
			for (Py_ssize_t k = 0; k < asdl_seq_LEN(generators); ++k)
			{
				comprehension_ty c = (comprehension_ty)asdl_seq_GET(generators, k);
				if (c != nullptr)
					BindTarget(bound, c->target);
			}
			for (const std::string& name : bound)
				Refuse(name);

			comprehension_ty head = (asdl_seq_LEN(generators) > 0)
				? (comprehension_ty)asdl_seq_GET(generators, 0) : nullptr;
			if (head != nullptr)
				Expression(head->iter);
			_scopes.push_back(bound);
			for (Py_ssize_t k = 0; k < asdl_seq_LEN(generators); ++k)
			{
				comprehension_ty c = (comprehension_ty)asdl_seq_GET(generators, k);
				if (c == nullptr)
					continue;
				Expression(c->target);
				if (c != head)
					Expression(c->iter);
				Expressions(c->ifs);
			}
			Expression(first);
			Expression(second);
			_scopes.pop_back();
		}

		// ---- the walk -----------------------------------------------------

		void Statements(asdl_seq* body)
		{
			for (Py_ssize_t k = 0; k < asdl_seq_LEN(body); ++k)
				Statement((stmt_ty)asdl_seq_GET(body, k));
		}

		void Expressions(asdl_seq* exprs)
		{
			for (Py_ssize_t k = 0; k < asdl_seq_LEN(exprs); ++k)
				Expression((expr_ty)asdl_seq_GET(exprs, k));
		}

		void Statement(stmt_ty s)
		{
			if (s == nullptr)
				return;
			switch (s->kind)
			{
			case _stmt_kind::FunctionDef_kind:
				s->v.FunctionDef.name = Spelled(s->v.FunctionDef.name);
				Expressions(s->v.FunctionDef.decorator_list);
				Defaults(s->v.FunctionDef.args);
				Function(s->v.FunctionDef.args, s->v.FunctionDef.body, nullptr);
				break;
			case _stmt_kind::AsyncFunctionDef_kind:
				s->v.AsyncFunctionDef.name = Spelled(s->v.AsyncFunctionDef.name);
				Expressions(s->v.AsyncFunctionDef.decorator_list);
				Defaults(s->v.AsyncFunctionDef.args);
				Function(s->v.AsyncFunctionDef.args, s->v.AsyncFunctionDef.body, nullptr);
				break;
			case _stmt_kind::ClassDef_kind:
				// The transcoder refuses a class; its body is a scope of
				// another kind, and is left as it is.
				s->v.ClassDef.name = Spelled(s->v.ClassDef.name);
				Expressions(s->v.ClassDef.bases);
				Expressions(s->v.ClassDef.decorator_list);
				break;
			case _stmt_kind::Return_kind:
				Expression(s->v.Return.value);
				break;
			case _stmt_kind::Delete_kind:
				Expressions(s->v.Delete.targets);
				break;
			case _stmt_kind::Assign_kind:
				Expressions(s->v.Assign.targets);
				Expression(s->v.Assign.value);
				break;
			case _stmt_kind::AugAssign_kind:
				Expression(s->v.AugAssign.target);
				Expression(s->v.AugAssign.value);
				break;
			case _stmt_kind::AnnAssign_kind:
				// The annotation is a type, never a local.
				Expression(s->v.AnnAssign.target);
				Expression(s->v.AnnAssign.value);
				break;
			case _stmt_kind::For_kind:
				Expression(s->v.For.target);
				Expression(s->v.For.iter);
				Statements(s->v.For.body);
				Statements(s->v.For.orelse);
				break;
			case _stmt_kind::AsyncFor_kind:
				Expression(s->v.AsyncFor.target);
				Expression(s->v.AsyncFor.iter);
				Statements(s->v.AsyncFor.body);
				Statements(s->v.AsyncFor.orelse);
				break;
			case _stmt_kind::While_kind:
				Expression(s->v.While.test);
				Statements(s->v.While.body);
				Statements(s->v.While.orelse);
				break;
			case _stmt_kind::If_kind:
				Expression(s->v.If.test);
				Statements(s->v.If.body);
				Statements(s->v.If.orelse);
				break;
			case _stmt_kind::With_kind:
			case _stmt_kind::AsyncWith_kind:
			{
				asdl_seq* items = (s->kind == _stmt_kind::With_kind) ? s->v.With.items : s->v.AsyncWith.items;
				for (Py_ssize_t j = 0; j < asdl_seq_LEN(items); ++j)
				{
					withitem_ty item = (withitem_ty)asdl_seq_GET(items, j);
					if (item == nullptr)
						continue;
					Expression(item->context_expr);
					Expression(item->optional_vars);
				}
				Statements((s->kind == _stmt_kind::With_kind) ? s->v.With.body : s->v.AsyncWith.body);
				break;
			}
			case _stmt_kind::Raise_kind:
				Expression(s->v.Raise.exc);
				Expression(s->v.Raise.cause);
				break;
			case _stmt_kind::Try_kind:
				Statements(s->v.Try.body);
				for (Py_ssize_t j = 0; j < asdl_seq_LEN(s->v.Try.handlers); ++j)
				{
					excepthandler_ty h = (excepthandler_ty)asdl_seq_GET(s->v.Try.handlers, j);
					if (h == nullptr)
						continue;
					Expression(h->type);
					if (h->name != nullptr)
						h->name = Spelled(h->name);
					Statements(h->body);
				}
				Statements(s->v.Try.orelse);
				Statements(s->v.Try.finalbody);
				break;
			case _stmt_kind::Assert_kind:
				Expression(s->v.Assert.test);
				Expression(s->v.Assert.msg);
				break;
			case _stmt_kind::Expr_kind:
				Expression(s->v.Expr.value);
				break;
			default:
				// import, global, nonlocal, pass, break, continue: no name of
				// a local to spell.
				break;
			}
		}

		void Slice(slice_ty s)
		{
			if (s == nullptr)
				return;
			switch (s->kind)
			{
			case _slice_kind::Slice_kind:
				Expression(s->v.Slice.lower);
				Expression(s->v.Slice.upper);
				Expression(s->v.Slice.step);
				break;
			case _slice_kind::ExtSlice_kind:
				for (Py_ssize_t k = 0; k < asdl_seq_LEN(s->v.ExtSlice.dims); ++k)
					Slice((slice_ty)asdl_seq_GET(s->v.ExtSlice.dims, k));
				break;
			case _slice_kind::Index_kind:
				Expression(s->v.Index.value);
				break;
			}
		}

		void Expression(expr_ty e)
		{
			if (e == nullptr)
				return;
			switch (e->kind)
			{
			case _expr_kind::BoolOp_kind:
				Expressions(e->v.BoolOp.values);
				break;
			case _expr_kind::BinOp_kind:
				Expression(e->v.BinOp.left);
				Expression(e->v.BinOp.right);
				break;
			case _expr_kind::UnaryOp_kind:
				Expression(e->v.UnaryOp.operand);
				break;
			case _expr_kind::Lambda_kind:
				Defaults(e->v.Lambda.args);
				Function(e->v.Lambda.args, nullptr, e->v.Lambda.body);
				break;
			case _expr_kind::IfExp_kind:
				Expression(e->v.IfExp.test);
				Expression(e->v.IfExp.body);
				Expression(e->v.IfExp.orelse);
				break;
			case _expr_kind::Dict_kind:
				// A null key is a **mapping; Expression skips it.
				Expressions(e->v.Dict.keys);
				Expressions(e->v.Dict.values);
				break;
			case _expr_kind::Set_kind:
				Expressions(e->v.Set.elts);
				break;
			case _expr_kind::ListComp_kind:
				Comprehension(e->v.ListComp.generators, e->v.ListComp.elt, nullptr);
				break;
			case _expr_kind::SetComp_kind:
				Comprehension(e->v.SetComp.generators, e->v.SetComp.elt, nullptr);
				break;
			case _expr_kind::DictComp_kind:
				Comprehension(e->v.DictComp.generators, e->v.DictComp.key, e->v.DictComp.value);
				break;
			case _expr_kind::GeneratorExp_kind:
				Comprehension(e->v.GeneratorExp.generators, e->v.GeneratorExp.elt, nullptr);
				break;
			case _expr_kind::Await_kind:
				Expression(e->v.Await.value);
				break;
			case _expr_kind::Yield_kind:
				Expression(e->v.Yield.value);
				break;
			case _expr_kind::YieldFrom_kind:
				Expression(e->v.YieldFrom.value);
				break;
			case _expr_kind::Compare_kind:
				Expression(e->v.Compare.left);
				Expressions(e->v.Compare.comparators);
				break;
			case _expr_kind::Call_kind:
				Expression(e->v.Call.func);
				Expressions(e->v.Call.args);
				// f(x=...): x is the callee's parameter, matched by its Python
				// name; only the value is the caller's.
				for (Py_ssize_t k = 0; k < asdl_seq_LEN(e->v.Call.keywords); ++k)
				{
					keyword_ty kw = (keyword_ty)asdl_seq_GET(e->v.Call.keywords, k);
					if (kw != nullptr)
						Expression(kw->value);
				}
				break;
			case _expr_kind::FormattedValue_kind:
				Expression(e->v.FormattedValue.value);
				Expression(e->v.FormattedValue.format_spec);
				break;
			case _expr_kind::JoinedStr_kind:
				Expressions(e->v.JoinedStr.values);
				break;
			case _expr_kind::Attribute_kind:
				// a.shape, math.sin, threadIdx.x: the attribute is not a name
				// of the user's scope.
				Expression(e->v.Attribute.value);
				break;
			case _expr_kind::Subscript_kind:
				Expression(e->v.Subscript.value);
				Slice(e->v.Subscript.slice);
				break;
			case _expr_kind::Starred_kind:
				Expression(e->v.Starred.value);
				break;
			case _expr_kind::Name_kind:
				e->v.Name.id = Spelled(e->v.Name.id);
				break;
			case _expr_kind::List_kind:
				Expressions(e->v.List.elts);
				break;
			case _expr_kind::Tuple_kind:
				Expressions(e->v.Tuple.elts);
				break;
			default:
				// Constants of every kind.
				break;
			}
		}
	};
}

void RenameReservedNames(stmt_ty function, const TargetDialect* dialect, bool entry,
	std::set<std::string>* renamed)
{
	if ((function == nullptr) || (function->kind != _stmt_kind::FunctionDef_kind))
		return;
	const std::string name = Text(function->v.FunctionDef.name);
	Renamer renamer(dialect, name.empty() ? std::string("?") : name, renamed);
	if (entry)
		renamer.Refuse(name);
	if (entry && IsReservedName(dialect, name.c_str()))
		renamed->insert(name);
	// The defaults are read in the module's scope, which binds nothing here.
	renamer.Defaults(function->v.FunctionDef.args);
	renamer.Function(function->v.FunctionDef.args, function->v.FunctionDef.body, nullptr);
}

static bool IdentifierChar(char c)
{
	return ((c >= 'a') && (c <= 'z')) || ((c >= 'A') && (c <= 'Z')) ||
		((c >= '0') && (c <= '9')) || (c == '_');
}

std::string PythonSpelling(const std::string& text, const std::set<std::string>& renamed)
{
	if (renamed.empty())
		return text;
	const size_t prefix = ::strlen(kReservedPrefix);
	std::string out;
	out.reserve(text.size());
	size_t k = 0;
	while (k < text.size())
	{
		// One whole identifier at a time: `__hyb_new` is respelled, and so is
		// `__hyb_new__view`'s head, but not `x__hyb_new`.
		if (!IdentifierChar(text[k]))
		{
			out += text[k++];
			continue;
		}
		size_t end = k;
		while ((end < text.size()) && IdentifierChar(text[end]))
			++end;
		const std::string word = text.substr(k, end - k);
		std::string spelled = word;
		if (word.compare(0, prefix, kReservedPrefix) == 0)
		{
			// Renamed: the name itself, or with a suffix the generated code
			// adds to it (a shared array's __cells and __view).
			const std::string rest = word.substr(prefix);
			for (const std::string& name : renamed)
			{
				if ((rest == name) || (rest.compare(0, name.size() + 2, name + "__") == 0))
				{
					spelled = rest;
					break;
				}
			}
		}
		out += spelled;
		k = end;
	}
	return out;
}

void RespellErrors(PythonException* exception, const std::set<std::string>& renamed)
{
	if (renamed.empty())
		return;
	if (exception != nullptr)
		exception->restate(PythonSpelling(exception->what(), renamed));
	std::stack<std::string>& stack = ErrorStack();
	std::vector<std::string> messages;
	while (!stack.empty())
	{
		messages.push_back(PythonSpelling(stack.top(), renamed));
		stack.pop();
	}
	for (size_t k = messages.size(); k > 0; --k)
		stack.push(messages[k - 1]);
}
