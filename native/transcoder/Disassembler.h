// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT

// The bytecode disassembler: rebuilds a function's AST from its co_code,
// the path KernelWriter takes when it cannot read the source. Was the second
// half of Transcoder.h.

#pragma once

#include "core/Python.h"
#include "ast/HybAst.h"
#include "core/Errors.h"

#include <string>
#include <vector>
#include <map>
#include <list>
#include <deque>
#include <set>

struct Disassembler
{
	#pragma region Conditionned stack

	struct Condition
	{
		bool direct; // true if cond is the predicate, false if !cond is.
		expr_ty cond;

		Condition() {}
		Condition(expr_ty expr, bool d = true)
		{
			cond = expr;
			direct = d;
		}

		Condition bar() const
		{
			Condition res;
			res.cond = cond;
			res.direct = !direct;
			return res;
		}

		bool operator<(const Condition& c) const
		{
			if (cond == c.cond)
				return (int)direct < (int)(c.direct);
			return (int64_t)(void*)cond < (int64_t)(void*)(c.cond);
		}

		bool operator>(const Condition& c) const
		{
			if (cond == c.cond)
				return (int)direct > (int)(c.direct);
			return (int64_t)(void*)cond > (int64_t)(void*)(c.cond);
		}

		bool operator==(const Condition& c) const
		{
			if (direct != c.direct) return false;
			if (cond != c.cond) return false;
			return true;
		}

		bool operator!=(const Condition& c) const
		{
			return !(this->operator==(c));
		}
	};

	struct AndCondition
	{
		std::vector<Condition> _conds;

		void erase(const Condition& cond)
		{
			for (auto iter = _conds.begin() ; iter != _conds.end() ; ++iter)
			{
				if ((*iter) == cond)
				{
					_conds.erase(iter);
					return;
				}
			}
			throw HybridPythonResult::DISASM_INTERNAL_STACK_ERROR;
		}

		// return true if it has all the conditions of cond, and more
		bool issub(const AndCondition& cond)
		{
			for (int k = 0; k < cond._conds.size(); ++k)
			{
				if (!has(cond._conds[k])) return false;
			}
			return true;
		}

		/// returns true if conditions share the same for each except one
		/// res is only relevant if true is returned
		/// res is part of this
		bool complements(const AndCondition& c, Condition* res)
		{
			if (_conds.size() != c._conds.size()) return false;
			int count = 0;
			for (int k = 0; k < _conds.size(); ++k)
			{
				if (c.has(_conds[k])) continue;
				if (c.has(_conds[k].bar()))
				{
					++count;
					if (res != nullptr)
						*res = _conds[k];
				}
				else
					return false;
			}
			return count == 1;
		}

		bool has(const Condition& c) const
		{
			for (int k = 0; k < _conds.size(); ++k)
			{
				if (_conds[k] == c) return true;
			}
			return false;
		}

		AndCondition operator&=(const Condition& c)
		{
			if (has(c))
				throw HybridPythonResult::DISASM_INTERNAL_STACK_ERROR;
			_conds.push_back(c);
			return *this;
		}

		// when this is a sub of c, return the additional conditions
		AndCondition knowing(const AndCondition& c) const
		{
			AndCondition result;
			int count = 0;
			for (int k = 0; k < _conds.size(); ++k)
			{
				if (c.has(_conds[k])) ++count;
				else result &= _conds[k];
			}
			if (count != c._conds.size())
				throw HybridPythonResult::DISASM_INTERNAL_STACK_ERROR;
			return result;
		}

		// when this is a sub of c, return the additional conditions
		AndCondition knowing(const Condition& c) const
		{
			AndCondition result;
			int count = 0;
			for (int k = 0; k < _conds.size(); ++k)
			{
				if (c == _conds[k]) ++count;
				else result &= _conds[k];
			}
			if (count != 1)
				throw HybridPythonResult::DISASM_INTERNAL_STACK_ERROR;
			return result;
		}

		// return the common set of conditions in this and c
		AndCondition commonset(const AndCondition& c)
		{
			AndCondition result;
			for (int k = 0; k < _conds.size(); ++k)
			{
				if (c.has(_conds[k])) result &= _conds[k];
			}
			return result;
		}

		bool operator<(const AndCondition& c) const
		{
			if (_conds.size() < c._conds.size()) return true;
			if (_conds.size() > c._conds.size()) return false;
			for (int k = 0; k < _conds.size(); ++k)
			{
				if (_conds[k] < c._conds[k]) return true;
				if (_conds[k] > c._conds[k]) return false;
			}
			return false;
		}

		bool operator>(const AndCondition& c) const
		{
			if (_conds.size() > c._conds.size()) return true;
			if (_conds.size() < c._conds.size()) return false;
			for (int k = 0; k < _conds.size(); ++k)
			{
				if (_conds[k] > c._conds[k]) return true;
				if (_conds[k] < c._conds[k]) return false;
			}
			return false;
		}

		bool operator!=(const AndCondition& c) const
		{
			return !(this->operator==(c));
		}

		bool operator==(const AndCondition& c) const
		{
			if (_conds.size() != c._conds.size()) return false;
			for (int k = 0; k < _conds.size(); ++k)
			{
				if (!(_conds[k] == c._conds[k])) return false;
			}
			return true;
		}
	};

	struct OrCondition
	{
		std::vector<AndCondition> _conds;

		static OrCondition all()
		{
			// all are possible !
			OrCondition res;
			res._conds.push_back(AndCondition());
			return res;
		}

		OrCondition operator&=(const Condition& c)
		{
			for (int k = 0; k < _conds.size(); ++k)
			{
				_conds[k] &= c;
			}
			return *this;
		}

		OrCondition knowing(const AndCondition& c) const
		{
			OrCondition res;
			for (int k = 0; k < _conds.size(); ++k)
			{
				res._conds.push_back(_conds[k].knowing(c));
			}
			return res;
		}

		void reduce()
		{
			if (_conds.size() == 1) return;
			// reduce a condition => find entries of type cccT,cccF
			int prevsize = -1;
			while (prevsize != _conds.size())
			{
				prevsize = (int)_conds.size();
				// iterate over conditions
				for (int k = 0; k < _conds.size(); ++k)
				{
					// try find some that is its complement (cccTccc, cccFccc)
					int complcount = 0;
					int complindex = -1;
					Condition cc;
					for (int j = 0; j < _conds.size(); ++j)
					{
						if (j == k) continue;
						// There exist a single differentiator
						if (!(_conds[k].complements(_conds[j], &cc)))
							continue;
						complcount++;
						complindex = j;
					}
					if (complcount > 1)
						throw HybridPythonResult::DISASM_INTERNAL_STACK_ERROR;
					if (complcount == 1)
					{
						_conds[k].erase(cc);
						// remove duplicate entry
						_conds.erase(_conds.begin() + complindex);
						break;
					}
				}
			}
		}

		OrCondition operator |=(const OrCondition& c)
		{
			for (int k = 0; k < c._conds.size(); ++k)
			{
				_conds.push_back(c._conds[k]);
			}
			reduce();
			return *this;
		}

		bool operator<(const OrCondition& c) const
		{
			if (_conds.size() < c._conds.size()) return true;
			if (_conds.size() > c._conds.size()) return false;
			for (int k = 0; k < _conds.size(); ++k)
			{
				if (_conds[k] < c._conds[k]) return true;
				if (_conds[k] > c._conds[k]) return false;
			}
			return false;
		}

		bool operator==(const OrCondition& c) const
		{
			if (_conds.size() != c._conds.size()) return false;
			for (int k = 0; k < _conds.size(); ++k)
			{
				if (!(_conds[k] == c._conds[k])) return false;
			}
			return true;
		}

		bool operator !=(const OrCondition& c) const
		{
			return !(this->operator==(c));
		}
	};

	struct StackEntry
	{
		std::map<OrCondition, expr_ty> _entry;

		static StackEntry Merge(StackEntry a, StackEntry b);
	};

	struct ExprStack
	{
		std::deque<StackEntry> _stack;
	};

	#pragma endregion
	/*
	struct Loop
	{
		int startindex;
		int endindex;
		OrCondition _cond;
		stmt_ty _stmt;
	};*/

	enum BGNode_type
	{
		block,
		loopevent,
		branch,
	};

	enum BGNodeLocation_type
	{
		loc_if,
		loc_else,
		loc_loop
	};

	enum BGNode_loopevent
	{
		loop_start,
		loop_end,
		loop_break,
		loop_getiter,
		loop_foriter,
	};

	struct BGNodeLocation
	{
		BGNodeLocation_type _kind;
		union
		{
			struct 
			{
				unsigned start; // loopstart BGNode
				unsigned bodystart; // first instruction in body
				unsigned end; // end of the loop, not the else.
			} Loop;
			struct
			{
				unsigned branch;
			} If;
			struct
			{
				unsigned branch;
			} Else;
		} v;

		bool operator==(const BGNodeLocation& a) const
		{
			if (_kind != a._kind) return false;
			if (_kind == BGNodeLocation_type::loc_loop)
			{
				if (v.Loop.start != a.v.Loop.start) return false;
				if (v.Loop.end != a.v.Loop.end) return false;
			}
			if (_kind == BGNodeLocation_type::loc_if)
				return v.If.branch == a.v.If.branch;
			if (_kind == BGNodeLocation_type::loc_else)
				return v.If.branch == a.v.If.branch;
			return true;
		}
		
		bool operator!=(const BGNodeLocation& a) const
		{
			return !(*this == a);
		}

		// branch is the offset of the cond jump
		static BGNodeLocation loc_else(unsigned branch)
		{ 
			BGNodeLocation res; 
			res._kind = BGNodeLocation_type::loc_else; 
			res.v.Else.branch = branch;
			return res;
		}
		// branch is the offset of the cond jump
		static BGNodeLocation loc_if(unsigned branch)
		{
			BGNodeLocation res;
			res._kind = BGNodeLocation_type::loc_if;
			res.v.If.branch = branch;
			return res;
		}
		static BGNodeLocation loc_loop(unsigned from, unsigned to, unsigned bodystart)
		{ 
			BGNodeLocation res; res._kind = BGNodeLocation_type::loc_loop; 
			res.v.Loop.start = from;
			res.v.Loop.end = to;
			res.v.Loop.bodystart = bodystart;
			return res; 
		}

		// return true if candidate is reference or a sub of reference
		static bool ispartof(const std::deque<BGNodeLocation>& reference, const std::deque<BGNodeLocation>& candidate)
		{
			if (candidate.size() < reference.size()) return false;
			auto refiter = reference.begin();
			auto caniter = candidate.begin();
			for (int k = (int)reference.size() ; k < candidate.size() ; ++k)
				++caniter;
			while ((refiter != reference.end()) && (caniter != candidate.end()))
			{
				if (!((*refiter) == (*caniter)))
					return false;
				++refiter;
				++caniter;
			}
			if (refiter != reference.end()) return false;
			if (caniter != candidate.end()) return false;
			return true;
		}
	};

	struct BGNodeLocationOption
	{
		std::deque<BGNodeLocation> _location;

		BGNodeLocation front() const { return _location.front(); }
		size_t size() const { return _location.size(); }

		// return true if front can be removed as it differs and all
		// other are identical
		bool complements(const BGNodeLocationOption& opt)
		{
			if (opt._location.size() != _location.size()) return false;
			if (opt._location.front() == _location.front()) return false;

			if (opt._location.front()._kind == BGNodeLocation_type::loc_else)
				if (_location.front()._kind != BGNodeLocation_type::loc_if)
					return false;
			if (opt._location.front()._kind == BGNodeLocation_type::loc_if)
				if (_location.front()._kind != BGNodeLocation_type::loc_else)
					return false;

			auto iter = _location.begin(); ++iter;
			auto jter = opt._location.begin(); ++jter;

			while (iter != _location.end())
			{
				if (*iter != *jter) return false;
				++iter; ++jter;
			}

			return true;
		}

		// return true if this is a sub of opt - return true if equal
		bool issub(const BGNodeLocationOption& opt) const
		{
			if (_location.size() < opt._location.size()) return false;
			auto iter = _location.begin();
			auto jter = opt._location.begin();
			for (int k = (int)opt._location.size(); k < _location.size(); ++k)
				++iter;
			while (iter != _location.end())
			{
				if (*iter != *jter) return false;
				++iter; ++jter;
			}
			return true;
		}

		bool operator==(const BGNodeLocationOption& opt) const
		{
			return (opt.size() == size()) && issub(opt) ;
		}
		bool operator!=(const BGNodeLocationOption& opt) const
		{
			return !(*this == opt);
		}
	};

	struct BGNodeLocationScenario
	{
	private:
		std::vector<BGNodeLocationOption> _options;
	public:
		void addoption(const BGNodeLocationOption& opt)
		{
			for (int k = 0; k < _options.size(); ++k)
			{
				if (opt.issub(_options[k]))
					return;
			}
			_options.push_back(opt);
		}
		BGNodeLocationOption reduce();
	};

	struct BGNode
	{
		unsigned _sourceline;

		unsigned _index;
		OrCondition _cond;
		std::vector<unsigned> _arrivefrom;
		BGNode_type _kind;
		BGNodeLocationOption _location;

		BGNodeLocationScenario _locscenario;

		//union -- seems that using a vector in the union makes it impossible...
		//{
			struct 
			{
				std::vector<stmt_ty> _statements;
			} Block;
			struct
			{
				struct
				{
					stmt_ty _stmt;
				} LoopBreak;
				struct
				{
					unsigned _endloop;
				} LoopStart;
				struct
				{
					expr_ty _range;
				} GetIter;
				struct
				{
					expr_ty _target;
					unsigned _endloop;
				} ForIter;
				BGNode_loopevent _kind;
			} Loopevent;
			struct 
			{
				unsigned _target;
				// which condition for the jump to occur (if cond is nullptr => always)
				// usually, _cond.direct = false
				Condition _cond; // c.expr_ty null for undoncitional
			} Branch;
		//} v;
	};

	// https://docs.python.org/3.6/library/dis.html
	// Python 3.6
	enum OpCodes : unsigned char
	{
		POP_TOP = 1,
		ROT_TWO = 2,
		ROT_THREE = 3,
		DUP_TOP = 4,
		DUP_TOP_TWO = 5,
		NOP = 9,
		UNARY_POSITIVE = 10,
		UNARY_NEGATIVE = 11,
		UNARY_NOT = 12,
		UNARY_INVERT = 15,
		BINARY_MATRIX_MULTIPLY = 16,
		INPLACE_MATRIX_MULTIPLY = 17,
		BINARY_POWER = 19,
		BINARY_MULTIPLY = 20,
		BINARY_MODULO = 22,
		BINARY_ADD = 23,
		BINARY_SUBTRACT = 24,
		BINARY_SUBSCR = 25,
		BINARY_FLOOR_DIVIDE = 26,
		BINARY_TRUE_DIVIDE = 27,
		INPLACE_FLOOR_DIVIDE = 28,
		INPLACE_TRUE_DIVIDE = 29,
		GET_AITER = 50,
		GET_ANEXT = 51,
		BEFORE_ASYNC_WITH = 52,
		INPLACE_ADD = 55,
		INPLACE_SUBTRACT = 56,
		INPLACE_MULTIPLY = 57,
		INPLACE_MODULO = 59,
		STORE_SUBSCR = 60,
		DELETE_SUBSCR = 61,
		BINARY_LSHIFT = 62,
		BINARY_RSHIFT = 63,
		BINARY_AND = 64,
		BINARY_XOR = 65,
		BINARY_OR = 66,
		INPLACE_POWER = 67,
		GET_ITER = 68,
		GET_YIELD_FROM_ITER = 69,
		PRINT_EXPR = 70,
		LOAD_BUILD_CLASS = 71,
		YIELD_FROM = 72,
		GET_AWAITABLE = 73,
		INPLACE_LSHIFT = 75,
		INPLACE_RSHIFT = 76,
		INPLACE_AND = 77,
		INPLACE_XOR = 78,
		INPLACE_OR = 79,
		BREAK_LOOP = 80,
		WITH_CLEANUP_START = 81,
		WITH_CLEANUP_FINISH = 82,
		RETURN_VALUE = 83,
		IMPORT_STAR = 84,
		SETUP_ANNOTATIONS = 85,
		YIELD_VALUE = 86,
		POP_BLOCK = 87,
		END_FINALLY = 88,
		POP_EXCEPT = 89,
		HAVE_ARGUMENT = 90,
		STORE_NAME = 90,
		DELETE_NAME = 91,
		UNPACK_SEQUENCE = 92,
		FOR_ITER = 93,
		UNPACK_EX = 94,
		STORE_ATTR = 95,
		DELETE_ATTR = 96,
		STORE_GLOBAL = 97,
		DELETE_GLOBAL = 98,
		LOAD_CONST = 100,
		LOAD_NAME = 101,
		BUILD_TUPLE = 102,
		BUILD_LIST = 103,
		BUILD_SET = 104,
		BUILD_MAP = 105,
		LOAD_ATTR = 106,
		COMPARE_OP = 107,
		IMPORT_NAME = 108,
		IMPORT_FROM = 109,
		JUMP_FORWARD = 110,
		JUMP_IF_FALSE_OR_POP = 111,
		JUMP_IF_TRUE_OR_POP = 112,
		JUMP_ABSOLUTE = 113,
		POP_JUMP_IF_FALSE = 114,
		POP_JUMP_IF_TRUE = 115,
		LOAD_GLOBAL = 116,
		CONTINUE_LOOP = 119,
		SETUP_LOOP = 120,
		SETUP_EXCEPT = 121,
		SETUP_FINALLY = 122,
		LOAD_FAST = 124,
		STORE_FAST = 125,
		DELETE_FAST = 126,
		STORE_ANNOTATION = 127,
		RAISE_VARARGS = 130,
		CALL_FUNCTION = 131,
		MAKE_FUNCTION = 132,
		BUILD_SLICE = 133,
		LOAD_CLOSURE = 135,
		LOAD_DEREF = 136,
		STORE_DEREF = 137,
		DELETE_DEREF = 138,
		CALL_FUNCTION_KW = 141,
		CALL_FUNCTION_EX = 142,
		SETUP_WITH = 143,
		EXTENDED_ARG = 144,
		LIST_APPEND = 145,
		SET_ADD = 146,
		MAP_ADD = 147,
		LOAD_CLASSDEREF = 148,
		BUILD_LIST_UNPACK = 149,
		BUILD_MAP_UNPACK = 150,
		BUILD_MAP_UNPACK_WITH_CALL = 151,
		BUILD_TUPLE_UNPACK = 152,
		BUILD_SET_UNPACK = 153,
		SETUP_ASYNC_WITH = 154,
		FORMAT_VALUE = 155,
		BUILD_CONST_KEY_MAP = 156,
		BUILD_STRING = 157,
		BUILD_TUPLE_UNPACK_WITH_CALL = 158,
	};

	std::map<int, OrCondition> _conditionsbyoffset; // by offset...
	std::map<int, ExprStack> _stackbyoffset; // by offset...
	ExprStack _stack; // current stack

	std::map<unsigned, BGNode> _branchinggraph;
	//std::deque <Loop> _loops;

	std::string _name;
	std::vector<expr_ty> _constants; // need to be converted from PyObject*
	std::vector<PyObject*> _globals; // need to be converted from PyObject*
	std::vector<PyObject*> _varnames;

	void Process();

	stmt_ty GetFunctionDeclStatement();

	~Disassembler()
	{
		for (int k = 0; k < _exprtobecleaned.size(); ++k)
		{
			delete _exprtobecleaned[k];
		}
		_exprtobecleaned.clear();
		for (int k = 0; k < _stmttobecleaned.size(); ++k)
		{
			delete _stmttobecleaned[k];
		}
		_stmttobecleaned.clear();		
		for (int k = 0; k < _slicestobecleaned.size(); ++k)
		{
			delete _slicestobecleaned[k];
		}
		_slicestobecleaned.clear();		
		for (int k = 0; k < _argstobecleaned.size(); ++k)
		{
			delete _argstobecleaned[k];
		}
		_argstobecleaned.clear();
		for (int k = 0; k < _asdl_seqtobecleaned.size(); ++k)
		{
			::free(_asdl_seqtobecleaned[k]);
		}
		_asdl_seqtobecleaned.clear();
		for (int k = 0; k < _asdl_int_seqtobecleaned.size(); ++k)
		{
			::free(_asdl_int_seqtobecleaned[k]);
		}
		_asdl_int_seqtobecleaned.clear();
	}

	Disassembler(PyObject* code);

private:
	// keep track of object to be cleaned-up
	std::vector<expr_ty> _exprtobecleaned;
	std::vector<stmt_ty> _stmttobecleaned;
	std::vector<slice_ty> _slicestobecleaned;
	std::vector<asdl_seq*> _asdl_seqtobecleaned;
	std::vector<asdl_int_seq*> _asdl_int_seqtobecleaned;
	std::vector<arguments_ty> _argliststobecleaned;
	std::vector<arg_ty> _argstobecleaned;

	asdl_seq* alloc_asdl_seq(int size);
	asdl_int_seq* alloc_asdl_int_seq(int size);
	template<typename T> T alloc();

	// source code of the function
	unsigned char* _code;
	int _codelen;
	int _argcount;
	int _nblocals;

	#pragma region Debugging information
	std::string _filename;
	int _firstlineno;
	unsigned char* _lnotab;

	int _currentline;
	int _prevlnotab;
	unsigned char*  _currentlnotab;
	#pragma endregion

	// https://docs.python.org/3/library/dis.html#python-bytecode-instructions
	void AppendCode(unsigned char* codes, int& index);

	void AddBGNode(const BGNode& node);

	// current conditions
	OrCondition _currentconditions; // most recent is last in vector
	bool _stackforward; // true of stack should be forwarded to next instruction.
	// stack operations
	expr_ty StackPopFront();
	void StackPushFront(expr_ty);
	ExprStack StackMerge(const ExprStack& predicted, const ExprStack& current);

	expr_ty BuildBoolopFromConds(const AndCondition& conds);
	expr_ty BuildIfExprFromStackEntry(const StackEntry& entry, const OrCondition& current);
	asdl_seq* BuildASDLSequence(const std::vector<stmt_ty>& statements);
	asdl_seq* BuildASDLSequence(const std::vector<expr_ty>& statements);

	#pragma region branching graph routines

	void MergeBlockStatements();
	void FeedArriveFrom();
	void RemoveUnreachableCode();
	void AssignLocations();
	// to is inclusive
	std::vector<stmt_ty> ExtractBlock(unsigned from, unsigned to);
	// to is inclusive
	std::pair<unsigned,unsigned> GetLocationRange(const BGNodeLocationOption& loc, unsigned from, unsigned to);

	std::map<expr_ty,int> _expressionsByteCodeLocations;
	int GetBytecodeLocation(expr_ty ex)
	{
		auto found = _expressionsByteCodeLocations.find(ex);
		if (found == _expressionsByteCodeLocations.end()) return -1;
		return found->second;
	}

	std::set<expr_ty> _inplaceexpressions;
	bool IsInplace(expr_ty expr)
	{
		return _inplaceexpressions.find(expr) != _inplaceexpressions.end();
	}
	void RegisterInplace(expr_ty expr)
	{
		_inplaceexpressions.insert(expr);
	}

	#pragma endregion

	#pragma region lambda-related

	expr_ty _closureTuple; // name '__closure__'

	#pragma endregion
};
