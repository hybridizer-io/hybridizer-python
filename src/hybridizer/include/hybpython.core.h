// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
//
// The Python semantics, written once and shared by every target. Do not
// include this file directly: hybpython.cuh includes the target's prelude
// first, which defines what this file uses and every GPU language spells its
// own way -- the qualifiers (hyb_hd, hyb_inline...), HYBPY_ON_DEVICE, the
// thread indices, the atomics, the trap, printf and the cell a raise writes to.
//
// Directive: no CUDA (or HIP, or Metal) name belongs in this file outside a
// comment. A primitive one target needs goes in every prelude.
#pragma once

// Python version : behavior is different between 2.x and 3.x, but there may be more
#ifndef PYTHON_VERSION_MAJOR
#define PYTHON_VERSION_MAJOR 3
#endif

#ifndef PYTHON_VERSION_MINOR
#define PYTHON_VERSION_MINOR 6
#endif


// ---------------------------------------------------------------------------
// Compile-time string, for attribute lookup by name: complex::get_attribute
// and thing::get_attribute below both take one.
// ---------------------------------------------------------------------------
class conststr {
	hyb_literal const char* p;
	size_t sz;
public:
	template<size_t N>
	hyb_hd constexpr conststr(hyb_literal const char(&a)[N]) : p(a), sz(N - 1) {}

	hyb_hd constexpr char operator[](size_t n) const
	{
		return n < sz ? p[n] : '\0';
	}
	hyb_hd constexpr size_t size() const { return sz; }

	// const: complex::get_attribute and thing::get_attribute both take a
	// `const conststr&`. C++11 made constexpr members implicitly const,
	// C++14 stopped, and this header compiles at c++14.
	hyb_hd constexpr bool equals(conststr a, int start = 0) const
	{
		return sz == start ?
			(a.sz == start) :
			a.sz < start ?
			false :
			a[start] != p[start] ?
			false :
			equals(a, start + 1);
	}
};

// ---------------------------------------------------------------------------
// A python-visible value of static type T. index_helper below hands these
// back so that a[i].real works, and cast<T, pythonview<T>> unwraps them.
//
// The DEPRECATED copy declared the primary with no storage and enumerated one
// explicit specialization per type (int, double, pylong). index_helper, which
// is newer than that copy, instantiates pythonview<thing> -- a type that list
// never reached, which is why the primary is given the body here instead of
// adding a fifth hand-written specialization. The four that existed held
// `inner`, a converting constructor and operator T(); this generates exactly
// those, for every T.
//
// Directive: get_attribute/set_attribute are deliberately left as
// declarations, exactly as the DEPRECATED copy had them. They are member
// templates, so they cost nothing until something calls them -- and when
// something does, the missing definition is the signal that attribute access
// through a pythonview still needs writing. Do not stub them out with TRAP().
// ---------------------------------------------------------------------------
template <typename T>
struct pythonview
{
	T inner;
	// explicit, and this matters. With both an implicit constructor from T and
	// an implicit conversion back to T, pythonview<T> converted silently in
	// both directions, and any overload set offering one of each became
	// ambiguous. index_helper::set is exactly that -- one overload taking
	// (array_t, index_t, value_t) and one taking all three wrapped -- so
	// a[j] = a[i], where the right-hand side is the pythonview that
	// index_helper::get hands back, matched both and compiled neither.
	//
	// Directive: the conversion out stays implicit -- that is how a subscript
	// feeds into the surrounding expression. Only the way in is explicit.
	explicit hyb_hd pythonview(T d) { inner = d; }
	hyb_hd operator T() { return inner; }

	template <typename U> hyb_hd pythonview<U> get_attribute(conststr atr);
	template <typename U> hyb_hd void set_attribute(conststr atr, pythonview<U> value);
};

// Abort out of a code path the transcoder could not type. Specialized per
// type further down, because the return value has to be something.
template <typename T> hyb_hd pythonview<T> hybtrap();




namespace hybridizer 
{
	namespace python
	{
		#pragma region integral
		template<typename T> struct is_integral { enum { value = false }; };
		template<> struct is_integral<char> { enum { value = true }; };
		template<> struct is_integral<unsigned char> { enum { value = true }; };
		template<> struct is_integral<short> { enum { value = true }; };
		template<> struct is_integral<unsigned short> { enum { value = true }; };
		template<> struct is_integral<int> { enum { value = true }; };
		template<> struct is_integral<unsigned int> { enum { value = true }; };
		template<> struct is_integral<long> { enum { value = true }; };
		template<> struct is_integral<unsigned long> { enum { value = true }; };
		#if HYBPY_HAS_LONG_LONG
		template<> struct is_integral<long long> { enum { value = true }; };
		template<> struct is_integral<unsigned long long> { enum { value = true }; };
		#endif
		#pragma endregion
		#pragma region is_orderable
		template<typename T> struct is_orderable { enum { value = false }; };
		template<> struct is_orderable<char> { enum { value = true }; };
		template<> struct is_orderable<unsigned char> { enum { value = true }; };
		template<> struct is_orderable<short> { enum { value = true }; };
		template<> struct is_orderable<unsigned short> { enum { value = true }; };
		template<> struct is_orderable<int> { enum { value = true }; };
		template<> struct is_orderable<unsigned int> { enum { value = true }; };
		template<> struct is_orderable<long> { enum { value = true }; };
		template<> struct is_orderable<unsigned long> { enum { value = true }; };
		#if HYBPY_HAS_LONG_LONG
		template<> struct is_orderable<long long> { enum { value = true }; };
		template<> struct is_orderable<unsigned long long> { enum { value = true }; };
		#endif
		#if !defined(HYBPY_METAL_SINGLE)
		template<> struct is_orderable<float> { enum { value = true }; };
		#endif
		template<> struct is_orderable<double> { enum { value = true }; };
		#pragma endregion
		#pragma region enable_if
		template<bool val, typename T = void> struct enable_if {};
		template<typename T> struct enable_if<true, T> { typedef T type; };
		#pragma endregion

		// What `raise` and a failed `assert` compile to.
		//
		// They used to be TRAP() below. A trap ends the launch with
		// CUDA_ERROR_LAUNCH_FAILED and takes the CUDA context with it: every
		// compile and every launch after it failed, initcuda included, until
		// the process was restarted -- for a ValueError.
		//
		// A raise now records which one it was in this module-wide cell and
		// returns from the function it is in. The launcher reads the cell
		// back after the kernel, raises the Python exception it names, and
		// the context is untouched. The first raise wins, which is what the
		// compare-and-swap is for: a thousand threads raising leave one code.
		//
		// What this is not is unwinding. A raise inside a device function
		// returns a default value to its caller, which carries on; the other
		// threads finish too. The arrays may hold partial results when the
		// exception reaches Python, exactly as they would after an exception
		// half way through a Python loop.
		//
		// Zero means nothing was raised. The codes are indices into the
		// "raises" list the transcoder puts in the kernel dict, plus one.
		//
		// The cell itself, hybpython_raised, and hybpy_raise_cas are the
		// target's: see hybpython.cuda.h for CUDA.

		hyb_inline hyb_hd void raise_error(int code)
		{
			#if HYBPY_ON_DEVICE
			hybpy_raise_cas(code);
			#else
			throw code;
			#endif
		}

		// What the runtime raises by itself, as opposed to what a kernel's
		// own raise statements do. Those are numbered from one by the
		// transcoder; these are negative so the two cannot meet, and the
		// launcher knows them by value: -(axis + 1) is an index outside
		// that axis of an array, raised_list_index the same for a list or
		// a tuple. raised_array_type is an array that is not of the dtype and
		// rank its annotation says -- see np_typed_is. raised_trap is what
		// TRAP() leaves on a target that cannot trap, raised_atomic64 an
		// atomic add on a 64-bit cell where the target has no 64-bit atomics.
		enum { raised_array_index = -1, raised_list_index = -64, raised_array_type = -65,
			raised_trap = -66, raised_atomic64 = -67 };

		// Python's rule for one index into n cells: a negative one counts
		// from the end, and what is still outside is an IndexError.
		//
		// There was no rule at all. out[-1] wrote the cell in front of the
		// array and out[n + 3] the ones behind it -- and an array is the
		// caller's own memory, mapped rather than copied, so that was
		// silent corruption of whatever numpy had allocated next to it.
		//
		// False means the index names nothing: the caller must not touch
		// memory, and the exception is already on its way. The unsigned
		// compare is both bounds in one test.
		//
		// HYBPYTHON_NO_BOUNDSCHECK removes the test and keeps the wrap, for
		// a kernel whose indices are known good and whose inner loop cannot
		// afford the branch. An index outside the array is then what it was.
		hyb_inline hyb_hd bool py_index_in(hyb_local int64_t& i, int64_t n, int code)
		{
			if (i < 0) i += n;
			#ifndef HYBPYTHON_NO_BOUNDSCHECK
			if ((uint64_t)i >= (uint64_t)n)
			{
				raise_error(code);
				return false;
			}
			#endif
			return true;
		}

		#if HYBPY_HAS_TRAP
		[[noreturn]] hyb_hd void TRAP()
		{
			#if HYBPY_ON_DEVICE
			hybpy_trap();
			// The compiler cannot see that the trap ends the thread, and
			// warns (#1305-D) that a [[noreturn]] function returns.
			__builtin_unreachable();
			#else
			throw 1;
			#endif
		}
		#else
		// A target with no trap (Metal) records a code, as a raise does, and
		// returns: the launcher turns it into a RuntimeError. That is why every
		// TRAP() in a function that returns a value is followed by a return,
		// dead code where TRAP is [[noreturn]].
		hyb_inline hyb_hd void TRAP()
		{
			raise_error(raised_trap);
		}
		#endif

		struct thing;

		#pragma region complex

		struct complex
		{
			double re, im;

			hyb_hd complex() {}

			hyb_hd complex(int a) { re = (double)a; im = 0.0; }
			hyb_hd complex(int64_t a) { re = (double)a; im = 0.0; }
			#if !defined(HYBPY_METAL_SINGLE)
			hyb_hd complex(float a) { re = (double)a; im = 0.0; }
			#endif
			hyb_hd complex(double a) { re = a; im = 0.0; }

			hyb_hd complex(double r, double i) { re = r; im = i; }

			hyb_hd complex(hyb_local const thing& r, hyb_local const thing& i);

			hyb_hd complex conj() const { return complex(re, -im); }
			hyb_hd double real() const { return re; }
			hyb_hd double imag() const { return im; }

			hyb_hd complex operator-() const { return complex(-re, -im); }

			// for .real and .imag => read-only attributes...
			/*
				>>> a = complex(1,2)
				>>> a.real = 12
				Traceback (most recent call last):
				  File "<stdin>", line 1, in <module>
				AttributeError: readonly attribute
				>>> 
			*/
			template<typename T>
			hyb_hd T get_attribute(hyb_local const conststr& attr) const
			{
				if (attr.equals("real")) return T(re);
				else if (attr.equals("imag")) return T(im);
				else
					TRAP();
				return T(re);
			}
		};

		hyb_hd complex operator+(hyb_local const complex& x, hyb_local const complex& y) { return complex(x.re + y.re, x.im + y.im); }
		hyb_hd complex operator-(hyb_local const complex& x, hyb_local const complex& y) { return complex(x.re - y.re, x.im - y.im); }
		hyb_hd complex operator*(hyb_local const double& a, hyb_local const complex& z) { return complex(a * z.re, a * z.im); }
		hyb_hd complex operator*(hyb_local const complex& x, hyb_local const complex& y) { return complex(x.re * y.re - x.im * y.im, x.im * y.re + x.re * y.im); }
		hyb_hd complex operator/(hyb_local const complex& x, hyb_local const complex& y)
		{
			double factor = 1.0 / (y.re*y.re + y.im*y.im);
			return factor * x * y.conj();
		}
		hyb_hd complex operator/(hyb_local const complex& x, hyb_local const double& y)
		{
			double factor = 1.0 / y;
			return factor * x;
		}
		hyb_hd bool operator!=(hyb_local const complex& a, hyb_local const complex& b)
		{
			if ((a.re == b.re) && (a.im == b.im)) return false;
			return true;
		}
		hyb_hd bool operator==(hyb_local const complex& a, hyb_local const complex& b)
		{
			if ((a.re == b.re) && (a.im == b.im)) return true;
			return false;
		}
		// https://en.wikipedia.org/wiki/Complex_logarithm
		hyb_hd complex log(hyb_local const complex& a)
		{
			double r = ::sqrt(a.re * a.re + a.im * a.im);
			complex res;
			res.re = ::log(r);
			res.im = ::atan2(a.im, a.re);
			return res;
		}
		// https://en.wikipedia.org/wiki/Exponential_function#Complex_plane
		hyb_hd complex exp(hyb_local const complex& a)
		{
			complex res;
			double r = ::exp(a.re);
			res.re = r * ::cos(a.im);
			res.im = r * ::sin(a.im);
			return res;
		}

		#pragma endregion

		#pragma region  Math trivia

		// Declared and, until now, never defined for anything but thing, so
		// floordiv below linked to nothing for every arithmetic type.
		template <typename T> hyb_inline hyb_hd T floor(hyb_local const T& a);
		template <typename T> hyb_inline hyb_hd T floor(hyb_local const T& a) { return (T)::floor((double)a); }

		template <> hyb_inline hyb_hd int floor<int>(hyb_local const int& a) { return a; }
		template <> hyb_inline hyb_hd int64_t floor<int64_t>(hyb_local const int64_t& a) { return a; }
		template <> hyb_inline hyb_hd double floor<double>(hyb_local const double& a) { return ::floor(a); }
		template <> hyb_inline hyb_hd complex floor<complex>(hyb_local const complex& a) { TRAP(); return a; }

		template <typename T> hyb_inline hyb_hd T fmod(hyb_local const T& a, hyb_local const T& b);

		template <> hyb_inline hyb_hd int fmod<int>(hyb_local const int& a, hyb_local const int& b) { return a % b; }
		template <> hyb_inline hyb_hd int64_t fmod<int64_t>(hyb_local const int64_t& a, hyb_local const int64_t& b) { return a % b; }
		template <> hyb_inline hyb_hd double fmod<double>(hyb_local const double& a, hyb_local const double& b) { return ::fmod(a,b); }
		template <> hyb_inline hyb_hd complex fmod<complex>(hyb_local const complex& a, hyb_local const complex& b) { TRAP(); return a; }

		#pragma endregion

		#pragma region cast

		typedef int64_t pylong;
		typedef uint64_t pyulong;

		template <typename U, typename V>
		struct cast
		{
			static hyb_hd U from(V v);
		};

		template <typename T>
		struct cast<T, T>
		{
			static hyb_hd T from(T t) { return t; }
		};

		template<> hyb_hd double cast<double, int>::from(int a) { return (double)a; }

		// Generic definition. Without it, cast<U, V> resolved to a declaration
		// and failed at cuLinkComplete for every pair nobody had written out --
		// and the call path below emits a cast for any argument whose type does
		// not match the parameter exactly, so that was most of them.
		//
		// The explicit specializations above and below stay: the ones involving
		// thing need as<U>() / thing(v), which a C-style cast cannot express.
		// A thing pair that is still missing now fails to compile at the call
		// site instead of linking to nothing, which is the better error.
		template <typename U, typename V>
		hyb_hd U cast<U, V>::from(V v) { return (U)v; }
		template<> hyb_hd double cast<double, pylong>::from(pylong a) { return (double)a; }

		template<> hyb_hd pylong cast<pylong, int>::from(int a) { return a; }
		template<> hyb_hd int cast<int, pylong>::from(pylong a) { return (int)a; }

		template<> hyb_hd pyulong cast<pyulong, int>::from(int a) { return (pyulong) a; }
		template<> hyb_hd int cast<int, pyulong>::from(pyulong a) { return (int)a; }

		template<> hyb_hd pyulong cast<pyulong, unsigned int>::from(unsigned int a) { return (pyulong)a; }
		template<> hyb_hd unsigned int cast<unsigned int, pyulong>::from(pyulong a) { return (unsigned int)a; }
		#pragma endregion

		#pragma region thing

		struct pyaccessor;


		struct pydict
		{

		};

		// https://docs.python.org/3/library/stdtypes.html
		enum pytype
		{
			py_none = 0x0,

			py_int = 0x1,
			py_double = 0x2,
			py_complex = 0x3,

			py_numericmask = 0xF,

			py_iterator = 0x10,

			py_list = 0x100,
			py_tuple = 0x200,
			py_range = 0x300,
			py_str = 0x400,
			py_bytes = 0x500,
			py_bytearray = 0x600,
			py_memoryview = 0x700,

			py_sequencemask = 0xF00,

			py_set = 0x1000,
			py_frozenset = 0x2000,

			py_setmask = 0xF000,

			py_dict = 0x10000,
			py_other = 0x100000,

			// hybpython extension
			//
			// A numpy array's tag carries its rank in the low 8 bits and its
			// dtype in the next 8. float64 is dtype 0, so a tag built the old
			// way -- base | rank, with nothing in the dtype bits -- still means
			// what it meant.
			py_numpyndarray_base = 0x1000000, // add dimension at the end up to 255.
			py_numpyndarray_dimmask = 0xFF,
			py_numpyndarray_dtypemask = 0xFF00,
			py_numpyndarray_dtypeshift = 8,

			// lets treat boolean as an int...
			py_bool = 0x200000,

			// function pointers and lambdas
			py_funcptr = 0x400000,
			py_lambda  = 0x800000, // lambda may have capture
		};

		struct pylist;

		struct pyfuncptr
		{
			hyb_global void* ptr;
		};

		struct pylambda
		{
			hyb_global void* ptr;
			hyb_global pylist* capture;
		};

		template <typename index_t, typename value_t>
		struct pylist_accessor
		{
			static hyb_hd void set(hyb_local const pylist& l, index_t i, hyb_local const value_t& v);
			static hyb_hd value_t get(hyb_local const pylist& l, index_t i);
		};

		// pylist is a list of thing
		struct pylist
		{
			int64_t _size;
			hyb_global thing* data;

			template <typename index_t, typename value_t>
			hyb_hd void set(index_t i, value_t v)
			{
				pylist_accessor<index_t, value_t>::set(*this, i, v);
			}

			template <typename index_t, typename value_t>
			hyb_hd value_t get(index_t i)
			{
				return pylist_accessor<index_t, value_t>::get(*this, i);
			}
		};

		static_assert(sizeof(pylist) == 16, "INCONSISTENT SIZEOF pylist");

		// numpy's dtypes, as far as a kernel maps them. float64 is 0 so that a
		// type tag with nothing in its dtype bits still means float64.
		//
		// What is absent is refused by the marshaller, which names the dtype:
		// float16 would need __half, complex128 needs two cells per element and
		// a different conversion, and the object and string dtypes are not data
		// a kernel can hold.
		enum npdtype
		{
			np_float64 = 0,
			np_float32,
			np_int64,
			np_int32,
			np_int16,
			np_int8,
			np_uint64,
			np_uint32,
			np_uint16,
			np_uint8,
			np_bool,
		};

		// data is char* and the offsets below are in bytes, which is the unit
		// numpy's strides are already in. It used to be double* with the stride
		// divided by 8, and that division was the one place the whole path
		// assumed float64.
		struct numpyndarraybase
		{
			hyb_global char* data;
		};

		struct npshape
		{
			int64_t stride; // in bytes
			int64_t shape;
		};

		// A pointer and one {stride, length} per axis, and nothing else. The
		// set/get and offset members it used to carry are gone: every subscript
		// path now goes through np_byteoffset_of, which folds over a parameter
		// pack and so has one definition for every rank -- the one-axis case
		// included, where offset() was a second copy of the same arithmetic
		// with the float64 assumption baked in.
		//
		// It starts with the same pointer numpyndarraybase is, which is what a
		// thing holds, rather than deriving from it: MSL has no derived
		// classes.
		template<int dim>
		struct numpyndarray
		{
			hyb_global char* data;
			npshape shape[dim];
		};

		// Two anonymous unions, under Metal too: MSL accepts a union whose
		// members are all trivially copyable -- hyb_double and complex are --
		// and refuses only a type holding one as the pointee of a kernel's
		// buffer parameter, which the Metal entry point never declares (its
		// arguments arrive as one block of bytes). Plain storage read through
		// casts would have done for Metal, but compiled to different PTX.
		struct thing
		{
			union // __thing_type // for debugging display purposes, we name unions
			{
				pytype _type;
				int64_t _type__padding;
			} ; 

			union // __thing_value // for debugging display purposes, we name unions
			{
				int64_t _int;
				uint64_t _uint;
				double _double;
				complex _complex;
				hyb_global pydict* _dict;
				hyb_global pylist* _list;
				hyb_global pylist* _tuple;
				hyb_global numpyndarraybase* _npbase;

				int _bool;

				pyfuncptr _func;
				pylambda _lambda;
			} ;

			hyb_hd thing()
			{
				_type = py_none;
			}

			#pragma region Constructors

			#define hyb_explicit explicit

			hyb_hd hyb_explicit thing(hyb_local bool const& i)
			{
				_type = pytype::py_bool;
				_bool = i ? 1 : 0;
			}

			hyb_hd hyb_explicit thing(hyb_local int const& i)
			{
				_type = pytype::py_int;
				_int = i;
			}

			hyb_hd hyb_explicit thing(hyb_local unsigned int const & i)
			{
				_type = pytype::py_int;
				_int = i;
			}

			hyb_hd hyb_explicit thing(hyb_local pylong const& i)
			{
				_type = pytype::py_int;
				_int = i;
			}

			hyb_hd hyb_explicit thing(hyb_local pyulong const& i)
			{
				_type = pytype::py_int;
				_uint = i;
			}

			hyb_hd hyb_explicit thing(hyb_local double const& z)
			{
				_type = pytype::py_double;
				_double = z;
			}

			hyb_hd hyb_explicit thing(hyb_local complex const& z)
			{
				_type = pytype::py_complex;
				_complex = z;
			}

			hyb_hd hyb_explicit thing(hyb_global pylist* const& l)
			{
				_type = pytype::py_list;
				_list = l;
			}

			// The hand-written copy is CUDA's and HIP's. Under Metal a thing
			// is copied between address spaces -- into a list cell in device
			// memory, out of the argument block -- and only the implicit
			// (trivial) copy does that: a member's `this` is in one address
			// space. HYBPY_TRIVIAL_THING says which. The implicit one copies
			// all 24 bytes, the tag's upper half included.
			#if !HYBPY_TRIVIAL_THING
			// copy constructor
			hyb_hd thing(hyb_local thing const& t)
			{
				_type = t._type;
				_complex = t._complex;
			}
			#endif

			template<int dim>
			hyb_hd hyb_explicit thing(hyb_global const numpyndarray<dim>*& np)
			{
				_type = (pytype) (pytype::py_numpyndarray_base | (dim & py_numpyndarray_dimmask));
				_npbase = (hyb_global numpyndarraybase*)np;
			}

			#undef hyb_explicit

			#pragma endregion

			#pragma region Operator=

			hyb_hd hyb_local thing& operator=(hyb_local bool const & i)
			{
				_type = pytype::py_bool;
				_bool = i ? 1 : 0;
				return *this;
			}

			hyb_hd hyb_local thing& operator=(hyb_local int const & i)
			{
				_type = pytype::py_int;
				_int = i;
				return *this;
			}

			hyb_hd hyb_local thing& operator=(hyb_local unsigned int const & i)
			{
				_type = pytype::py_int;
				_int = i;
				return *this;
			}

			hyb_hd hyb_local thing& operator=(hyb_local double const & z)
			{
				_type = pytype::py_double;
				_double = z;
				return *this;
			}

			hyb_hd hyb_local thing& operator=(hyb_local complex const & z)
			{
				_type = pytype::py_complex;
				_complex = z;
				return *this;
			}

			hyb_hd hyb_local thing& operator=(hyb_global pylist* const & l)
			{
				_type = pytype::py_list;
				_list = l;
				return *this;
			}

			#if !HYBPY_TRIVIAL_THING
			hyb_hd hyb_local thing& operator=(hyb_local thing const & t)
			{
				_type = t._type;
				_complex = t._complex;
				return *this;
			}
			#endif

			template<int dim>
			hyb_hd hyb_local thing& operator=(hyb_global numpyndarray<dim>* const & np)
			{
				_type = (pytype)(pytype::py_numpyndarray_base | (dim & py_numpyndarray_dimmask));
				_npbase = (hyb_global numpyndarraybase*)np;
				return *this;
			}

			#pragma endregion

			template <typename T>
			hyb_hd_both T as() const;

			hyb_hd thing astype(pytype t) const;

			enum op_t
			{
				add, sub, mul, div, floordiv, mod,
				// compare
				comp_lt, comp_gt, comp_eq, comp_ge, comp_le, comp_neq,
				// integer only
				lshift, rshift, bitAnd, bitOr, bitXor
			};

			template<op_t op, typename T, typename E = void>
			struct operateint;

			template<op_t op, typename T>
			struct operateint <op, T, typename enable_if < is_integral<T>::value >::type >
			{
				static hyb_hd T eval(hyb_local const T& left, hyb_local const T& right)
				{
					switch (op)
					{
					case op_t::lshift: return left << right; 
					case op_t::rshift: return left >> right; 
					case op_t::bitXor: return left ^ right;
					case op_t::bitOr: return left | right;
					case op_t::bitAnd: return left & right;

					default:
						TRAP();
					}
					return left;
				}
			};

			template<op_t op, typename T>
			struct operateint <op, T, typename enable_if < !is_integral<T>::value >::type >
			{
				static hyb_hd T eval(hyb_local const T& left, hyb_local const T& right)
				{
					TRAP();
					return left;
				}
			};

			template<op_t op, typename T>
			hyb_hd static inline T operate(hyb_local const thing& a, hyb_local const thing& b, pytype type)
			{
				T left = a.as<T>();
				T right = b.as<T>();

				T val;

				switch (op)
				{
				case op_t::bitXor:
				case op_t::bitOr: 
				case op_t::bitAnd:
				case op_t::lshift:
				case op_t::rshift: 
					val = operateint<op, T>::eval(left, right); 
					break;
				case op_t::add: val = left + right; break;
				case op_t::sub: val = left - right; break;
				case op_t::mul: val = left * right; break;
				case op_t::div: val = left / right; break;
				case op_t::mod: val = fmod<T>(left, right); break;
				case op_t::floordiv: 
				{
					val = floor<T>(left / right);
					break;
				}
				default:
					// TODO : error ?
					break;
				}

				return val;
			}

			template<op_t op>
			hyb_hd static inline thing operateany(hyb_local const thing& a, hyb_local const thing& b)
			{
				thing res;
				if ((a._type & py_numericmask) == 0) return res;
				if ((b._type & py_numericmask) == 0) return res;

				pytype type = a._type > b._type ? a._type : b._type;
				switch (type)
				{
				case py_int: 
				{
					#if PYTHON_VERSION_MAJOR==3
					if (op == op_t::div)
					{
						res._type = py_double;
						res._double = operate<op, double>(a, b, py_double);
						return res;
					} else
					#endif
					// pylong, not int: _int is 64 bits and so is every int64 array
					// cell, and operating in C++ int truncated both to 32.
					res._int = operate<op, pylong>(a, b, type); 
					break;
				}
				case py_double: res._double = operate<op, double>(a, b, type); break;
				case py_complex: res._complex = operate<op, complex>(a, b, type); break;
				default:
					// TODO : error ?
					break;
				}

				res._type = type;

				return res;
			}

			template<op_t op, typename T, typename E = void>
			struct docompare;

			template<op_t op, typename T>
			struct docompare <op, T, typename enable_if < is_orderable<T>::value >::type >
			{
				static hyb_hd bool eval(hyb_local const thing& a, hyb_local const thing& b)
				{
					T left = a.as<T>();
					T right = b.as<T>();

					switch (op)
					{
					case op_t::comp_lt: return left < right;
					case op_t::comp_gt: return left > right;
					case op_t::comp_ge: return left >= right;
					case op_t::comp_le: return left <= right;

					case op_t::comp_eq: return left == right;
					case op_t::comp_neq: return left != right;
					default:
						TRAP();
					}
					return false;
				}
			};

			template<op_t op, typename T>
			struct docompare <op, T, typename enable_if < !is_orderable<T>::value >::type >
			{
				static hyb_hd bool eval(hyb_local const thing& a, hyb_local const thing& b)
				{
					T left = a.as<T>();
					T right = b.as<T>();

					switch (op)
					{
					case op_t::comp_eq: return left == right;
					case op_t::comp_neq: return left != right;
					default:
						TRAP();
					}
					return false;
				}
			};

			template<op_t op>
			hyb_hd static inline bool operatecompare(hyb_local const thing& a, hyb_local const thing& b)
			{
				// comparison is also supported for non numeric masks => yet not supported for now
				if ((a._type & py_numericmask) == 0) TRAP();
				if ((b._type & py_numericmask) == 0) TRAP();

				pytype type = a._type > b._type ? a._type : b._type;
				switch (type)
				{
				case py_int: return docompare<op, pylong>::eval(a, b);
				case py_double: return docompare<op, double>::eval(a, b);
				case py_complex: return docompare<op, complex>::eval(a, b);
				default:
					TRAP();
				}
				return false;
			}

			hyb_hd inline double real()
			{
				if (_type == pytype::py_complex)
					return _complex.re;
				TRAP();
				return 0.0;
			}

			hyb_hd inline double imag()
			{
				if (_type == pytype::py_complex)
					return _complex.im;
				TRAP();
				return 0.0;
			}

			/*
			
			>>> a = 12
			>>> a += 30.0
			>>> a
			42.0

			*/

			template<typename T> 
			hyb_hd thing operator+=(hyb_local T const& val)
			{
				*this = *this + val;
				return *this;
			}

			template<typename T>
			hyb_hd thing operator-=(hyb_local T const& val)
			{
				*this = *this - val;
				return *this;
			}

			template<typename T>
			hyb_hd thing operator*=(hyb_local T const& val)
			{
				*this = *this * val;
				return *this;
			}

			template<typename T>
			hyb_hd thing operator/=(hyb_local T const& val)
			{
				*this = *this / val;
				return *this;
			}


			hyb_hd thing operator-() const
			{
				thing res;
 				res._type = _type;
				switch (_type)
				{
				case pytype::py_int: res._int = -_int; break;
				case pytype::py_double: res._double = -_double; break;
				case pytype::py_complex: res._complex = -_complex; break;
				default: TRAP();
				}
				return res;
			}

			hyb_hd thing operator~() const
			{
				thing res;
				res._type = _type;
				switch (_type)
				{
				case pytype::py_int: res._int = ~_int; break;
				default: TRAP();
				}
				return res;
			}

			hyb_hd bool operator!() const ;

			// TODO
			hyb_hd void set_field(hyb_literal const char* field, hyb_local const thing& value);

			hyb_hd pyaccessor get_field(hyb_literal const char* field);


			template<typename T>
			hyb_hd T get_attribute(hyb_local const conststr& attr) const
			{
				if (attr.equals("real"))
				{
					if (_type == pytype::py_complex)
						return T(_complex.real());
					TRAP();
				}
				else if (attr.equals("imag"))
				{
					if (_type == pytype::py_complex)
						return T(_complex.imag());
					TRAP();
				}
				else
					TRAP();
				return T();
			}

			#pragma region callable -- returns a thing !

			template<typename... args_t>
			hyb_hd thing operator()(args_t... args);

			#pragma endregion
		};

		static_assert(sizeof(thing) == 24, "INCONSISTENT THING SIZE !!!");

		template<>
		hyb_hd bool thing::as<bool>() const
		{
			if (_type == py_bool) return _bool != 0;
			if (_type == py_int) return _int != 0;
			if (_type == py_double) return _double != 0.0;
			if (_type == py_complex) return _complex != complex(0.0,0.0);
			TRAP(); // TODO: something else...
			return false;
		}

		hyb_hd bool thing::operator!() const
		{
			return !as<bool>();
		}

		template<>
		hyb_hd int thing::as<int>() const
		{
			if (_type == py_int) return (int)_int;
			return 0;
		}

		template<>
		hyb_hd pylong thing::as<pylong>() const
		{
			if (_type == py_int) return (pylong)_int;
			return 0;
		}

		template<>
		hyb_hd pyulong thing::as<pyulong>() const
		{
			if (_type == py_int) return (pyulong)_int;
			return 0;
		}

		template<>
		hyb_hd double thing::as<double>() const
		{
			if (_type == py_int) return (double)_int;
			if (_type == py_double) return _double;
			// numpy stores True in a float64 array as 1.0. Without this line a
			// thing carrying py_bool came out as 0.0, so a dynamically typed
			// True written into an array was a wrong answer rather than a
			// refusal. astype(py_double) goes through here, so it was wrong too.
			if (_type == py_bool) return _bool ? 1.0 : 0.0;
			return 0.0;
		}

		template<>
		hyb_hd complex thing::as<complex>() const
		{
			if (_type == py_int) return complex(_int);
			if (_type == py_double) return complex(_double);
			if (_type == py_complex) return _complex;
			return 0.0;
		}

		// used for capture parameter forwarding...
		template<>
		hyb_hd hyb_local hybridizer::python::thing const& thing::as< hyb_local hybridizer::python::thing const&>() const
		{
			return *this;
		}

		template<>
		hyb_hd thing thing::as<thing>() const
		{
			return *this;
		}

		template<> hyb_hd pylong cast<pylong, thing>::from(thing a) { return a.as<pylong>(); }
		template<> hyb_hd int cast<int, thing>::from(thing a) { return a.as<int>(); }
		template<> hyb_hd double cast<double, thing>::from(thing a) { return a.as<double>(); }
		// Needed by the augmented operators: the inferred result type is thing
		// whenever either operand is, and the target may be a bool.
		template<> hyb_hd bool cast<bool, thing>::from(thing a) { return a.as<bool>(); }

		template<> hyb_hd thing cast<thing, pylong >::from(pylong a) { return thing(a); }
		template<> hyb_hd thing cast<thing, int    >::from(int    a) { return thing(a); }
		template<> hyb_hd thing cast<thing, double >::from(double a) { return thing(a); }


		// TODO
		hyb_hd int hybstrcmp(hyb_literal const char* a, hyb_literal const char* b) { return 0; }


		hyb_hd void thing::set_field(hyb_literal const char* field, hyb_local const thing& value)
		{
			if (hybstrcmp(field, "real") == 0)
			{
				_complex.re = value.as<double>();
				return;
			}
			TRAP();
		}

		hyb_hd thing thing::astype(pytype t) const
		{
			thing res;
			res._type = t;
			switch (t)
			{
			case py_int: res._int = as<int>(); break;
			case py_double: res._double = as<double>(); break;
			case py_complex: res._complex = as<complex>(); break;
			default: // TODO ??
				break;
			}
			return res;
		}

		// Backing store for a list or tuple literal. pylist is a view -- a size
		// and a pointer -- so a literal needs something to point at, and that
		// something cannot live inside the expression that builds it. The
		// transcoder declares one of these in the enclosing block and hands out
		// a thing that refers to it.
		//
		// Directive: the storage is block-scoped, so a thing built from it must
		// not outlive the block the literal was written in. That is why the
		// transcoder only builds one as the right-hand side of an assignment,
		// where the variable it is bound to has the same scope.
		template <int N>
		struct pylist_literal
		{
			thing _items[N];
			pylist _view;

			hyb_hd pylist_literal()
			{
				_view._size = N;
				_view.data = _items;
			}

			// Under Metal a literal lives in the thread's arena, in device
			// memory (where anything a thing points at has to be), and is
			// never constructed: the generated code calls init instead. Hence
			// the hyb_global on the members, which is `device` there.
			hyb_hd void init() hyb_global
			{
				_view._size = N;
				_view.data = _items;
			}

			hyb_hd void put(int64_t i, thing v) hyb_global { _items[i] = v; }

			hyb_hd thing as_list() hyb_global { return thing(&_view); }

			hyb_hd thing as_tuple() hyb_global
			{
				thing res(&_view);
				res._type = pytype::py_tuple;
				return res;
			}
		};

		// What index a dynamically typed value names.
		//
		// thing::as<pylong> answers 0 for anything that is not already py_int,
		// so a[j] where j came out of a float64 array silently read a[0]. numpy
		// raises IndexError for a float index -- "only integers, slices and
		// ellipsis are valid indices" -- and a trap is what a kernel has in
		// place of raising, the way the raise statement compiles.
		//
		// A boolean is a valid index in Python, where True is 1.
		//
		// Written once because the five places that used to say
		// i.as<int64_t>() -- the numpy path and four list accessors -- are the
		// same question asked five times.
		hyb_inline hyb_hd int64_t py_index_of(thing i)
		{
			if (i._type == pytype::py_int) return i._int;
			if (i._type == pytype::py_bool) return i._bool ? 1 : 0;
			TRAP();
			return 0;
		}

		#pragma region pylist set/get

		// One cell of a list or a tuple, or null when the index names none
		// -- in which case IndexError is already raised and the accessors
		// below write nothing and read a zero. A zero rather than an empty
		// thing: the kernel carries on to its end, and arithmetic on a value
		// with no type is a trap, which would cost the context the raise
		// was there to save.
		hyb_inline hyb_hd hyb_global thing* pylist_cell(hyb_local const pylist& l, int64_t i)
		{
			return py_index_in(i, l._size, raised_list_index) ? (l.data + i) : nullptr;
		}

		template <>
		struct pylist_accessor<thing, thing>
		{
			static hyb_hd void set(hyb_local const pylist& l, thing i, hyb_local const thing& v)
			{
				hyb_global thing* cell = pylist_cell(l, py_index_of(i));
				if (cell != nullptr) *cell = v;
			}
			static hyb_hd thing get(hyb_local const pylist& l, thing i)
			{
				hyb_global thing* cell = pylist_cell(l, py_index_of(i));
				return (cell != nullptr) ? *cell : thing((pylong)0);
			}
		};

		template <typename value_t>
		struct pylist_accessor<thing, value_t>
		{
			static hyb_hd void set(hyb_local const pylist& l, thing i, hyb_local const value_t& v)
			{
				hyb_global thing* cell = pylist_cell(l, py_index_of(i));
				if (cell != nullptr) *cell = thing(v);
			}
			static hyb_hd thing get(hyb_local const pylist& l, thing i)
			{
				hyb_global thing* cell = pylist_cell(l, py_index_of(i));
				thing res = (cell != nullptr) ? *cell : thing((pylong)0);
				return res.as<value_t>();
			}
		};

		template <typename index_t>
		struct pylist_accessor<index_t, thing>
		{
			static hyb_hd void set(hyb_local const pylist& l, index_t i, hyb_local const thing& v)
			{
				hyb_global thing* cell = pylist_cell(l, (int64_t)i);
				if (cell != nullptr) *cell = v;
			}
			static hyb_hd thing get(hyb_local const pylist& l, index_t i)
			{
				hyb_global thing* cell = pylist_cell(l, (int64_t)i);
				return (cell != nullptr) ? *cell : thing((pylong)0);
			}
		};

		template <typename index_t, typename value_t>
		hyb_hd void pylist_accessor<index_t, value_t>::set(hyb_local const pylist& l, index_t i, hyb_local const value_t& v)
		{
			hyb_global thing* cell = pylist_cell(l, (int64_t)i);
			if (cell != nullptr) *cell = thing(v);
		}

		template <typename index_t, typename value_t>
		hyb_hd value_t pylist_accessor<index_t, value_t>::get(hyb_local const pylist& l, index_t i)
		{
			hyb_global thing* cell = pylist_cell(l, (int64_t)i);
			thing res = (cell != nullptr) ? *cell : thing((pylong)0);
			return res.as<value_t>();
		}

		#pragma endregion

		#pragma region npndarray set/get

		// set/get used to be declared generically and then defined only for the
		// index/value pairs someone had needed: (pylong|int|thing, thing),
		// (int64_t, int64_t) and (pylong|int, bool). Anything else -- most
		// ordinarily, writing a plain double at an int index, which is what
		// `out[0] = 1.0` compiles to -- transcoded and compiled and then failed
		// to link on an undefined numpyndarray<1>::set<int, double>. Any
		// enumeration of this shape runs out; this one had.
		//
		// Two traits say how an index and a value cross the boundary, and the
		// definitions below are generic over both. The eleven specializations
		// they replace are each reproduced exactly.
		//
		// Directive: the element type appears only in code written from the
		// two macro lists below -- np_peek, np_poke, and the atomics further
		// down. Everything else works in bytes and in things, so a new dtype is
		// a row in those lists and a row in the marshaller's format table, and
		// the rest of the runtime learns it for free. Nowhere else.

		// How an index becomes an element index.
		template<typename index_t> struct np_at
		{
			static hyb_inline hyb_hd int64_t of(index_t i) { return (int64_t)i; }
		};
		template<> struct np_at<thing>
		{
			static hyb_inline hyb_hd int64_t of(thing i) { return py_index_of(i); }
		};

		// How a value crosses to and from a cell. The currency is a thing, not
		// a double: an int64 array holds values a double cannot represent
		// exactly above 2**53, and routing an int64 read through a double was
		// losing them. np_peek and np_poke do the rest, per dtype.
		//
		// np_store used to sit beside this, converting to the double the cell
		// was assumed to be. There is no such assumption left, so it is gone
		// and np_cell::store is the only direction.
		template<typename value_t> struct np_cell
		{
			static hyb_inline hyb_hd thing store(value_t v) { return thing(v); }
			static hyb_inline hyb_hd value_t load(thing t) { return t.as<value_t>(); }
		};
		template<> struct np_cell<thing>
		{
			static hyb_inline hyb_hd thing store(thing v) { return v; }
			static hyb_inline hyb_hd thing load(thing t) { return t; }
		};

		// A thing on its way into a floating-point cell. astype rather than
		// as<double>, which is what the float64 path has always done.
		hyb_inline hyb_hd double np_as_real(thing v)
		{
			return ((pytype::py_double != v._type)
				? v.astype(pytype::py_double) : v)._double;
		}

		// A thing on its way into an integer cell. numpy truncates toward zero
		// when a float is assigned into an integer array -- a[0] = 2.7 gives 2
		// -- and thing::as<pylong> answers 0 for anything that is not already
		// py_int, so the double and bool cases have to be taken here.
		hyb_inline hyb_hd int64_t np_as_integer(thing v)
		{
			if (v._type == pytype::py_int) return v._int;
			if (v._type == pytype::py_bool) return v._bool ? 1 : 0;
			return (int64_t)(np_as_real(v));
		}

		// The dtypes, as two lists: the ones whose cell holds a real number and
		// the ones whose cell holds an integer. Written once each so that
		// np_peek and np_poke cannot drift apart, and so that adding a dtype is
		// a line rather than four.
		#if defined(HYBPY_METAL_SINGLE)
		// Dtype codes keep their ABI, but an eight-byte floating-point cell
		// cannot be read or written by the native binary32 runtime.
		#define HYB_NP_REAL_DTYPES(F) F(np_float32, float)
		#else
		#define HYB_NP_REAL_DTYPES(F) \
			F(np_float64, double)     \
			F(np_float32, float)
		#endif

		#define HYB_NP_INT_DTYPES(F)  \
			F(np_int64,  int64_t)     \
			F(np_int32,  int32_t)     \
			F(np_int16,  int16_t)     \
			F(np_int8,   int8_t)      \
			F(np_uint64, uint64_t)    \
			F(np_uint32, uint32_t)    \
			F(np_uint16, uint16_t)    \
			F(np_uint8,  uint8_t)

		// One cell, read. The tag says which dtype, the byte offset says which
		// cell, and this is one of the two places in the file that knows what
		// an element looks like.
		hyb_inline hyb_hd thing np_peek(hyb_global const char* cell, npdtype dt)
		{
			switch (dt)
			{
			#define HYB_NP_PEEK_REAL(code, ctype) \
				case code: return thing((double)(*(hyb_global const ctype*)cell));
			HYB_NP_REAL_DTYPES(HYB_NP_PEEK_REAL)
			#undef HYB_NP_PEEK_REAL

			#define HYB_NP_PEEK_INT(code, ctype) \
				case code: return thing((pylong)(*(hyb_global const ctype*)cell));
			HYB_NP_INT_DTYPES(HYB_NP_PEEK_INT)
			#undef HYB_NP_PEEK_INT

			// numpy's bool_ is one byte holding 0 or 1.
			case np_bool: return thing(*(hyb_global const unsigned char*)cell != 0);
			}
			// A dtype the marshaller should have refused, which means the
			// kernel and its caller disagree about what was passed.
			TRAP();
			return thing();
		}

		// One cell, written.
		hyb_inline hyb_hd void np_poke(hyb_global char* cell, npdtype dt, thing v)
		{
			switch (dt)
			{
			#define HYB_NP_POKE_REAL(code, ctype) \
				case code: *(hyb_global ctype*)cell = (ctype)np_as_real(v); return;
			HYB_NP_REAL_DTYPES(HYB_NP_POKE_REAL)
			#undef HYB_NP_POKE_REAL

			#define HYB_NP_POKE_INT(code, ctype) \
				case code: *(hyb_global ctype*)cell = (ctype)np_as_integer(v); return;
			HYB_NP_INT_DTYPES(HYB_NP_POKE_INT)
			#undef HYB_NP_POKE_INT

			case np_bool: *(hyb_global unsigned char*)cell = v.as<bool>() ? 1 : 0; return;
			}
			TRAP();
		}

		// Byte offset over any number of axes, folded left to right with the
		// axis as a template argument so the whole thing is a constant
		// expression apart from the indices themselves. Each axis contributes
		// its own byte stride, which is what makes a non-contiguous array work
		// -- and now also what makes an array of any element size work, since
		// nothing here divides by an item size it has had to assume.
		//
		// Each index goes through py_index_in on its own axis, so a negative
		// one counts from the end of that axis and one outside it is an
		// IndexError naming the axis. The offset is added to `offset`; false
		// means there is no such cell and nothing may be read or written.
		template <int dim, int axis>
		hyb_inline hyb_hd bool np_byteoffset_of(hyb_global const numpyndarray<dim>* ar,
			hyb_local int64_t& offset)
		{
			return true;
		}

		template <int dim, int axis, typename first_t, typename ... rest_t>
		hyb_inline hyb_hd bool np_byteoffset_of(hyb_global const numpyndarray<dim>* ar,
			hyb_local int64_t& offset, first_t i, rest_t ... rest)
		{
			int64_t at = np_at<first_t>::of(i);
			if (!py_index_in(at, ar->shape[axis].shape, raised_array_index - axis))
				return false;
			offset += ar->shape[axis].stride * at;
			return np_byteoffset_of<dim, axis + 1>(ar, offset, rest...);
		}

		// One cell of an array of any rank, named by as many indices as it has
		// axes. The rank is checked against the tag by the callers, which is
		// where a kernel and its caller disagreeing is worth a trap.
		template <int dim, typename value_t, typename ... index_t>
		hyb_inline hyb_hd void np_set(hyb_global numpyndarray<dim>* ar, npdtype dt,
			value_t v, index_t ... i)
		{
			int64_t offset = 0;
			if (!np_byteoffset_of<dim, 0>(ar, offset, i...))
				return;
			np_poke(ar->data + offset, dt, np_cell<value_t>::store(v));
		}

		template <int dim, typename value_t, typename ... index_t>
		hyb_inline hyb_hd value_t np_get(hyb_global numpyndarray<dim>* ar, npdtype dt,
			index_t ... i)
		{
			int64_t offset = 0;
			if (!np_byteoffset_of<dim, 0>(ar, offset, i...))
				// A zero, not an empty thing; see pylist_cell.
				return np_cell<value_t>::load(thing((pylong)0));
			return np_cell<value_t>::load(np_peek(ar->data + offset, dt));
		}

		#pragma endregion

		// CANNOT BE PASSED AS A PARAMETER : 
		struct pyaccessor
		{
			hyb_local thing* obj;
			hyb_literal const char* field;

			hyb_hd void operator=(hyb_local const thing& value)
			{
				obj->set_field(field, value);
			}
		};

		hyb_hd pyaccessor thing::get_field(hyb_literal const char* field)
		{
			pyaccessor res;
			res.obj = this;
			res.field = field;
			return res;
		}

		// #include <type_traits>

		hyb_hd thing operator+(hyb_local const thing& a, hyb_local const thing& b) { return thing::operateany < thing::op_t::add >(a, b); }
		hyb_hd thing operator-(hyb_local const thing& a, hyb_local const thing& b) { return thing::operateany < thing::op_t::sub >(a, b); }
		hyb_hd thing operator*(hyb_local const thing& a, hyb_local const thing& b) { return thing::operateany < thing::op_t::mul >(a, b); }
		hyb_hd thing operator/(hyb_local const thing& a, hyb_local const thing& b) { return thing::operateany < thing::op_t::div >(a, b); }
		hyb_hd thing operator%(hyb_local const thing& a, hyb_local const thing& b) { return thing::operateany < thing::op_t::mod >(a, b); }
		hyb_hd thing operator>>(hyb_local const thing& a, hyb_local const thing& b) { return thing::operateany < thing::op_t::rshift >(a, b); }
		hyb_hd thing operator<<(hyb_local const thing& a, hyb_local const thing& b) { return thing::operateany < thing::op_t::lshift >(a, b); }
		hyb_hd thing operator&(hyb_local const thing& a, hyb_local const thing& b) { return thing::operateany < thing::op_t::bitAnd >(a, b); }
		hyb_hd thing operator|(hyb_local const thing& a, hyb_local const thing& b) { return thing::operateany < thing::op_t::bitOr >(a, b); }
		hyb_hd thing operator^(hyb_local const thing& a, hyb_local const thing& b) { return thing::operateany < thing::op_t::bitXor >(a, b); }
		hyb_hd bool operator<(hyb_local const thing& a, hyb_local const thing& b) { return thing::operatecompare < thing::op_t::comp_lt >(a, b); }
		hyb_hd bool operator>(hyb_local const thing& a, hyb_local const thing& b) { return thing::operatecompare < thing::op_t::comp_gt >(a, b); }
		hyb_hd bool operator<=(hyb_local const thing& a, hyb_local const thing& b) { return thing::operatecompare < thing::op_t::comp_le >(a, b); }
		hyb_hd bool operator>=(hyb_local const thing& a, hyb_local const thing& b) { return thing::operatecompare < thing::op_t::comp_ge >(a, b); }
		hyb_hd bool operator==(hyb_local const thing& a, hyb_local const thing& b) { return thing::operatecompare < thing::op_t::comp_eq >(a, b); }
		hyb_hd bool operator!=(hyb_local const thing& a, hyb_local const thing& b) { return thing::operatecompare < thing::op_t::comp_neq >(a, b); }
		
		hyb_hd bool operator||(hyb_local const thing& a, hyb_local const thing& b) { return a.as<bool>() || b.as<bool>(); }
		hyb_hd bool operator&&(hyb_local const thing& a, hyb_local const thing& b) { return a.as<bool>() && b.as<bool>(); }

		template <typename T> hyb_hd thing operator+(hyb_local const thing& a, hyb_local const T& b) { return thing::operateany < thing::op_t::add >(a, thing(b)); }
		template <typename T> hyb_hd thing operator-(hyb_local const thing& a, hyb_local const T& b) { return thing::operateany < thing::op_t::sub >(a, thing(b)); }
		template <typename T> hyb_hd thing operator*(hyb_local const thing& a, hyb_local const T& b) { return thing::operateany < thing::op_t::mul >(a, thing(b)); }
		template <typename T> hyb_hd thing operator/(hyb_local const thing& a, hyb_local const T& b) { return thing::operateany < thing::op_t::div >(a, thing(b)); }
		template <typename T> hyb_hd thing operator%(hyb_local const thing& a, hyb_local const T& b) { return thing::operateany < thing::op_t::mod >(a, thing(b)); }
		template <typename T> hyb_hd thing operator>>(hyb_local const thing& a, hyb_local const T& b) { return thing::operateany < thing::op_t::rshift >(a, thing(b)); }
		template <typename T> hyb_hd thing operator<<(hyb_local const thing& a, hyb_local const T& b) { return thing::operateany < thing::op_t::lshift >(a, thing(b)); }
		template <typename T> hyb_hd thing operator&(hyb_local const thing& a, hyb_local const T& b) { return thing::operateany < thing::op_t::bitAnd >(a, thing(b)); }
		template <typename T> hyb_hd thing operator|(hyb_local const thing& a, hyb_local const T& b) { return thing::operateany < thing::op_t::bitOr >(a,  thing(b)); }
		template <typename T> hyb_hd thing operator^(hyb_local const thing& a, hyb_local const T& b) { return thing::operateany < thing::op_t::bitXor >(a, thing(b)); }
		template <typename T> hyb_hd bool operator<(hyb_local const thing& a,  hyb_local const T& b) { return thing::operatecompare < thing::op_t::comp_lt >(a, thing(b)); }
		template <typename T> hyb_hd bool operator>(hyb_local const thing& a,  hyb_local const T& b) { return thing::operatecompare < thing::op_t::comp_gt >(a, thing(b)); }
		template <typename T> hyb_hd bool operator<=(hyb_local const thing& a, hyb_local const T& b) { return thing::operatecompare < thing::op_t::comp_le >(a, thing(b)); }
		template <typename T> hyb_hd bool operator>=(hyb_local const thing& a, hyb_local const T& b) { return thing::operatecompare < thing::op_t::comp_ge >(a, thing(b)); }
		template <typename T> hyb_hd bool operator==(hyb_local const thing& a, hyb_local const T& b) { return thing::operatecompare < thing::op_t::comp_eq >(a, thing(b)); }
		template <typename T> hyb_hd bool operator!=(hyb_local const thing& a, hyb_local const T& b) { return thing::operatecompare < thing::op_t::comp_neq >(a, thing(b)); }

		template <typename T> hyb_hd bool operator||(hyb_local const thing& a, hyb_local const T& b) { return a.as<bool>() || thing(b).as<bool>(); }
		template <typename T> hyb_hd bool operator&&(hyb_local const thing& a, hyb_local const T& b) { return a.as<bool>() && thing(b).as<bool>(); }

		template <typename T> hyb_hd thing operator+(hyb_local const T& a, hyb_local const thing& b) { return thing::operateany < thing::op_t::add >(thing(a), b); }
		template <typename T> hyb_hd thing operator-(hyb_local const T& a, hyb_local const thing& b) { return thing::operateany < thing::op_t::sub >(thing(a), b); }
		template <typename T> hyb_hd thing operator*(hyb_local const T& a, hyb_local const thing& b) { return thing::operateany < thing::op_t::mul >(thing(a), b); }
		template <typename T> hyb_hd thing operator/(hyb_local const T& a, hyb_local const thing& b) { return thing::operateany < thing::op_t::div >(thing(a), b); }
		template <typename T> hyb_hd thing operator%(hyb_local const T& a, hyb_local const thing& b) { return thing::operateany < thing::op_t::mod >(thing(a), b); }
		template <typename T> hyb_hd thing operator>>(hyb_local const T& a, hyb_local const thing& b) { return thing::operateany < thing::op_t::rshift >(thing(a), b); }
		template <typename T> hyb_hd thing operator<<(hyb_local const T& a, hyb_local const thing& b) { return thing::operateany < thing::op_t::lshift >(thing(a), b); }
		template <typename T> hyb_hd thing operator&(hyb_local const T& a, hyb_local const thing& b) { return thing::operateany < thing::op_t::bitAnd >(thing(a), b); }
		template <typename T> hyb_hd thing operator|(hyb_local const T& a, hyb_local const thing& b) { return thing::operateany < thing::op_t::bitOr > (thing(a), b); }
		template <typename T> hyb_hd thing operator^(hyb_local const T& a, hyb_local const thing& b) { return thing::operateany < thing::op_t::bitXor >(thing(a), b); }
		template <typename T> hyb_hd bool operator<(hyb_local const  T& a, hyb_local const thing& b) { return thing::operatecompare < thing::op_t::comp_lt >(thing(a), b); }
		template <typename T> hyb_hd bool operator>(hyb_local const  T& a, hyb_local const thing& b) { return thing::operatecompare < thing::op_t::comp_gt >(thing(a), b); }
		template <typename T> hyb_hd bool operator<=(hyb_local const T& a, hyb_local const thing& b) { return thing::operatecompare < thing::op_t::comp_le >(thing(a), b); }
		template <typename T> hyb_hd bool operator>=(hyb_local const T& a, hyb_local const thing& b) { return thing::operatecompare < thing::op_t::comp_ge >(thing(a), b); }
		template <typename T> hyb_hd bool operator==(hyb_local const T& a, hyb_local const thing& b) { return thing::operatecompare < thing::op_t::comp_eq >(thing(a), b); }
		template <typename T> hyb_hd bool operator!=(hyb_local const T& a, hyb_local const thing& b) { return thing::operatecompare < thing::op_t::comp_neq >(thing(a), b); }

		template <typename T> hyb_hd bool operator||(hyb_local const T& a, hyb_local const thing& b) { return thing(a).as<bool>() || b.as<bool>(); }
		template <typename T> hyb_hd bool operator&&(hyb_local const T& a, hyb_local const thing& b) { return thing(a).as<bool>() && b.as<bool>(); }

		hyb_hd thing operator++(hyb_local thing& a)
		{
			switch (a._type)
			{
			case pytype::py_int: 
				++a._int; 
				break;
			case pytype::py_double: 
				a._double += 1.0; 
				break;
			case pytype::py_complex: 
				a._complex.re += 1.0; 
				break;
			default: 
				TRAP(); 
				break;
			}
			return a;
		}

		hyb_hd complex::complex(hyb_local const thing& r, hyb_local const thing& i)
		{
			re = r.as<double>();
			im = i.as<double>();
		}

		#pragma region indexers

		inline hyb_hd bool isnumpyndarray(pytype t)
		{
			return (t & ~(pytype::py_numpyndarray_dimmask |
				pytype::py_numpyndarray_dtypemask)) == pytype::py_numpyndarray_base;
		}

		// How many axes the array has. The marshaller puts it in the low bits of
		// the type tag.
		inline hyb_hd int numpyndarraydim(pytype t)
		{
			return (int)(t & pytype::py_numpyndarray_dimmask);
		}

		// Which dtype its cells hold, from the next eight bits.
		inline hyb_hd npdtype numpyndarraydtype(pytype t)
		{
			return (npdtype)((t & pytype::py_numpyndarray_dtypemask) >>
				(int)(pytype::py_numpyndarray_dtypeshift));
		}

		// A one-axis subscript is only meaningful on a one-axis array. On a 2D
		// array shape[0].stride is the row stride, so out[i] would read the
		// first element of row i where Python hands back the whole row -- wrong
		// rather than refused, which is why the one-axis paths below check this
		// and trap. More than one axis goes through indexn_helper.
		inline hyb_hd bool isnumpyndarray1d(pytype t)
		{
			return isnumpyndarray(t) && (numpyndarraydim(t) == 1);
		}

		// A one-axis array that this scope owns and hands to a kernel as a
		// thing. numpyndarray is a pointer plus a stride and a length, so
		// anything shaped like that can be presented this way -- but something
		// has to own the shape, exactly as a list literal needs storage for its
		// view, and the transcoder declares one of these in the enclosing
		// block.
		//
		// Two ways in, because two constructs are the same thing underneath: a
		// slice of an array, whose cells belong to the array, and a block's
		// shared memory, whose cells are a __shared__ declaration the
		// transcoder emitted. Presenting both as a one-axis numpy array is what
		// lets a[i], len(a) and the whole dtype switch serve them with no new
		// code at all.
		//
		// Directive: block-scoped, like pylist_literal. A thing built from one
		// must not outlive the block its declaration is in.
		struct npview1d
		{
			numpyndarray<1> _view;
			// A view shares its cells, so it has their dtype. Kept beside the
			// view because the dtype lives in a type tag and a numpyndarray has
			// no room for one.
			npdtype _dtype;

			// Cells somebody else declared: shared memory, or anything else
			// whose address, stride and length are already known.
			static hyb_hd npview1d of_storage(hyb_global char* data, int64_t stride,
				int64_t n, npdtype dt)
			{
				npview1d res;
				res._dtype = dt;
				res._view.data = data;
				res._view.shape[0].stride = stride;
				res._view.shape[0].shape = n;
				return res;
			}

			// Python's slice rules, applied here rather than in the generated
			// code so that there is one copy of them: a missing bound means the
			// whole axis, a negative one counts from the end, both are clamped,
			// and an empty result is a length of zero rather than a negative
			// one.
			static hyb_hd npview1d of_slice(thing ar, int64_t lo, bool haslo,
				int64_t hi, bool hashi, int64_t step)
			{
				npview1d res;
				if (!isnumpyndarray1d(ar._type) || (step <= 0))
				{
					// A list or a two-axis array would each need their own view
					// type; there is nothing sensible to return here. A negative
					// step reverses, which a negative stride would express; zero
					// is a ValueError in Python. Neither is asked for yet, and
					// guessing would be a wrong answer.
					TRAP();
					// Where TRAP returns: an empty view.
					return of_storage(nullptr, 0, 0, np_float64);
				}

				hyb_global numpyndarray<1>* base = (hyb_global numpyndarray<1>*)(ar._npbase);
				const int64_t n = base->shape[0].shape;
				const int64_t st = base->shape[0].stride;

				int64_t start = haslo ? lo : 0;
				int64_t stop = hashi ? hi : n;
				if (start < 0) start += n;
				if (stop < 0) stop += n;
				if (start < 0) start = 0;
				if (stop < 0) stop = 0;
				if (start > n) start = n;
				if (stop > n) stop = n;

				res._dtype = numpyndarraydtype(ar._type);
				// Bytes. This used to divide the byte stride by 8, which is
				// exactly the float64 assumption that is gone everywhere else.
				res._view.data = base->data + start * st;
				res._view.shape[0].stride = st * step;
				res._view.shape[0].shape =
					(stop > start) ? ((stop - start + step - 1) / step) : 0;
				return res;
			}

			// hyb_global: under Metal a view lives in device memory, where
			// anything a thing points at has to be.
			hyb_hd thing as_thing() hyb_global
			{
				// The fields are set directly: thing's numpyndarray constructor
				// takes a reference to a pointer-to-const and has never been
				// instantiated, so it is not a path to rely on.
				thing res;
				res._type = (pytype)(pytype::py_numpyndarray_base |
					((int)_dtype << (int)(pytype::py_numpyndarray_dtypeshift)) | 1);
				res._npbase = (hyb_global numpyndarraybase*)(&_view);
				return res;
			}
		};

		// The Metal transcoder reserves this much of a thread's arena for a
		// view (Transcoder::ArenaView).
		static_assert(sizeof(npview1d) == 32, "INCONSISTENT SIZEOF npview1d");

		#pragma region atomics

		// One read-modify-write on one cell, indivisible with respect to every
		// other thread on the device, answering the cell's value from before
		// the add -- which is what CUDA's own atomicAdd answers, and the only
		// way a kernel can claim a slot of its own.
		//
		// Nothing here existed. Without it there is no histogram, no scatter
		// and no reduction that finishes on the device: a block could fold
		// through shared memory, but the per-block results had to go back to
		// the host to be summed.
		//
		// The paths below are driven from HYB_NP_REAL_DTYPES and
		// HYB_NP_INT_DTYPES, the lists np_peek and np_poke are written from, so
		// the Directive up there still holds: a dtype added to those lists
		// arrives here with no edit, and sizeof decides which path it takes
		// rather than a third list naming it.
		//
		// Everything crosses in and out as a double, because a double is what
		// the intrinsic's return annotation can name. The add itself happens in
		// the cell's own type and is exact; it is the *answer* for an int64 cell
		// past 2**53 that comes back rounded.

		// The type CUDA's atomicAdd takes for a cell of this type. Only the
		// 64-bit integers differ from the cell: there is no
		// atomicAdd(long long*), and unsigned long long adds the same bits in
		// two's complement. uint64_t is not unsigned long long on LP64 either,
		// where it is unsigned long -- a width is not a type.
		template <typename cell_t> struct np_atomic_as { typedef cell_t type; };
		#if HYBPY_HAS_LONG_LONG
		template <> struct np_atomic_as<int64_t>  { typedef unsigned long long type; };
		template <> struct np_atomic_as<uint64_t> { typedef unsigned long long type; };
		#endif

		// The host has no atomics and does not need them: a kernel run as
		// ordinary Python is one thread. This is also what lets the file compile
		// host-side at all, since atomicAdd is not declared there and the
		// offline check compiles this header for the host.
		template <typename cell_t>
		hyb_inline hyb_hd double np_atomic_add_host(hyb_global char* cell, double v)
		{
			const cell_t old = *(hyb_global cell_t*)cell;
			*(hyb_global cell_t*)cell = (cell_t)(old + (cell_t)v);
			return (double)old;
		}

		// Which path a cell type takes, decided when the code is generated
		// rather than tested at run time -- a run-time test would have to
		// compile both branches, and atomicAdd(int8_t*) is not there to
		// compile.
		template <typename cell_t, bool wide = (sizeof(cell_t) >= 4)>
		struct np_atomic;

		// 32 bits or wider: CUDA has an overload.
		template <typename cell_t>
		struct np_atomic<cell_t, true>
		{
			static hyb_inline hyb_hd double add(hyb_global char* cell, double v)
			{
			#if HYBPY_ON_DEVICE
				typedef typename np_atomic_as<cell_t>::type atomic_t;
				const atomic_t old =
					hybpy_atomic_add((hyb_global atomic_t*)cell, (atomic_t)(cell_t)v);
				return (double)(cell_t)old;
			#else
				return np_atomic_add_host<cell_t>(cell, v);
			#endif
			}
		};

		// Narrower than a word: CUDA has nothing below 32 bits, so the aligned
		// word that contains the cell is the unit and the loop retries until
		// nobody else changed that word in between. numpy aligns a cell to its
		// own size, so a cell lies inside one word rather than across two --
		// the same assumption *(const int16_t*)cell in np_peek already makes.
		template <typename cell_t>
		struct np_atomic<cell_t, false>
		{
			static hyb_inline hyb_hd double add(hyb_global char* cell, double v)
			{
			#if HYBPY_ON_DEVICE
				const size_t addr = (size_t)cell;
				hyb_global unsigned int* word = (hyb_global unsigned int*)(addr & ~(size_t)3);
				const int shift = (int)((addr & (size_t)3) * 8);
				const unsigned int span =
					(unsigned int)((1u << (8 * sizeof(cell_t))) - 1u) << shift;

				unsigned int old = *word, assumed;
				cell_t was;
				do
				{
					assumed = old;
					// Through cell_t, so that a signed cell sign-extends.
					was = (cell_t)((assumed & span) >> shift);
					const cell_t sum = (cell_t)(was + (cell_t)v);
					const unsigned int next = (assumed & ~span) |
						(((unsigned int)sum << shift) & span);
					old = hybpy_atomic_cas(word, assumed, next);
				} while (assumed != old);
				return (double)was;
			#else
				return np_atomic_add_host<cell_t>(cell, v);
			#endif
			}
		};

		#if !defined(HYBPY_METAL_SINGLE)
		// double is the one cell type whose atomicAdd arrived late: it does not
		// exist before sm_60. The fallback has to be here rather than absent,
		// because hybpython.cuh is one translation unit -- a declaration that
		// does not compile for the target architecture fails every kernel, not
		// only the ones that add atomically. This file has had that exact bug
		// twice, once for INFINITY and once for int32_t.
		template <>
		struct np_atomic<double, true>
		{
			static hyb_inline hyb_hd double add(hyb_global char* cell, double v)
			{
			#if !HYBPY_ON_DEVICE
				return np_atomic_add_host<double>(cell, v);
			#elif HYBPY_HAS_ATOMIC_ADD_F64
				return hybpy_atomic_add((hyb_global double*)cell, v);
			#elif !HYBPY_HAS_ATOMIC64
				raise_error(raised_atomic64);
				return 0.0;
			#else
				// Compare-and-swap on the bit pattern, which is the workaround
				// CUDA's own documentation gives. The comparison that decides
				// whether to retry is an integer one, so a cell holding NaN
				// ends the loop like any other value.
				hyb_global unsigned long long* word = (hyb_global unsigned long long*)cell;
				unsigned long long old = *word, assumed;
				do
				{
					assumed = old;
					const double sum =
						hybpy_longlong_as_double((long long)assumed) + v;
					old = hybpy_atomic_cas(word, assumed,
						(unsigned long long)hybpy_double_as_longlong(sum));
				} while (assumed != old);
				return hybpy_longlong_as_double((long long)old);
			#endif
			}
		};

		#endif

		#if !HYBPY_HAS_ATOMIC64
		// No 64-bit atomics on the target (Metal): the add is refused, with a
		// code, rather than done non-atomically.
		template <>
		struct np_atomic<int64_t, true>
		{
			static hyb_inline hyb_hd double add(hyb_global char* cell, double v)
			{
				raise_error(raised_atomic64);
				return 0.0;
			}
		};
		template <>
		struct np_atomic<uint64_t, true>
		{
			static hyb_inline hyb_hd double add(hyb_global char* cell, double v)
			{
				raise_error(raised_atomic64);
				return 0.0;
			}
		};
		#endif

		// One cell, added to. Both macro lists, one case each.
		hyb_inline hyb_hd double np_atomic_add(hyb_global char* cell, npdtype dt, double v)
		{
			switch (dt)
			{
			#define HYB_NP_ATOMIC_ADD(code, ctype) \
				case code: return np_atomic<ctype>::add(cell, v);
			HYB_NP_REAL_DTYPES(HYB_NP_ATOMIC_ADD)
			HYB_NP_INT_DTYPES(HYB_NP_ATOMIC_ADD)
			#undef HYB_NP_ATOMIC_ADD
			}
			// np_bool lands here, and should: numpy itself refuses += on a bool
			// array, so there is no behaviour to be faithful to.
			TRAP();
			return 0.0;
		}

		// atomic_add(a, i, v) as a kernel writes it -- the array as a thing,
		// and the index and the value as whatever the transcoder typed them.
		//
		// The value is templated and cast here rather than declared double,
		// because the intrinsic call path emits its arguments with no
		// conversion at all: atomic_add(bins, b, counts[j]) hands this a
		// pythonview<thing>, which is what every subscript read is typed as,
		// and a double parameter did not match it. One cast, through the pair
		// cast<U, pythonview<V>> that the commit before this made general.
		//
		// One axis only, checked the way a[i] checks. A one-axis subscript on
		// an array of more axes is wrong rather than refused everywhere else in
		// this file, because shape[0].stride is the row stride, so this traps
		// instead of adding into the first cell of row i.
		template <typename index_t, typename value_t>
		hyb_inline hyb_hd double atomic_add(thing ar, index_t i, value_t v)
		{
			if (!isnumpyndarray1d(ar._type))
			{
				TRAP();
				return 0.0;
			}
			hyb_global numpyndarray<1>* nd = (hyb_global numpyndarray<1>*)(ar._npbase);
			int64_t offset = 0;
			if (!np_byteoffset_of<1, 0>(nd, offset, i))
				return 0.0;
			return np_atomic_add(nd->data + offset,
				numpyndarraydtype(ar._type), cast<double, value_t>::from(v));
		}

		// A prange triangle numbered point by point: row r holds
		// first + growth * r points and has before(r) points ahead of it.
		// @parallel sizes each launch so that rows times the longest row is
		// below 2**31, so every product here fits an int, which is native on
		// every target where 64-bit integers and doubles may not be.
		hyb_inline hyb_hd int triangle_before(int first, int growth, int row)
		{
			// growth * (row - 1) * row is even, so the division is exact.
			return row * first + growth * (row - 1) * row / 2;
		}

		// The row of a point: a float root of the quadratic, then exact
		// integer steps to before(row) <= point < before(row + 1).
		template <typename point_t>
		hyb_inline hyb_hd int triangle_row(int first, int growth, point_t point, int rows)
		{
			const int k = (int)cast<pylong, point_t>::from(point);
			const float twice = 2.0f * (float)first - (float)growth;
			float square = twice * twice + 8.0f * (float)growth * (float)k;
			if (!(square > 0.0f)) square = 0.0f;
			const float root = HYBPY_SQRTF(square);
			// twice <= 0 only when growth >= 2 * first > 0.
			const float estimate = (twice > 0.0f) ? 4.0f * (float)k / (twice + root)
				: (root - twice) / (2.0f * (float)growth);
			int row = (estimate < (float)rows) ? (int)estimate : rows - 1;
			int before = triangle_before(first, growth, row);
			while (before > k) { --row; before -= first + growth * row; }
			int length = first + growth * row;
			while (k - before >= length) { before += length; ++row; length = first + growth * row; }
			return row;
		}

		template <typename point_t>
		hyb_inline hyb_hd int triangle_offset(int first, int growth, point_t point, int row)
		{
			return (int)cast<pylong, point_t>::from(point) - triangle_before(first, growth, row);
		}

		#pragma endregion

		template <typename array_t, typename index_t, typename value_t>
		struct array_index
		{
			hyb_hd static void set(array_t ar, index_t i, value_t v) 
			{
				ar.set_Item(i, v);
			}

			// TODO: other overloads? 
			hyb_hd static void set(hyb_local array_t* ar, index_t i, value_t v)
			{
				ar->set_Item(i, v);
			}

			hyb_hd static value_t get(array_t ar, index_t i)
			{
				return ar.get_Item(i);
			}

			hyb_hd static value_t get(hyb_local array_t* ar, index_t i)
			{
				return ar->get_Item(i);
			}
		};

		template <typename index_t>
		struct array_index<thing, index_t, thing>
		{
			hyb_hd static void set(thing ar, index_t i, thing v)
			{
				// py_list only, deliberately. get() accepts a tuple as well, but
				// assigning into one raises TypeError in Python and a kernel
				// cannot raise, so the write falls through to TRAP below -- which
				// is the nearest thing a kernel has to raising.
				if (ar._type == pytype::py_list)
				{
					pylist l = *(ar._list);
					l.set<index_t, thing>(i, v);
				}
				else if (isnumpyndarray1d(ar._type))
				{
					// No conversion here any more: np_poke takes the thing as it
					// is and converts for the dtype it is writing into. The
					// astype to py_double that used to be on this line was the
					// float64 assumption, and it would have truncated an int64
					// through a double on the way in.
					np_set<1, thing>((hyb_global numpyndarray<1>*)(ar._npbase),
						numpyndarraydtype(ar._type), v, i);
				}
				else
					TRAP();
			}
			hyb_hd static thing get(thing ar, index_t i)
			{
				if ((ar._type == pytype::py_list) ||
					(ar._type == pytype::py_tuple))
				{
					pylist l = *(ar._list);
					return l.get<index_t, thing>(i);
				}
				else if (isnumpyndarray1d(ar._type))
				{
					return np_get<1, thing>((hyb_global numpyndarray<1>*)(ar._npbase),
						numpyndarraydtype(ar._type), i);
				}
				else
					TRAP();
				return thing(0);
			}
		};

		template <typename index_t, typename value_t>
		struct array_index<thing, index_t, value_t>
		{
			hyb_hd static void set(thing ar, index_t i, value_t v)
			{
				// py_list only; see the thing-valued overload above.
				if (ar._type == pytype::py_list)
				{
					pylist l = *(ar._list);
					l.set<index_t, value_t>(i, v);
				}
				else if (isnumpyndarray1d(ar._type))
				{
					np_set<1, value_t>((hyb_global numpyndarray<1>*)(ar._npbase),
						numpyndarraydtype(ar._type), v, i);
				}
				else
					TRAP();
			}
			hyb_hd static value_t get(thing ar, index_t i)
			{
				if ((ar._type == pytype::py_list) ||
					(ar._type == pytype::py_tuple))
				{
					pylist l = *(ar._list);
					return l.get<index_t, value_t>(i);
				}
				else if (isnumpyndarray1d(ar._type))
				{
					return np_get<1, value_t>((hyb_global numpyndarray<1>*)(ar._npbase),
						numpyndarraydtype(ar._type), i);
				}
				else
					TRAP();
				// Unreachable -- TRAP is [[noreturn]] -- but it has to have the
				// right type all the same. It used to say thing(0), and a thing
				// does not convert to a double: every constructor is explicit.
				// Nothing caught it because the transcoder types every subscript
				// read as a thing, so this template was only ever instantiated
				// with value_t = thing. The first typed read would have failed
				// inside the runtime, at NVRTC, in the user's kernel.
				return value_t();
			}
		};

		template <typename array_t, typename index_t, typename value_t>
		struct index_helper 
		{
			hyb_hd static void set(array_t ar, index_t i, value_t v)
			{
				array_index<array_t, index_t, value_t>::set(ar, i, v);
			}

			hyb_hd static pythonview<value_t> get(const array_t ar, index_t i)
			{
				return pythonview<value_t>(array_index<array_t, index_t, value_t>::get(ar, i));
			}

			hyb_hd static void set(pythonview<array_t> ar, pythonview<index_t> i, pythonview<value_t> v)
			{
				array_index<array_t, index_t, value_t>::set(ar.inner, i.inner, v.inner);
			}

			hyb_hd static pythonview<value_t> get(pythonview<array_t> ar, pythonview<index_t> i)
			{
				return pythonview<value_t>(array_index<array_t, index_t, value_t>::get(ar.inner, i.inner));
			}

			hyb_hd static pythonview<value_t> get(array_t ar, pythonview<index_t> i)
			{
				return pythonview<value_t>(array_index<array_t, index_t, value_t>::get(ar, i.inner));
			}

			hyb_hd static pythonview<value_t> get(pythonview<array_t> ar, index_t i)
			{
				return pythonview<value_t>(array_index<array_t, index_t, value_t>::get(ar.inner, i));
			}
		};

		// Subscript over two or more axes, at whatever rank the Python subscript
		// has. One name for every rank: an index2_helper and then an
		// index3_helper is the enumeration this file kept growing, and each new
		// one ran out the moment someone wrote one more axis.
		//
		// Still a separate name from index_helper, which handles one axis and
		// the pythonview wrappers around it. The transcoder picks one or the
		// other from the shape of the subscript, and a single name taking either
		// would turn the wrong number of indices into a template error inside
		// the runtime instead of a refusal at the call site.
		//
		// value_t comes before the indices because the indices are the pack.
		template <typename array_t, typename value_t, typename ... index_t>
		struct indexn_helper
		{
			hyb_hd static void set(array_t ar, value_t v, index_t ... i);
			hyb_hd static value_t get(array_t ar, index_t ... i);
		};

		template <typename value_t, typename ... index_t>
		struct indexn_helper<thing, value_t, index_t ...>
		{
			// As many axes as there are indices, which is also the rank the
			// array has to have: the marshaller puts its rank in the type tag,
			// and a mismatch means the kernel and the caller disagree.
			enum { rank = (int)(sizeof...(index_t)) };

			hyb_hd static void set(thing ar, value_t v, index_t ... i)
			{
				if (!isnumpyndarray(ar._type) || (numpyndarraydim(ar._type) != rank))
				{
					TRAP();
					return;
				}
				np_set<rank, value_t>((hyb_global numpyndarray<rank>*)(ar._npbase),
					numpyndarraydtype(ar._type), v, i...);
			}

			hyb_hd static value_t get(thing ar, index_t ... i)
			{
				if (!isnumpyndarray(ar._type) || (numpyndarraydim(ar._type) != rank))
				{
					TRAP();
					return value_t();
				}
				return np_get<rank, value_t>((hyb_global numpyndarray<rank>*)(ar._npbase),
					numpyndarraydtype(ar._type), i...);
			}
		};

		#pragma region typed arrays

		// An array whose element type the kernel was told: a parameter
		// annotated NDArray[numpy.float32].
		//
		// Without the annotation a cell is read as a thing. np_peek switches
		// on the dtype to build one, every operation on it then switches on
		// its tag, and np_poke switches twice more to put the result back --
		// in the innermost loop of a kernel whose arrays never change type.
		// With it the cell type is a template argument: a read is a load, the
		// value comes out as a double, an int64 or a bool, and the arithmetic
		// around it is the machine's.
		//
		// nparray<cell_t> is a name and nothing else. The variable is still a
		// thing -- which is what the launcher passes, and what every construct
		// other than a subscript goes on seeing -- and the transcoder writes
		// this name where it would have written thing as index_helper's first
		// argument, having read the annotation.
		template <typename cell_t> struct nparray { };

		// A value on its way into a real cell, and into an integer one. The
		// overloads are the types an expression usually has; anything else
		// goes through a thing, which is the path np_poke takes and so
		// converts the same way.
		hyb_inline hyb_hd double np_real_of(double v) { return v; }
		#if !defined(HYBPY_METAL_SINGLE)
		hyb_inline hyb_hd double np_real_of(float v) { return (double)v; }
		#endif
		hyb_inline hyb_hd double np_real_of(pylong v) { return (double)v; }
		hyb_inline hyb_hd double np_real_of(int v) { return (double)v; }
		hyb_inline hyb_hd double np_real_of(bool v) { return v ? 1.0 : 0.0; }
		hyb_inline hyb_hd double np_real_of(thing v) { return np_as_real(v); }
		template <typename value_t>
		hyb_inline hyb_hd double np_real_of(value_t v) { return np_as_real(np_cell<value_t>::store(v)); }

		// numpy truncates toward zero: a[0] = 2.7 leaves 2 in an integer cell.
		hyb_inline hyb_hd int64_t np_integer_of(pylong v) { return v; }
		hyb_inline hyb_hd int64_t np_integer_of(int v) { return (int64_t)v; }
		hyb_inline hyb_hd int64_t np_integer_of(bool v) { return v ? 1 : 0; }
		hyb_inline hyb_hd int64_t np_integer_of(double v) { return (int64_t)v; }
		#if !defined(HYBPY_METAL_SINGLE)
		hyb_inline hyb_hd int64_t np_integer_of(float v) { return (int64_t)v; }
		#endif
		hyb_inline hyb_hd int64_t np_integer_of(thing v) { return np_as_integer(v); }
		template <typename value_t>
		hyb_inline hyb_hd int64_t np_integer_of(value_t v) { return np_as_integer(np_cell<value_t>::store(v)); }

		// One cell of a known type: what it reads as, and how it is written.
		// Written from the same two lists as np_peek and np_poke, so a dtype
		// added there is typed here as well and the three cannot disagree
		// about what a cell holds.
		template <typename cell_t> struct np_typed;

		#define HYB_NP_TYPED_REAL(code, ctype) \
		template <> struct np_typed<ctype> \
		{ \
			typedef double value_t; \
			enum { dtype = code }; \
			static hyb_inline hyb_hd double load(hyb_global const char* cell) \
				{ return (double)(*(hyb_global const ctype*)cell); } \
			template <typename from_t> \
			static hyb_inline hyb_hd void store(hyb_global char* cell, from_t v) \
				{ *(hyb_global ctype*)cell = (ctype)np_real_of(v); } \
		};
		HYB_NP_REAL_DTYPES(HYB_NP_TYPED_REAL)
		#undef HYB_NP_TYPED_REAL

		#define HYB_NP_TYPED_INT(code, ctype) \
		template <> struct np_typed<ctype> \
		{ \
			typedef pylong value_t; \
			enum { dtype = code }; \
			static hyb_inline hyb_hd pylong load(hyb_global const char* cell) \
				{ return (pylong)(*(hyb_global const ctype*)cell); } \
			template <typename from_t> \
			static hyb_inline hyb_hd void store(hyb_global char* cell, from_t v) \
				{ *(hyb_global ctype*)cell = (ctype)np_integer_of(v); } \
		};
		HYB_NP_INT_DTYPES(HYB_NP_TYPED_INT)
		#undef HYB_NP_TYPED_INT

		// numpy's bool_ is one byte holding 0 or 1. Through a thing on the
		// way in, as np_poke does, so that what counts as true is decided in
		// one place.
		template <> struct np_typed<bool>
		{
			typedef bool value_t;
			enum { dtype = np_bool };
			static hyb_inline hyb_hd bool load(hyb_global const char* cell)
				{ return *(hyb_global const unsigned char*)cell != 0; }
			template <typename from_t>
			static hyb_inline hyb_hd void store(hyb_global char* cell, from_t v)
				{ *(hyb_global unsigned char*)cell = np_cell<from_t>::store(v).template as<bool>() ? 1 : 0; }
		};

		// Whether the array is what the annotation said: this dtype, and as
		// many axes as the subscript has indices. One comparison against a
		// constant, of a tag that sits in a register.
		//
		// A kernel's own parameters are checked by the launcher before
		// anything runs, so this is for what the launcher cannot see -- a
		// device function handed an array of another dtype, a parameter
		// rebound in the body. It reports like an index outside its axis: a
		// code in the cell, the access skipped, and TypeError from launch.
		// Compiled without the bounds check nobody reads the cell, and what
		// is left is the trap a value of the wrong type has always been.
		template <typename cell_t, int rank>
		hyb_inline hyb_hd bool np_typed_is(pytype t)
		{
			const int expected = (int)(pytype::py_numpyndarray_base) |
				((int)(np_typed<cell_t>::dtype) << (int)(pytype::py_numpyndarray_dtypeshift)) |
				rank;
			if ((int)t == expected)
				return true;
			#ifndef HYBPYTHON_NO_BOUNDSCHECK
			raise_error(raised_array_type);
			return false;
			#else
			TRAP();
			return false;
			#endif
		}

		template <typename cell_t, typename value_t, typename ... index_t>
		hyb_inline hyb_hd void np_typed_set(thing ar, value_t v, index_t ... i)
		{
			enum { rank = sizeof...(index_t) };
			if (!np_typed_is<cell_t, rank>(ar._type))
				return;
			hyb_global const numpyndarray<rank>* nd = (hyb_global const numpyndarray<rank>*)(ar._npbase);
			int64_t offset = 0;
			if (!np_byteoffset_of<rank, 0>(nd, offset, i...))
				return;
			np_typed<cell_t>::store(nd->data + offset, v);
		}

		template <typename cell_t, typename ... index_t>
		hyb_inline hyb_hd typename np_typed<cell_t>::value_t np_typed_get(thing ar, index_t ... i)
		{
			enum { rank = sizeof...(index_t) };
			typedef typename np_typed<cell_t>::value_t value_t;
			// A zero where there is no cell, as np_get answers.
			if (!np_typed_is<cell_t, rank>(ar._type))
				return value_t(0);
			hyb_global const numpyndarray<rank>* nd = (hyb_global const numpyndarray<rank>*)(ar._npbase);
			int64_t offset = 0;
			if (!np_byteoffset_of<rank, 0>(nd, offset, i...))
				return value_t(0);
			return np_typed<cell_t>::load(nd->data + offset);
		}

		// One axis. get answers the value itself, not a pythonview of it: the
		// view exists so that a thing read from a container can be told from
		// one computed, and a double is a double either way.
		template <typename cell_t, typename index_t, typename value_t>
		struct index_helper<nparray<cell_t>, index_t, value_t>
		{
			hyb_hd static void set(thing ar, index_t i, value_t v)
			{
				np_typed_set<cell_t, value_t, index_t>(ar, v, i);
			}

			hyb_hd static value_t get(thing ar, index_t i)
			{
				return np_typed_get<cell_t, index_t>(ar, i);
			}
		};

		// Two axes or more.
		template <typename cell_t, typename value_t, typename ... index_t>
		struct indexn_helper<nparray<cell_t>, value_t, index_t ...>
		{
			hyb_hd static void set(thing ar, value_t v, index_t ... i)
			{
				np_typed_set<cell_t, value_t, index_t ...>(ar, v, i...);
			}

			hyb_hd static value_t get(thing ar, index_t ... i)
			{
				return np_typed_get<cell_t, index_t ...>(ar, i...);
			}
		};

		#pragma endregion

		template<typename arg_t>
		hyb_inline hyb_hd arg_t ternary(thing test, arg_t a, arg_t b)
		{
			return test.as<bool>() ? a : b;
		}

		#pragma endregion

		#pragma endregion

		#pragma region compare

		template <typename op>
		struct compare_op
		{
			template <typename T, typename U>
			static hyb_inline hyb_hd bool compare(T t, U u) { return op::compare(t, u); }
		};

		namespace compareops
		{
			template <typename T, typename U>
			struct gt
			{
				static hyb_inline hyb_hd bool compare(hyb_local const T& a, hyb_local const U& b)
				{
					return a > b;
				}
			};

			template <typename T, typename U>
			struct gte
			{
				static hyb_inline hyb_hd bool compare(hyb_local const T& a, hyb_local const U& b)
				{
					return a >= b;
				}
			};

			template <typename T, typename U>
			struct lt
			{
				static hyb_inline hyb_hd bool compare(hyb_local const T& a, hyb_local const U& b)
				{
					return a < b;
				}
			};

			template <typename T, typename U>
			struct lte
			{
				static hyb_inline hyb_hd bool compare(hyb_local const T& a, hyb_local const U& b)
				{
					return a <= b;
				}
			};

			template <typename T, typename U>
			struct eq
			{
				static hyb_inline hyb_hd bool compare(hyb_local const T& a, hyb_local const U& b)
				{
					return a == b;
				}
			};

			template <typename T, typename U>
			struct noteq
			{
				static hyb_inline hyb_hd bool compare(hyb_local const T& a, hyb_local const U& b)
				{
					return a != b;
				}
			};
		}

		#pragma endregion

		#pragma region unaryops

		template <typename op>
		struct unary_op
		{
			template <typename T>
			static hyb_inline hyb_hd typename op::result_t eval(T t) { return op::eval(t); }
		};

		namespace unaryops
		{
			// plus is no-op... safe for type checking...
			template <typename T>
			struct minus
			{
				typedef T result_t;
				static hyb_inline hyb_hd T eval(hyb_local const T& a)
				{
					return -a;
				}
			};
			template <typename T>
			struct invert
			{
				typedef T result_t;
				static hyb_inline hyb_hd T eval(hyb_local const T& a)
				{
					return ~a;
				}
			};

			// not yields True or False, hence a boolean
			// https://docs.python.org/3.6/reference/expressions.html#boolean-operations
			template <typename T>
			struct not_op
			{
				typedef bool result_t;
				static hyb_inline hyb_hd bool eval(hyb_local const T& a)
				{
					return !a;
				}
			};
		}

		#pragma endregion

		#pragma region binaryops

		template <typename op>
		struct binary_op
		{
			template <typename T, typename U>
			static hyb_inline hyb_hd typename op::result_t eval(T t, U u) { return op::eval(t, u); }
		}; 

		/*typedef enum _operator {
			Add = 1, Sub = 2, Mult = 3, MatMult = 4, Div = 5, Mod = 6, Pow = 7,
			LShift = 8, RShift = 9, BitOr = 10, BitXor = 11, BitAnd = 12,
			FloorDiv = 13
		} operator_ty; */
		namespace binaryops
		{
			// The four below convert to V explicitly. V is what the transcoder
			// inferred the result to be, and where it could not see an
			// operand's type -- a device function's return_t, which is only
			// known once its body has been read -- it infers a thing. When the
			// operands then turn out to be doubles the sum is a double, and
			// thing's constructors are explicit, so `return a + b` did not
			// compile. It took an array annotated with its dtype to show:
			// before that the other operand was itself a thing, and the sum
			// was one already.
			template <typename T, typename U, typename V>
			struct add
			{
				typedef V result_t;
				static hyb_inline hyb_hd V eval(hyb_local const T& a, hyb_local const U& b)
				{
					return (V)(a + b);
				}
			};

			template <typename T, typename U, typename V>
			struct sub
			{
				typedef V result_t;
				static hyb_inline hyb_hd V eval(hyb_local const T& a, hyb_local const U& b)
				{
					return (V)(a - b);
				}
			};

			template <typename T, typename U, typename V>
			struct mul
			{
				typedef V result_t;
				static hyb_inline hyb_hd V eval(hyb_local const T& a, hyb_local const U& b)
				{
					return (V)(a * b);
				}
			};

			template <typename T, typename U, typename V>
			struct div
			{
				typedef V result_t;
				static hyb_inline hyb_hd V eval(hyb_local const T& a, hyb_local const U& b)
				{
					return (V)(a / b);
				}
			};

			// needed for Python 3 behavior
			template <> hyb_inline hyb_hd double div<int, int, double>::eval(hyb_local const int& a, hyb_local const int& b)
			{
				return (double)a / (double)b;
			}
			template <> hyb_inline hyb_hd double div<int64_t, int, double>::eval(hyb_local const int64_t& a, hyb_local const int& b)
			{
				return (double)a / (double)b;
			}
			template <> hyb_inline hyb_hd double div<int, int64_t, double>::eval(hyb_local const int& a, hyb_local const int64_t& b)
			{
				return (double)a / (double)b;
			}

			// Python's // floors toward negative infinity and its % takes the
			// sign of the divisor. C++'s / truncates toward zero and its %
			// takes the sign of the dividend; the two agree only when the
			// operands have the same sign. -7 // 3 is -3 in Python and -2 in
			// C++, and -7 % 3 is 2 in Python and -1 in C++.
			//
			// The old floordiv said floor<V>(a / b), which is wrong twice over:
			// for integers a / b has already truncated before floor sees it,
			// and floor<V> had no definition outside thing, so it linked to
			// nothing. The old mod said a % b, which does not compile at all
			// for floating point.
			template <typename V, bool integral>
			struct pydivmod;

			template <typename V>
			struct pydivmod<V, true>
			{
				static hyb_inline hyb_hd V div(hyb_local const V& a, hyb_local const V& b)
				{
					V q = a / b;
					if (((a % b) != (V)0) && ((a < (V)0) != (b < (V)0)))
						--q;
					return q;
				}
				static hyb_inline hyb_hd V mod(hyb_local const V& a, hyb_local const V& b)
				{
					V r = a % b;
					if ((r != (V)0) && ((r < (V)0) != (b < (V)0)))
						r += b;
					return r;
				}
			};

			template <typename V>
			struct pydivmod<V, false>
			{
				static hyb_inline hyb_hd V div(hyb_local const V& a, hyb_local const V& b)
				{
					return (V)::floor((double)a / (double)b);
				}
				static hyb_inline hyb_hd V mod(hyb_local const V& a, hyb_local const V& b)
				{
					double r = ::fmod((double)a, (double)b);
					if ((r != 0.0) && ((r < 0.0) != ((double)b < 0.0)))
						r += (double)b;
					return (V)r;
				}
			};

			template <typename T, typename U, typename V>
			struct floordiv
			{
				typedef V result_t;
				static hyb_inline hyb_hd V eval(hyb_local const T& a, hyb_local const U& b)
				{
					return pydivmod<V, is_integral<V>::value>::div((V)a, (V)b);
				}
			};

			template <typename T, typename U, typename V>
			struct mod
			{
				typedef V result_t;
				static hyb_inline hyb_hd V eval(hyb_local const T& a, hyb_local const U& b)
				{
					return pydivmod<V, is_integral<V>::value>::mod((V)a, (V)b);
				}
			};

			// pow was the one binary op declared without a primary -- add,
			// sub, mul, div, floordiv, mod and the shifts all have one -- so
			// a ** b was an incomplete type for every operand combination
			// except (double, double), (float, float) and (thing, thing).
			//
			// Python's ** returns a float whenever the result is not an
			// integer (2 ** -1 is 0.5), which is why the result type V comes
			// from the caller rather than from the operands.
			template <typename T, typename U, typename V>
			struct pow
			{
				typedef V result_t;
				static hyb_inline hyb_hd V eval(hyb_local const T& a, hyb_local const U& b)
				{
					return (V)::pow((double)a, (double)b);
				}
			};

			template <>
			struct pow<double, double, double> {
				typedef double result_t;
				static hyb_inline hyb_hd double eval(hyb_local const double& a, hyb_local const double& b)
				{
					return ::pow(a, b);
				}
			};

			#if !defined(HYBPY_METAL_SINGLE)
			template <>
			struct pow<float, float, float> {
				typedef float result_t;
				static hyb_inline hyb_hd float eval(hyb_local const float& a, hyb_local const float& b)
				{
					return hybpy_powf(a, b);
				}
			};
			#endif

			template <typename T, typename U, typename V>
			struct lshift
			{
				typedef V result_t;
				static hyb_inline hyb_hd V eval(hyb_local const T& a, hyb_local const U& b)
				{
					return a << b;
				}
			};

			template <typename T, typename U, typename V>
			struct rshift
			{
				typedef V result_t;
				static hyb_inline hyb_hd V eval(hyb_local const T& a, hyb_local const U& b)
				{
					return a >> b;
				}
			};

			template <typename T, typename U, typename V>
			struct bitOr {
				typedef V result_t;
				static hyb_inline hyb_hd V eval(hyb_local const T& a, hyb_local const U& b)
				{
					return a | b;
				}
			};

			template <typename T, typename U, typename V>
			struct bitXor {
				typedef V result_t;
				static hyb_inline hyb_hd V eval(hyb_local const T& a, hyb_local const U& b)
				{
					return a ^ b;
				}
			};

			template <typename T, typename U, typename V>
			struct bitAnd
			{
				typedef V result_t;
				static hyb_inline hyb_hd V eval(hyb_local const T& a, hyb_local const U& b)
				{
					return a & b;
				}
			};
		}

		#pragma region operators on thing

		namespace binaryops
		{
			/*
			py_none = 0x0,

			py_int = 0x1,
			py_double = 0x2,
			py_complex = 0x3,

			py_numericmask = 0xF,

			*/
			template <>
			struct pow<thing, thing, thing> {
				// https://docs.python.org/3/reference/expressions.html#the-power-operator
				typedef thing result_t;
				static hyb_inline hyb_hd thing eval(hyb_local const thing& a, hyb_local const thing& b)
				{
					// depends on type -- both ints
					pytype enclosing = (pytype)(a._type > b._type ? a._type : b._type);
					if (enclosing == pytype::py_int)
					{
						thing res;
						if (b._int < 0)
						{
							res._type = pytype::py_double;
							res._double = ::pow(a.as<double>(), b.as<double>());
							return res;
						}
						else
						{
							res._type = pytype::py_int;
							// TODO : use other implem ?
							res._int = (int64_t)::pow(a.as<double>(), b.as<double>());
							return res;
						}
					}
					else if (enclosing == pytype::py_double)
					{
						thing res;
						res._type = pytype::py_double;
						res._double = ::pow(a.as<double>(), b.as<double>());
						return res;
					}
					else if (enclosing == pytype::py_complex)
					{
						// TODO : special case for int-only ? -- precision issues...
						thing res;
						res._type = pytype::py_complex;
						res._complex = exp(b.as<complex>() * log(a.as<complex>()));
						return res;
					}
					else
						TRAP();
					return thing();
				}
			};
		}

		#pragma endregion

		
		#pragma region Math functions on thing

		template<> hyb_inline hyb_hd thing floor(hyb_local const thing& a)
		{
			thing res;
			res._type = a._type;
			switch (a._type)
			{
			case py_int: res._int = a._int; break;
			case py_double: res._double = ::floor(a._double); break;
			default:
				TRAP();
			}
			return res;
		}

		template<> hyb_inline hyb_hd thing fmod(hyb_local const thing& a, hyb_local const thing& b)
		{
			return thing::operateany<thing::op_t::mod>(a, b);
		}

		namespace binaryops
		{
			// // and % on two things, with Python's rules: the typed functors'
			// pydivmod, on integers when both operands are, on doubles
			// otherwise. % had no specialisation at all, so the generic one
			// tried to convert a thing to double and nothing compiled; //
			// went through thing::operateany, whose arithmetic is C's, and
			// truncated -7 // 3 to -2. operateany stays C's: math.fmod is
			// built on it, and math.fmod is meant to be C's fmod.
			static hyb_inline hyb_hd bool both_integral(hyb_local const thing& a, hyb_local const thing& b)
			{
				return ((a._type == py_int) || (a._type == py_bool)) &&
					((b._type == py_int) || (b._type == py_bool));
			}

			template <>
			struct floordiv<thing, thing, thing>
			{
				typedef thing result_t;
				static hyb_inline hyb_hd thing eval(hyb_local const thing& a, hyb_local const thing& b)
				{
					if (both_integral(a, b))
						return thing(pydivmod<pylong, true>::div(a.as<pylong>(), b.as<pylong>()));
					return thing(pydivmod<double, false>::div(a.as<double>(), b.as<double>()));
				}
			};

			template <>
			struct mod<thing, thing, thing>
			{
				typedef thing result_t;
				static hyb_inline hyb_hd thing eval(hyb_local const thing& a, hyb_local const thing& b)
				{
					if (both_integral(a, b))
						return thing(pydivmod<pylong, true>::mod(a.as<pylong>(), b.as<pylong>()));
					return thing(pydivmod<double, false>::mod(a.as<double>(), b.as<double>()));
				}
			};
		}

		#pragma endregion

		#pragma endregion

		#pragma region assignops
		namespace assignops {
			// An augmented operator is its binary operator, evaluated at the
			// result type the transcoder inferred, then converted back to the
			// target's own type. Written once over the binaryops functors
			// rather than as a hand-written `t op= u` per operator, which is
			// what used to be here and was wrong three ways at once.
			//
			// There were six of them where the transcoder names twelve, so
			// a **= b, a <<= b, a >>= b and the three bitwise forms all named
			// functors nobody had written -- the same enumeration this file
			// keeps growing, in its mirror image: a table of names on one side
			// and a shorter list of definitions on the other.
			//
			// Both of the interesting ones it did define were also wrong. %=
			// said `t %= u`, which keeps C++'s sign rule -- the binary form
			// stopped doing that in 74a2e5d, so a % b and a %= b disagreed for
			// negative operands -- and does not compile at all for floating
			// point. //= called binaryops::floordiv as though it were a
			// function, where it is a functor struct, so it never compiled.
			//
			// And the conversion back matters as much as the operator: `t += u`
			// is ill-formed when t is a double and u a thing, which is what any
			// numpy read comes out as. s += out[0] did not compile.
			template <template <typename, typename, typename> class binop,
				typename T, typename U, typename V>
			struct from_binary
			{
				static hyb_inline hyb_hd void eval(hyb_local T& t, hyb_local const U& u)
				{
					t = cast<T, V>::from(binop<T, U, V>::eval(t, u));
				}
			};

			template<typename T, typename U, typename V> using add      = from_binary<binaryops::add,      T, U, V>;
			template<typename T, typename U, typename V> using sub      = from_binary<binaryops::sub,      T, U, V>;
			template<typename T, typename U, typename V> using mul      = from_binary<binaryops::mul,      T, U, V>;
			template<typename T, typename U, typename V> using div      = from_binary<binaryops::div,      T, U, V>;
			template<typename T, typename U, typename V> using mod      = from_binary<binaryops::mod,      T, U, V>;
			template<typename T, typename U, typename V> using pow      = from_binary<binaryops::pow,      T, U, V>;
			template<typename T, typename U, typename V> using lshift   = from_binary<binaryops::lshift,   T, U, V>;
			template<typename T, typename U, typename V> using rshift   = from_binary<binaryops::rshift,   T, U, V>;
			template<typename T, typename U, typename V> using bitOr    = from_binary<binaryops::bitOr,    T, U, V>;
			template<typename T, typename U, typename V> using bitXor   = from_binary<binaryops::bitXor,   T, U, V>;
			template<typename T, typename U, typename V> using bitAnd   = from_binary<binaryops::bitAnd,   T, U, V>;
			template<typename T, typename U, typename V> using floordiv = from_binary<binaryops::floordiv, T, U, V>;
		}

		template <typename op>
		struct assign_op
		{
			template <typename T, typename U>
			static hyb_inline hyb_hd void eval(hyb_local T& t, hyb_local const U& u) { return op::eval(t, u); }
		};
		#pragma endregion

		#pragma	region ternary

		// needed to prevent type conversion issues
		template<typename arg_t>
		hyb_inline hyb_hd arg_t ternary(bool test, arg_t a, arg_t b)
		{
			return test ? a : b ;
		}

		#pragma endregion

		#pragma region print

		template<typename... args>
		struct print_helper {
			static hyb_inline hyb_hd void print(args... a)
			{
				hybpy_printf(a...);
			}
		};


		#pragma endregion

		#pragma region builtin functions


		template<> struct print_helper<double> { static hyb_inline hyb_hd void print(double a) { hybpy_printf("%lf\n", a); } };

		template<typename... args>
		hyb_inline hyb_hd void builtin_print(args... a)
		{
			print_helper<args...>::print(a...);
		}

		// Not __builtin_complex: that name is GCC's, and nvcc's host pass
		// rejects the redeclaration. Nothing under __builtin_ is ours to
		// take.
		hyb_inline hyb_hd complex builtin_complex(double re, double im)
		{
			return complex(re,im);
		}

		// -------------------------------------------------------------------
		// Python builtins, as device code.
		//
		// These are templates on purpose. Writing one overload per argument
		// type is what left cast, pythonview and numpyndarray each with a
		// list that ran out; the conversions here go through cast<>, which is
		// now generic.
		//
		// Directive: a name added here needs three things to work, and the
		// first two are in the transcoder: IsBuiltinFunc must claim it,
		// GetCallSymbolMapping must map it to hybpython::builtin_<name>, and
		// GetFunctionReturnType must give it a return type. Miss the first and
		// the call fails at transcode with UNKNOWN_SYMBOL_TYPE; miss the third
		// and it fails with NOT_IMPLEMENTED.
		// -------------------------------------------------------------------

		// float(x). Return type is double, declared by GetFunctionReturnType.
		template<typename T>
		hyb_inline hyb_hd double builtin_float(T v) { return cast<double, T>::from(v); }

		// int(x) truncates toward zero, as Python's does -- not rint.
		template<typename T>
		hyb_inline hyb_hd pylong builtin_int(T v) { return (pylong)(cast<double, T>::from(v)); }
		hyb_inline hyb_hd pylong builtin_int(pylong v) { return v; }
		hyb_inline hyb_hd pylong builtin_int(int v) { return (pylong)v; }

		// bool(x): anything non-zero is true, as in Python for numbers.
		template<typename T>
		hyb_inline hyb_hd bool builtin_bool(T v) { return cast<double, T>::from(v) != 0.0; }
		hyb_inline hyb_hd bool builtin_bool(bool v) { return v; }

		// abs(x) keeps the argument's type, which is what
		// GetFunctionReturnType returns for it.
		template<typename T>
		hyb_inline hyb_hd T builtin_abs(T v) { return v < (T)0 ? (T)0 - v : v; }
		hyb_inline hyb_hd double builtin_abs(double v) { return ::fabs(v); }
		hyb_inline hyb_hd complex builtin_abs(complex v) { return complex(::sqrt(v.re * v.re + v.im * v.im), 0.0); }
		// abs of a thing goes by its tag, and of a subscript's cell by what the
		// cell holds: the template above builds (T)0, which a pythonview<T>
		// does not convert from, and compares and subtracts things, which go
		// through compare_op and binary_op rather than operators. Python's
		// abs(True) is 1 and abs of a complex is a float.
		hyb_inline hyb_hd thing builtin_abs(thing v)
		{
			switch (v._type)
			{
			case pytype::py_bool: return thing((pylong)v._bool);
			case pytype::py_int: return thing((pylong)(v._int < 0 ? -v._int : v._int));
			case pytype::py_double: return thing((double)::fabs(v._double));
			case pytype::py_complex: return thing((double)::sqrt(v._complex.re * v._complex.re + v._complex.im * v._complex.im));
			default: TRAP(); return v;
			}
		}
		template<typename T>
		hyb_inline hyb_hd T builtin_abs(pythonview<T> v) { return builtin_abs((T)v); }

		// min/max over exactly two arguments. Python's are variadic and also
		// take an iterable; GetFunctionReturnType rejects any other arity
		// rather than pretend.
		template<typename T>
		hyb_inline hyb_hd T builtin_min(T a, T b) { return a < b ? a : b; }
		template<typename T>
		hyb_inline hyb_hd T builtin_max(T a, T b) { return a < b ? b : a; }

		// round(x) is Python's: half to even, which is what rint does under the
		// default rounding mode. Not trunc, and not floor(x + 0.5).
		template<typename T>
		hyb_inline hyb_hd pylong builtin_round(T v) { return (pylong)::rint(cast<double, T>::from(v)); }

		// pow(a, b) -- the two-argument form. The three-argument modular one
		// has no meaning here and GetFunctionReturnType still refuses it.
		template<typename T, typename U>
		hyb_inline hyb_hd double builtin_pow(T a, U b)
		{
			return ::pow(cast<double, T>::from(a), cast<double, U>::from(b));
		}

		// len(x). Only the containers that can reach a kernel: a 1-D numpy
		// array knows its own shape, a list and a tuple their size.
		hyb_inline hyb_hd pylong builtin_len(thing v)
		{
			if (isnumpyndarray(v._type))
				return ((hyb_global numpyndarray<1>*)(v._npbase))->shape[0].shape;
			if ((v._type == pytype::py_list) || (v._type == pytype::py_tuple))
				return v._list->_size;
			TRAP();
			return 0;
		}

		// print(). The generic print_helper forwards straight to printf, which
		// is what makes print("x = %f\n", v) work; these specializations are
		// for the single-argument calls, where Python appends a newline.
		// -------------------------------------------------------------------

		template<> struct print_helper<hyb_literal const char*> { static hyb_inline hyb_hd void print(hyb_literal const char* a) { hybpy_printf("%s\n", a); } };
		template<> struct print_helper<int> { static hyb_inline hyb_hd void print(int a) { hybpy_printf("%d\n", a); } };
		#if HYBPY_HAS_LONG_LONG
		template<> struct print_helper<pylong> { static hyb_inline hyb_hd void print(pylong a) { hybpy_printf("%lld\n", (long long)a); } };
		#endif
		template<> struct print_helper<bool> { static hyb_inline hyb_hd void print(bool a) { hybpy_printf("%s\n", a ? "True" : "False"); } };
		template<> struct print_helper<complex> { static hyb_inline hyb_hd void print(complex a) { hybpy_printf("(%lf%+lfj)\n", a.re, a.im); } };
		template<> struct print_helper<thing> { static hyb_inline hyb_hd void print(thing a) { hybpy_printf("%lf\n", a.as<double>()); } };

		namespace pymath
		{
			// The math module. One device function per mapped name, spelled
			// exactly as Python spells it, so the transcoder's table maps
			// math.<name> to hybpython::pymath::<name> and there is no second
			// spelling to get out of step.
			//
			// Every one takes its argument through cast<double, T>, so an int,
			// a pylong and a thing all reach it with no conversion emitted at
			// the call site -- and a thing is what any numpy read comes out as.
			//
			// What is deliberately absent is refused by name at transcode
			// rather than approximated: factorial, comb and perm (int64 would
			// silently overflow where Python's integers do not), fsum, prod and
			// dist (they need a sequence), frexp and modf (they return a
			// tuple). A kernel that quietly disagrees with Python is worse than
			// one that refuses.
			//
			// Directive: these do not raise. math.sqrt(-1) is a ValueError in
			// Python and a NaN here; math.log(0) is a ValueError and -inf.
			// A kernel has no exceptions -- see TRAP() -- and do not "fix" this
			// by trapping, which would cost a branch on every call and take the
			// whole CUDA context down on the first bad argument.
			// -------------------------------------------------------------

			// The one-argument real functions. A macro rather than thirty
			// copies of the same line: the list below is the math module's own
			// surface, and the body is the same body every time.
			#define HYB_PYMATH_D1(name, impl) \
				template<typename T> \
				hyb_inline hyb_hd double name (T x) { return impl (cast<double, T>::from(x)); }

			HYB_PYMATH_D1(sqrt,   ::sqrt)
			HYB_PYMATH_D1(exp,    ::exp)
			HYB_PYMATH_D1(expm1,  ::expm1)
			HYB_PYMATH_D1(log1p,  ::log1p)
			HYB_PYMATH_D1(log2,   ::log2)
			HYB_PYMATH_D1(log10,  ::log10)
			HYB_PYMATH_D1(fabs,   ::fabs)
			HYB_PYMATH_D1(sin,    ::sin)
			HYB_PYMATH_D1(cos,    ::cos)
			HYB_PYMATH_D1(tan,    ::tan)
			HYB_PYMATH_D1(asin,   ::asin)
			HYB_PYMATH_D1(acos,   ::acos)
			HYB_PYMATH_D1(atan,   ::atan)
			HYB_PYMATH_D1(sinh,   ::sinh)
			HYB_PYMATH_D1(cosh,   ::cosh)
			HYB_PYMATH_D1(tanh,   ::tanh)
			HYB_PYMATH_D1(asinh,  ::asinh)
			HYB_PYMATH_D1(acosh,  ::acosh)
			HYB_PYMATH_D1(atanh,  ::atanh)
			HYB_PYMATH_D1(erf,    ::erf)
			HYB_PYMATH_D1(erfc,   ::erfc)
			HYB_PYMATH_D1(lgamma, ::lgamma)
			// Python calls the gamma function gamma; C calls it tgamma. This is
			// the only name where the two disagree, and the Python spelling is
			// the one that has to win -- the transcoder derives the C++ name
			// from the Python one.
			HYB_PYMATH_D1(gamma,  ::tgamma)

			#undef HYB_PYMATH_D1

			// The two-argument real functions.
			#define HYB_PYMATH_D2(name, impl) \
				template<typename T, typename U> \
				hyb_inline hyb_hd double name (T x, U y) \
				{ return impl (cast<double, T>::from(x), cast<double, U>::from(y)); }

			HYB_PYMATH_D2(atan2,     ::atan2)
			HYB_PYMATH_D2(copysign,  ::copysign)
			// math.fmod is C's fmod and keeps the dividend's sign, which is
			// NOT what the % operator does -- binaryops::mod takes the
			// divisor's, the way Python's % does. Both are right; they are
			// different functions. Do not unify them.
			HYB_PYMATH_D2(fmod,      ::fmod)
			HYB_PYMATH_D2(remainder, ::remainder)
			HYB_PYMATH_D2(pow,       ::pow)
			// math.hypot takes any number of arguments from 3.8 on. Two is what
			// is mapped; the transcoder refuses more by name.
			HYB_PYMATH_D2(hypot,     ::hypot)

			#undef HYB_PYMATH_D2

			// math.log(x), and math.log(x, base) as the quotient of two logs,
			// which is what CPython does for the two-argument form.
			template<typename T>
			hyb_inline hyb_hd double log (T x) { return ::log(cast<double, T>::from(x)); }
			template<typename T, typename U>
			hyb_inline hyb_hd double log (T x, U base)
			{
				return ::log(cast<double, T>::from(x)) / ::log(cast<double, U>::from(base));
			}

			// The exponent of math.ldexp is an integer, not a double.
			template<typename T, typename U>
			hyb_inline hyb_hd double ldexp (T x, U i)
			{
				return ::ldexp(cast<double, T>::from(x), (int)(cast<pylong, U>::from(i)));
			}

			template<typename T>
			hyb_inline hyb_hd double degrees (T x) { return cast<double, T>::from(x) * hybpy_f64(0x404CA5DC1A63C1F8, (180.0 / 3.141592653589793)); }
			template<typename T>
			hyb_inline hyb_hd double radians (T x) { return cast<double, T>::from(x) * hybpy_f64(0x3F91DF46A2529D39, (3.141592653589793 / 180.0)); }

			// floor, ceil and trunc return an int in Python 3, not a float.
			// This is the whole reason they are not in the D1 list.
			template<typename T>
			hyb_inline hyb_hd pylong floor (T x) { return (pylong)::floor(cast<double, T>::from(x)); }
			template<typename T>
			hyb_inline hyb_hd pylong ceil (T x) { return (pylong)::ceil(cast<double, T>::from(x)); }
			template<typename T>
			hyb_inline hyb_hd pylong trunc (T x) { return (pylong)::trunc(cast<double, T>::from(x)); }

			// math.isqrt is exact for every integer, so it cannot just be a
			// cast of ::sqrt -- a double has 53 bits of mantissa and an int64
			// has 63, which makes the cast one off for large arguments. Correct
			// the seed instead of trusting it.
			template<typename T>
			hyb_inline hyb_hd pylong isqrt (T n)
			{
				const pylong v = cast<pylong, T>::from(n);
				// Python raises ValueError for a negative argument. A kernel
				// traps, which is what `raise` compiles to.
				if (v < 0) { TRAP(); return 0; }
				pylong r = (pylong)::sqrt((double)v);
				while ((r > 0) && (r > v / r)) --r;
				while ((r + 1) <= v / (r + 1)) ++r;
				return r;
			}

			// math.gcd works on absolute values, so gcd(-4, 6) is 2.
			template<typename T, typename U>
			hyb_inline hyb_hd pylong gcd (T a, U b)
			{
				pylong x = cast<pylong, T>::from(a);
				pylong y = cast<pylong, U>::from(b);
				if (x < 0) x = -x;
				if (y < 0) y = -y;
				while (y != 0) { const pylong t = x % y; x = y; y = t; }
				return x;
			}

			// The constants live here and not in the transcoder's table, so the
			// digits have one home. pi, e and tau are the doubles CPython uses.
			hyb_inline hyb_hd double pi()  { return hybpy_f64(0x400921FB54442D18, 3.141592653589793); }
			hyb_inline hyb_hd double e()   { return hybpy_f64(0x4005BF0A8B145769, 2.718281828459045); }
			hyb_inline hyb_hd double tau() { return hybpy_f64(0x401921FB54442D18, 6.283185307179586); }

			// The IEEE 754 binary64 bit patterns, written out.
			//
			// INFINITY and NAN are <math.h> macros and NVRTC does not declare
			// them -- which took every kernel in the matrix down, not just the
			// ones that mention math.inf, because this header is one
			// translation unit. __longlong_as_double would do it on the device
			// but is device-only, and the same file is compiled for the host by
			// the offline nvcc check. 1.0/0.0 is a diagnostic in a constant
			// expression. A union is the one spelling that works everywhere it
			// has long long; Metal has neither, and builds its double from bits.
			#if HYBPY_HAS_LONG_LONG
			hyb_inline hyb_hd double inf()
			{
				union { unsigned long long bits; double value; } u;
				u.bits = 0x7ff0000000000000ULL;
				return u.value;
			}
			hyb_inline hyb_hd double nan()
			{
				union { unsigned long long bits; double value; } u;
				u.bits = 0x7ff8000000000000ULL;   // quiet NaN
				return u.value;
			}
			#elif defined(HYBPY_METAL_SINGLE)
			hyb_inline hyb_hd double inf() { return as_type<float>(0x7F800000U); }
			hyb_inline hyb_hd double nan() { return as_type<float>(0x7FC00000U); }
			#else
			hyb_inline hyb_hd double inf() { return hybpy_f64(0x7FF0000000000000, 0); }
			hyb_inline hyb_hd double nan() { return hybpy_f64(0x7FF8000000000000, 0); }
			#endif

			// Spelled out from IEEE 754 rather than called from libm. NVRTC
			// compiles this header without <math.h>, so whether isnan and
			// friends are declared depends on which builtin header it pulled
			// in -- and these three definitions are exact, so there is nothing
			// to gain by asking. A NaN is the only value not equal to itself,
			// and an infinity is the only one that compares equal to inf().
			template<typename T>
			hyb_inline hyb_hd bool isnan (T x)
			{
				const double d = cast<double, T>::from(x);
				return !(d == d);
			}
			template<typename T>
			hyb_inline hyb_hd bool isinf (T x)
			{
				const double d = cast<double, T>::from(x);
				return (d == inf()) || (d == -inf());
			}
			template<typename T>
			hyb_inline hyb_hd bool isfinite (T x)
			{
				const double d = cast<double, T>::from(x);
				return (d == d) && (d != inf()) && (d != -inf());
			}

			// math.isclose with its documented defaults, rel_tol 1e-09 and
			// abs_tol 0.0. The first test is what makes two equal infinities
			// close and the second is what keeps an infinity away from
			// everything else; a NaN fails all three, as it must.
			template<typename T, typename U>
			hyb_inline hyb_hd bool isclose (T a, U b)
			{
				const double x = cast<double, T>::from(a);
				const double y = cast<double, U>::from(b);
				if (x == y) return true;
				if (isinf(x) || isinf(y)) return false;
				const double ax = ::fabs(x);
				const double ay = ::fabs(y);
				const double tol = hybpy_f64(0x3E112E0BE826D695, 1e-09) * (ax > ay ? ax : ay);
				return ::fabs(x - y) <= tol;
			}
		}

		#pragma endregion

		#pragma region function pointers and lambdas

		template<int paramcount> struct functortype { };
		template<> struct functortype<0> { typedef thing(func_t)(); };
		template<> struct functortype<1> { typedef thing(func_t)(thing); };
		template<> struct functortype<2> { typedef thing(func_t)(thing, thing); };
		template<> struct functortype<3> { typedef thing(func_t)(thing, thing, thing); };
		template<> struct functortype<4> { typedef thing(func_t)(thing, thing, thing, thing); };
		template<> struct functortype<5> { typedef thing(func_t)(thing, thing, thing, thing, thing); };

		// TODO : think on how to circumvent the redundancy of hasreturn
		template<bool hasreturn, typename return_t, typename... args_t>
		struct thingified_func;

		template<typename... args_t>
		struct thingified_func<false, void, args_t...>
		{
			typedef void(*func_t)(args_t...);

			/// things_t should be thing for each entry
			template<void(*funcptr)(args_t...), typename... things_t>
			static hyb_hd thing call(things_t... things)
			{
				funcptr(things.template as<args_t>()...);
				thing res;
				res._type = pytype::py_none;
				return res;
			}

			template<void(*funcptr)(args_t...), typename... things_t>
			static hyb_hd thing capturecall(hyb_local const thing& __closure__, things_t... things)
			{
				funcptr(__closure__, things.template as<args_t>()...);
				thing res;
				res._type = pytype::py_none;
				return res;
			}
		};

		template<typename return_t, typename... args_t>
		struct thingified_func<true, return_t, args_t...>
		{
			// static_assert(std::is_same<return_t, void>::value == false, "GENERATOR ERROR : cannot use this template with void return type");
			typedef void(*func_t)(args_t...);

			/// things_t should be thing for each entry
			template<return_t(*funcptr)(args_t...), typename... things_t>
			static hyb_hd thing call(things_t... things)
			{
				return cast<thing, return_t>::from(funcptr(things.template as<args_t>()...));
			}

			/// things_t should be thing for each entry
			template<return_t(*funcptr)(args_t...), typename... things_t>
			static hyb_hd thing capturecall(things_t... things)
			{
				return cast<thing, return_t>::from(funcptr(things.template as<args_t>()...));
			}
		};

		template<typename... args_t>
		hyb_hd thing thing::operator()(args_t... args)
		{
			#if !HYBPY_HAS_FUNCTION_POINTERS
			// Metal has none; the transcoder refuses the lambdas that would
			// get here.
			TRAP();
			return thing();
			#else
			switch (_type)
			{
			case pytype::py_lambda:
				{
					thing capture;
					capture._type = py_tuple;
					capture._list = _lambda.capture;
					return ((typename functortype<1+sizeof...(args_t)>::func_t*)(_lambda.ptr))(capture, cast<thing, args_t>::from(args)...);
				}
			case pytype::py_funcptr:
				return ((typename functortype<sizeof...(args_t)>::func_t*)(_func.ptr))(cast<thing,args_t>::from(args)...);
			default:
				TRAP();
			}
			return thing();
			#endif
		}

		#pragma endregion
	} // namespace python
} // namespace hybridizer

// short naming
#define hybpython hybridizer::python


namespace hybridizer {
	namespace python {
		// Anything a subscript read hands back, cast to anything, by
		// unwrapping the view and asking cast<U, V> -- where the knowledge of
		// how V converts already lives.
		//
		// This was cast<T, pythonview<T>>, the same-type case alone, so
		// int(a[i]) asked for cast<double, pythonview<thing>>, fell through to
		// the generic (U)v and did not compile: "no suitable conversion
		// function from pythonview<thing>". A subscript read is typed
		// pythonview<thing> whenever the element type is dynamic, which is
		// every numpy array, so that was int(), float() and bool() of any
		// array element -- and int(a[i]) is what a float index's refusal tells
		// the user to write.
		//
		// Directive: this now matches cast<pythonview<X>, pythonview<X>> just
		// as well as cast<T, T> does, and neither is more specialized, so that
		// one pair is ambiguous. Nothing instantiates it -- the transcoder
		// never names pythonview as a cast target, only as what
		// index_helper::get returns -- and if something ever does, the fix is
		// cast<pythonview<V>, pythonview<V>>, which is more specialized than
		// both.
		template <typename U, typename V>
		struct cast<U, pythonview<V>>
		{
			static hyb_hd U from(pythonview<V> pv) {
				return cast<U, V>::from(pv.operator V());
			}
		};
	}
}

template<> hyb_hd pythonview<int> hybtrap<int>()
{
	#if HYBPY_ON_DEVICE
	hybpy_trap();
	return pythonview<int>(0);
#else
	throw 1;
	#endif
}

template<> hyb_hd pythonview<hybpython::pylong> hybtrap<hybpython::pylong>()
{
#if HYBPY_ON_DEVICE
	hybpy_trap();
	return pythonview<hybpython::pylong>(0L);
#else
	throw 1;
#endif
}


template<> hyb_hd pythonview<hybpython::pyulong> hybtrap<hybpython::pyulong>()
{
#if HYBPY_ON_DEVICE
	hybpy_trap();
	return pythonview<hybpython::pyulong>(0UL);
#else
	throw 1;
#endif
}

template<> hyb_hd pythonview<double> hybtrap<double>()
{
	#if HYBPY_ON_DEVICE
	hybpy_trap();
	return pythonview<double>(0.0);
	#else
	throw 1;
	#endif
}


template<> struct hybpython::print_helper<pythonview<double>> { static hyb_inline hyb_hd void print(pythonview<double> a) { hybpy_printf("%lf\n", (double)a); } };