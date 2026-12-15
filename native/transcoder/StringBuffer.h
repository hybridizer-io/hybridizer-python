// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT

// stringbuffer: generated code being put together, as long as it has to be.
//
// It used to be a fixed array (in KernelWriter.cpp), and the Transcoder
// formatted each statement and expression into a char[1024] of its own. A
// line longer than that was cut short without a word -- a 2D stencil's store
// lost its closing parentheses and the target compiler was the first to
// complain -- and the places that appended at an offset wrote past the end
// once the offset passed it. The text now grows to whatever it is asked to
// hold.

#pragma once

#include <cstdio>
#include <stdexcept>
#include <string>

struct stringbuffer
{
	// Text, appended as it is. A lone string is not a format: generated CUDA
	// and a user's own string literal can both contain a per cent sign, and
	// snprintf would read it as a conversion. The "%s" is what makes that
	// impossible rather than merely unlikely.
	void write(const char* text)
	{
		_text += text;
	}

	// A format and at least one thing to format, appended. The first
	// parameter is mandatory on purpose: it means printf(x) does not compile,
	// so a runtime string can never arrive here as a format. gcc 11 cannot
	// prove that of a variadic template on its own and refuses the definition
	// outright under Ubuntu 22.04's -Werror=format-security, which is how this
	// was found -- the build failed there while gcc 13 on 24.04 accepted it,
	// because newer gcc defers the diagnostic to instantiation and every call
	// site passes a literal.
	//
	// Directive: keep the first parameter mandatory. It is the whole guarantee.
	template <typename first, typename... rest>
	void printf(const char* format, first parameter, rest... parameters)
	{
		const int length = ::snprintf(nullptr, 0, format, parameter, parameters...);
		if (length < 0)
			throw std::runtime_error("stringbuffer: a format snprintf refuses");
		const size_t start = _text.size();
		// One more for the terminator snprintf writes, then dropped: a
		// std::string owns the byte after its last character, but writing it
		// through data() is only defined for the terminator itself.
		_text.resize(start + (size_t)length + 1);
		::snprintf(&_text[start], (size_t)length + 1, format, parameter, parameters...);
		_text.resize(start + (size_t)length);
	}

	// The same, in place of what the buffer holds.
	template <typename first, typename... rest>
	void format(const char* format, first parameter, rest... parameters)
	{
		_text.clear();
		printf(format, parameter, parameters...);
	}

	void assign(const char* text)
	{
		_text = text;
	}

	// Back to a given length: what was appended after it is dropped.
	void truncate(size_t length)
	{
		if (length < _text.size())
			_text.resize(length);
	}

	size_t size() const { return _text.size(); }
	const char* c_str() const { return _text.c_str(); }

private:
	std::string _text;
};
