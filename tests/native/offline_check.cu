// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
// Compiles hybpython.cuh the way the offline path does -- nvcc, host and
// device together, with <cstdint> available -- rather than the way NVRTC does.
//
// The two paths are not interchangeable. NVRTC has no file system, so the
// header spells out the fixed-width types and cannot reach <math.h>'s macros;
// nvcc has both. A change that suits one has twice now broken the other:
// INFINITY and NAN are declared for nvcc and not for NVRTC, and __longlong_as_double
// is a device-only intrinsic that the host half of this file would reject.
//
// So this exists to keep the offline build -- any project that compiles the
// same header with nvcc -- working while the JIT path changes.
// It instantiates the templates the generated kernels actually reach, because
// a template nobody instantiates is a template nobody has compiled.
//
// Driven by tests/verify.py, stage 2. It is not launched; main returns 0.

#include <hybpython.cuh>

__global__ void touch(hybpython::thing *out, hybpython::thing a, hybpython::thing x, int i)
{
    // index_helper, both the plain and the pythonview-returning overloads
    hybpython::index_helper<hybpython::thing, int, hybpython::thing>::set(
        *out, i,
        hybpython::binary_op<hybpython::binaryops::add<hybpython::thing, hybpython::thing, hybpython::thing>>::eval<>(
            a, hybpython::index_helper<hybpython::thing, int, hybpython::thing>::get(x, i)));

    // conststr + get_attribute, which is what mandelbrot's z.real needs
    hybpython::complex z(1.0, 2.0);
    double re = z.get_attribute<double>("real");
    double im = z.get_attribute<double>("imag");

    // the pythonview primary and its specializations
    pythonview<double> pd(re + im);
    pythonview<int> pi(i);
    pythonview<hybpython::pylong> pl((hybpython::pylong)i);
    pythonview<hybpython::pyulong> pu((hybpython::pyulong)i);
    pythonview<hybpython::thing> pt(a);

    if ((double)pd + (double)(int)pi + (double)(hybpython::pylong)pl
        + (double)(hybpython::pyulong)pu == 123456789.0)
        *out = (hybpython::thing)pt;
}

// Every dtype a kernel can hold, so that np_peek and np_poke are instantiated
// rather than merely declared -- the switch over npdtype is the one place the
// element type appears, and nvcc has to accept all of it.
__global__ void touch_dtypes(hybpython::thing ar, int i, double v)
{
    hybpython::index_helper<hybpython::thing, int, double>::set(ar, i, v);
    double back = hybpython::index_helper<hybpython::thing, int, double>::get(ar, i);
    hybpython::index_helper<hybpython::thing, int, hybpython::thing>::set(
        ar, i, hybpython::thing(back));

    // two and three axes, through the variadic fold
    hybpython::indexn_helper<hybpython::thing, double, int, int>::set(ar, v, i, i);
    hybpython::indexn_helper<hybpython::thing, double, int, int, int>::set(ar, v, i, i, i);
}

// The math module's device functions, which NVRTC compiles for every kernel
// that calls one. A handful is enough to reach each shape: one argument, two,
// the integer results and the predicates.
__global__ void touch_pymath(double *out, double x, hybpython::pylong n)
{
    out[0] = hybpython::pymath::sqrt<double>(x);
    out[1] = hybpython::pymath::atan2<double, double>(x, x);
    out[2] = (double)hybpython::pymath::floor<double>(x);
    out[3] = (double)hybpython::pymath::isqrt<hybpython::pylong>(n);
    out[4] = (double)hybpython::pymath::gcd<hybpython::pylong, hybpython::pylong>(n, n);
    out[5] = hybpython::pymath::isnan<double>(x) ? 1.0 : 0.0;
    out[6] = hybpython::pymath::isclose<double, double>(x, x) ? 1.0 : 0.0;
    out[7] = hybpython::pymath::pi() + hybpython::pymath::inf() + hybpython::pymath::nan();
    out[8] = hybpython::pymath::log<double, double>(x, x);
}

// Every atomic path, instantiated. np_atomic is selected by sizeof, so the
// native overloads and the compare-and-swap on a sub-word cell are different
// code and only an instantiation of each proves both compile -- host side as
// well, where there are no atomics at all and the add is an ordinary
// read-modify-write.
__global__ void touch_atomics(hybpython::thing ar, int i, double v)
{
    double old = hybpython::atomic_add<int, double>(ar, i, v);
    old += hybpython::atomic_add<hybpython::pylong, double>(ar, (hybpython::pylong)i, v);
    old += hybpython::atomic_add<hybpython::thing, double>(
        ar, hybpython::thing((hybpython::pylong)i), v);
    // The value as a subscript read hands it over, which is what a kernel
    // writing atomic_add(a, i, b[j]) actually passes.
    old += hybpython::atomic_add<int, pythonview<hybpython::thing> >(
        ar, i, pythonview<hybpython::thing>(hybpython::thing(v)));
    if (old == 123456789.0)
        hybpython::index_helper<hybpython::thing, int, double>::set(ar, i, old);
}

// And the per-cell dispatch on its own, one call per cell type, because
// np_atomic_add's switch is only compiled once but each case instantiates a
// different template.
__host__ __device__ double touch_atomic_cells(char *cell, double v)
{
    double s = 0.0;
    s += hybpython::np_atomic<double>::add(cell, v);
    s += hybpython::np_atomic<float>::add(cell, v);
    s += hybpython::np_atomic<int64_t>::add(cell, v);
    s += hybpython::np_atomic<uint64_t>::add(cell, v);
    s += hybpython::np_atomic<int32_t>::add(cell, v);
    s += hybpython::np_atomic<uint32_t>::add(cell, v);
    s += hybpython::np_atomic<int16_t>::add(cell, v);
    s += hybpython::np_atomic<uint16_t>::add(cell, v);
    s += hybpython::np_atomic<int8_t>::add(cell, v);
    s += hybpython::np_atomic<uint8_t>::add(cell, v);
    return s;
}

// The point-to-row mapping of a 2D prange triangle, with the point as the
// grid-stride index (a pylong) and as an int: host and device, because it is
// float and int arithmetic whose overloads differ between the two.
__host__ __device__ int touch_triangle(int first, int growth, int rows, hybpython::pylong point)
{
    int row = hybpython::triangle_row<hybpython::pylong>(first, growth, point, rows);
    row += hybpython::triangle_row<int>(first, growth, (int)point, rows);
    return row + hybpython::triangle_offset<hybpython::pylong>(first, growth, point, row);
}

int main() { return 0; }
