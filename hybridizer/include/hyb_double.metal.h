// (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
//
// hyb_double: IEEE-754 binary64 emulated on 64-bit integers, for Apple GPUs,
// which have no double. The Metal prelude (hybpython.metal.h) defines double
// to it. Taken from the region "fp64 emulation" of Hybridizer's own Metal
// header, with two changes: it is trivially copyable (no copy constructor
// per address space, which a member function's `this` could not bind to),
// and fmod, copysign, rint, ldexp and log2 are added.
//
// Its algorithms come from two libraries, whose notices are in NOTICE at the
// root of the repository and must travel with this file:
// - Berkeley SoftFloat 3 (BSD-3-Clause, The Regents of the University of
//   California): add, sub, mul, sqrt, the rounding and packing helpers;
// - fdlibm (Sun Microsystems), through FreeBSD msun: exp, log, fmod, the
//   trigonometric and hyperbolic functions, expm1, erf and erfc.
#pragma once
#include <metal_stdlib>
using namespace metal;
#pragma region fp64 emulation
// ================================================================
//  hyb_double: IEEE-754 double precision in software, for Apple
//  GPUs, which have no fp64 unit but 64-bit integers. +, -, *, /,
//  sqrt, the conversions, floor, ceil, trunc and round are correctly
//  rounded (to nearest, ties to even), with subnormals, infinities
//  and NaNs; exp, log, sin, cos, tan, asin, acos, atan, atan2 are
//  fdlibm's (within 1 ulp), as are expm1, erf and erfc, sinh, cosh
//  and tanh too (within 2);
//  pow goes through exp and log.
// ================================================================

// ---- IEEE-754 binary64 on 64-bit integers, correctly rounded (round to nearest, ties to even) ---------------
// The algorithms of Berkeley SoftFloat 3 (add, sub, mul, sqrt), a long division, and fdlibm's exp and log on top.
// Subnormals are kept, NaNs are quiet and propagate, overflow gives infinities.

#define HYBD_SIGN(u)  ((uint)((u) >> 63))
#define HYBD_EXP(u)   ((int)(((u) >> 52) & 0x7FF))
#define HYBD_FRAC(u)  ((u) & 0x000FFFFFFFFFFFFFUL)
#define HYBD_PACK(s, e, sig) ((((ulong)(s)) << 63) + (((ulong)(e)) << 52) + (sig))
#define HYBD_DEFAULT_NAN 0x7FF8000000000000UL

static inline int hybd_clz64(ulong x) {
    uint hi = uint(x >> 32), lo = uint(x);
    return hi != 0u ? (int)clz(hi) : 32 + (int)clz(lo);
}

static inline bool hybd_isnan(ulong u) { return (u & 0x7FFFFFFFFFFFFFFFUL) > 0x7FF0000000000000UL; }

// the bits shifted out are ORed into the lowest bit (sticky)
static inline ulong hybd_shift_right_jam(ulong a, uint dist) {
    if (dist == 0u) return a;
    if (dist < 64u) return (a >> dist) | ((a << (64u - dist)) != 0UL ? 1UL : 0UL);
    return a != 0UL ? 1UL : 0UL;
}

// the quiet NaN of the first NaN operand
static inline ulong hybd_propagate_nan(ulong a, ulong b) {
    return (hybd_isnan(a) ? a : b) | 0x0008000000000000UL;
}

// value = sig * 2^(exp - 1084), exp being the biased exponent minus one and sig having its leading 1 at bit 62 (or
// lower for a subnormal result): rounded at bit 10, the bits under it sticky
static inline ulong hybd_round_pack(uint sign, int exp, ulong sig) {
    uint roundBits = uint(sig & 0x3FFUL);
    if ((uint)exp >= 0x7FDu) {
        if (exp < 0) {
            sig = hybd_shift_right_jam(sig, (uint)(-exp));
            exp = 0;
            roundBits = uint(sig & 0x3FFUL);
        } else if (exp > 0x7FD || sig + 0x200UL >= 0x8000000000000000UL) {
            return HYBD_PACK(sign, 0x7FF, 0UL);
        }
    }
    sig = (sig + 0x200UL) >> 10;
    if (roundBits == 0x200u) sig &= ~1UL;
    if (sig == 0UL) exp = 0;
    return HYBD_PACK(sign, exp, sig);
}

// as hybd_round_pack, sig normalized first
static inline ulong hybd_norm_round_pack(uint sign, int exp, ulong sig) {
    int shift = hybd_clz64(sig) - 1;
    exp -= shift;
    if (10 <= shift && (uint)exp < 0x7FDu)
        return HYBD_PACK(sign, sig != 0UL ? exp : 0, sig << (shift - 10));
    return hybd_round_pack(sign, exp, sig << shift);
}

// a subnormal fraction as a normalized one (leading 1 at bit 52) and its exponent
static inline ulong hybd_norm_subnormal(ulong frac, thread int& exp) {
    int shift = hybd_clz64(frac) - 11;
    exp = 1 - shift;
    return frac << shift;
}

static inline ulong hybd_add_mags(ulong a, ulong b, uint signZ) {
    int expA = HYBD_EXP(a), expB = HYBD_EXP(b);
    ulong sigA = HYBD_FRAC(a), sigB = HYBD_FRAC(b);
    int expDiff = expA - expB;
    if (expDiff == 0) {
        if (expA == 0) return (a & 0x7FFFFFFFFFFFFFFFUL) + sigB + ((ulong)signZ << 63);
        if (expA == 0x7FF) return (sigA | sigB) != 0UL ? hybd_propagate_nan(a, b) : a;
        return hybd_round_pack(signZ, expA, (0x0020000000000000UL + sigA + sigB) << 9);
    }
    int expZ;
    sigA <<= 9;
    sigB <<= 9;
    if (expDiff < 0) {
        if (expB == 0x7FF) return sigB != 0UL ? hybd_propagate_nan(a, b) : HYBD_PACK(signZ, 0x7FF, 0UL);
        expZ = expB;
        sigA = expA != 0 ? sigA + 0x2000000000000000UL : sigA << 1;
        sigA = hybd_shift_right_jam(sigA, (uint)(-expDiff));
    } else {
        if (expA == 0x7FF) return sigA != 0UL ? hybd_propagate_nan(a, b) : a;
        expZ = expA;
        sigB = expB != 0 ? sigB + 0x2000000000000000UL : sigB << 1;
        sigB = hybd_shift_right_jam(sigB, (uint)expDiff);
    }
    ulong sigZ = 0x2000000000000000UL + sigA + sigB;
    if (sigZ < 0x4000000000000000UL) { --expZ; sigZ <<= 1; }
    return hybd_round_pack(signZ, expZ, sigZ);
}

static inline ulong hybd_sub_mags(ulong a, ulong b, uint signZ) {
    int expA = HYBD_EXP(a), expB = HYBD_EXP(b);
    ulong sigA = HYBD_FRAC(a), sigB = HYBD_FRAC(b);
    int expDiff = expA - expB;
    if (expDiff == 0) {
        if (expA == 0x7FF) return (sigA | sigB) != 0UL ? hybd_propagate_nan(a, b) : HYBD_DEFAULT_NAN;
        long sigDiff = (long)sigA - (long)sigB;
        if (sigDiff == 0L) return 0UL;
        if (expA != 0) --expA;
        if (sigDiff < 0L) { signZ ^= 1u; sigDiff = -sigDiff; }
        int shift = hybd_clz64((ulong)sigDiff) - 11;
        int expZ = expA - shift;
        if (expZ < 0) { shift = expA; expZ = 0; }
        return HYBD_PACK(signZ, expZ, (ulong)sigDiff << shift);
    }
    int expZ;
    ulong sigZ;
    sigA <<= 10;
    sigB <<= 10;
    if (expDiff < 0) {
        signZ ^= 1u;
        if (expB == 0x7FF) return sigB != 0UL ? hybd_propagate_nan(a, b) : HYBD_PACK(signZ, 0x7FF, 0UL);
        sigA += expA != 0 ? 0x4000000000000000UL : sigA;
        sigA = hybd_shift_right_jam(sigA, (uint)(-expDiff));
        sigB |= 0x4000000000000000UL;
        expZ = expB;
        sigZ = sigB - sigA;
    } else {
        if (expA == 0x7FF) return sigA != 0UL ? hybd_propagate_nan(a, b) : a;
        sigB += expB != 0 ? 0x4000000000000000UL : sigB;
        sigB = hybd_shift_right_jam(sigB, (uint)expDiff);
        sigA |= 0x4000000000000000UL;
        expZ = expA;
        sigZ = sigA - sigB;
    }
    return hybd_norm_round_pack(signZ, expZ - 1, sigZ);
}

static inline ulong hybd_add(ulong a, ulong b) {
    return HYBD_SIGN(a) == HYBD_SIGN(b) ? hybd_add_mags(a, b, HYBD_SIGN(a)) : hybd_sub_mags(a, b, HYBD_SIGN(a));
}

static inline ulong hybd_sub(ulong a, ulong b) {
    return HYBD_SIGN(a) == HYBD_SIGN(b) ? hybd_sub_mags(a, b, HYBD_SIGN(a)) : hybd_add_mags(a, b, HYBD_SIGN(a));
}

// the 128 bits of a 64 x 64 product
static inline void hybd_mul128(ulong a, ulong b, thread ulong& hi, thread ulong& lo) {
    ulong a0 = a & 0xFFFFFFFFUL, a1 = a >> 32, b0 = b & 0xFFFFFFFFUL, b1 = b >> 32;
    ulong p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    ulong mid = (p00 >> 32) + (p01 & 0xFFFFFFFFUL) + (p10 & 0xFFFFFFFFUL);
    lo = (p00 & 0xFFFFFFFFUL) | (mid << 32);
    hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

static inline ulong hybd_mul(ulong a, ulong b) {
    uint signZ = HYBD_SIGN(a) ^ HYBD_SIGN(b);
    int expA = HYBD_EXP(a), expB = HYBD_EXP(b);
    ulong sigA = HYBD_FRAC(a), sigB = HYBD_FRAC(b);
    if (expA == 0x7FF) {
        if (sigA != 0UL || (expB == 0x7FF && sigB != 0UL)) return hybd_propagate_nan(a, b);
        return (expB | (int)(sigB != 0UL)) == 0 ? HYBD_DEFAULT_NAN : HYBD_PACK(signZ, 0x7FF, 0UL);
    }
    if (expB == 0x7FF) {
        if (sigB != 0UL) return hybd_propagate_nan(a, b);
        return (expA | (int)(sigA != 0UL)) == 0 ? HYBD_DEFAULT_NAN : HYBD_PACK(signZ, 0x7FF, 0UL);
    }
    if (expA == 0) {
        if (sigA == 0UL) return HYBD_PACK(signZ, 0, 0UL);
        sigA = hybd_norm_subnormal(sigA, expA);
    }
    if (expB == 0) {
        if (sigB == 0UL) return HYBD_PACK(signZ, 0, 0UL);
        sigB = hybd_norm_subnormal(sigB, expB);
    }
    int expZ = expA + expB - 0x3FF;
    sigA = (sigA | 0x0010000000000000UL) << 10;
    sigB = (sigB | 0x0010000000000000UL) << 11;
    ulong hi, lo;
    hybd_mul128(sigA, sigB, hi, lo);
    ulong sigZ = hi | (lo != 0UL ? 1UL : 0UL);
    if (sigZ < 0x4000000000000000UL) { --expZ; sigZ <<= 1; }
    return hybd_round_pack(signZ, expZ, sigZ);
}

static inline ulong hybd_div(ulong a, ulong b) {
    uint signZ = HYBD_SIGN(a) ^ HYBD_SIGN(b);
    int expA = HYBD_EXP(a), expB = HYBD_EXP(b);
    ulong sigA = HYBD_FRAC(a), sigB = HYBD_FRAC(b);
    if (expA == 0x7FF) {
        if (sigA != 0UL) return hybd_propagate_nan(a, b);
        if (expB == 0x7FF) return sigB != 0UL ? hybd_propagate_nan(a, b) : HYBD_DEFAULT_NAN;
        return HYBD_PACK(signZ, 0x7FF, 0UL);
    }
    if (expB == 0x7FF) return sigB != 0UL ? hybd_propagate_nan(a, b) : HYBD_PACK(signZ, 0, 0UL);
    if (expB == 0) {
        if (sigB == 0UL) return (expA | (int)(sigA != 0UL)) == 0 ? HYBD_DEFAULT_NAN : HYBD_PACK(signZ, 0x7FF, 0UL);
        sigB = hybd_norm_subnormal(sigB, expB);
    }
    if (expA == 0) {
        if (sigA == 0UL) return HYBD_PACK(signZ, 0, 0UL);
        sigA = hybd_norm_subnormal(sigA, expA);
    }
    int expZ = expA - expB + 0x3FE;
    sigA |= 0x0010000000000000UL;
    sigB |= 0x0010000000000000UL;
    // 63 bits of sigA / sigB: the integer bit (bit 62) and 62 bits of fraction, the remainder sticky
    ulong rem = sigA, q = 0UL;
    for (int i = 0; i < 63; ++i) {
        q <<= 1;
        if (rem >= sigB) { rem -= sigB; q |= 1UL; }
        rem <<= 1;
    }
    q |= rem != 0UL ? 1UL : 0UL;
    if (q < 0x4000000000000000UL) { --expZ; q <<= 1; }
    return hybd_round_pack(signZ, expZ, q);
}

static inline ulong hybd_sqrt(ulong a) {
    uint signA = HYBD_SIGN(a);
    int expA = HYBD_EXP(a);
    ulong sigA = HYBD_FRAC(a);
    if (expA == 0x7FF) {
        if (sigA != 0UL) return hybd_propagate_nan(a, 0UL);
        return signA == 0u ? a : HYBD_DEFAULT_NAN;
    }
    if (signA != 0u) return (expA | (int)(sigA != 0UL)) == 0 ? a : HYBD_DEFAULT_NAN;
    if (expA == 0) {
        if (sigA == 0UL) return a;
        sigA = hybd_norm_subnormal(sigA, expA);
    }
    // value = m * 2^e, e even, m in [1, 4); the root's significand is floor(sqrt(m * 2^124)), 63 bits
    int e = expA - 0x3FF;
    ulong m = sigA | 0x0010000000000000UL;
    if (e & 1) { m <<= 1; e -= 1; }
    // m * 2^124 / 2^52 = m << 72: the radicand (hi, 0) with hi = m << 8; bit-by-bit square root
    ulong nhi = m << 8, nlo = 0UL;
    ulong r = 0UL, remHi = 0UL, remLo = 0UL;
    for (int i = 63; i >= 0; --i) {
        ulong pair = i >= 32 ? (nhi >> (2 * (i - 32))) & 3UL : (nlo >> (2 * i)) & 3UL;
        remHi = (remHi << 2) | (remLo >> 62);
        remLo = (remLo << 2) | pair;
        // trial = (r << 2) | 1, 66 bits at most
        ulong trialHi = r >> 62, trialLo = (r << 2) | 1UL;
        r <<= 1;
        if (remHi > trialHi || (remHi == trialHi && remLo >= trialLo)) {
            ulong borrow = remLo < trialLo ? 1UL : 0UL;
            remLo -= trialLo;
            remHi -= trialHi + borrow;
            r |= 1UL;
        }
    }
    r |= (remHi | remLo) != 0UL ? 1UL : 0UL;
    return hybd_round_pack(0u, e / 2 + 0x3FE, r);
}

// conversions in
static inline ulong hybd_from_long(long x) {
    if (x == 0L) return 0UL;
    uint sign = x < 0L ? 1u : 0u;
    ulong mag = x < 0L ? (ulong)(-(x + 1L)) + 1UL : (ulong)x;
    return hybd_norm_round_pack(sign, 0x43C, mag);
}

static inline ulong hybd_from_ulong(ulong x) {
    return x == 0UL ? 0UL : hybd_norm_round_pack(0u, 0x43C, x);
}

static inline ulong hybd_from_float_bits(uint f) {
    uint sign = f >> 31;
    int exp = (int)((f >> 23) & 0xFFu);
    ulong frac = (ulong)(f & 0x7FFFFFu);
    if (exp == 0xFF) return frac != 0UL ? (HYBD_PACK(sign, 0x7FF, frac << 29) | 0x0008000000000000UL) : HYBD_PACK(sign, 0x7FF, 0UL);
    if (exp == 0) {
        if (frac == 0UL) return HYBD_PACK(sign, 0, 0UL);
        int shift = hybd_clz64(frac) - 40;   // leading 1 to bit 23
        frac = (frac << shift) & 0x7FFFFFUL;
        exp = 1 - shift;
    }
    return HYBD_PACK(sign, exp + 0x380, frac << 29);
}

// conversions out
static inline uint hybd_to_float_bits(ulong a) {
    uint sign = HYBD_SIGN(a);
    int exp = HYBD_EXP(a);
    ulong frac = HYBD_FRAC(a);
    if (exp == 0x7FF) return frac != 0UL ? ((sign << 31) | 0x7FC00000u | uint(frac >> 29)) : ((sign << 31) | 0x7F800000u);
    // 30 bits with the leading 1 at bit 29 (or lower), rounded at bit 6, as SoftFloat's roundPackToF32
    uint sig = uint(hybd_shift_right_jam(frac, 22));
    if (exp == 0 && sig == 0u) return sign << 31;
    sig |= 0x40000000u;
    int e = exp - 0x381;
    uint roundBits = sig & 0x7Fu;
    if ((uint)e >= 0xFDu) {
        if (e < 0) {
            uint dist = (uint)(-e);
            sig = dist < 31u ? (sig >> dist) | ((sig << (32u - dist)) != 0u ? 1u : 0u) : (sig != 0u ? 1u : 0u);
            e = 0;
            roundBits = sig & 0x7Fu;
        } else if (e > 0xFD || sig + 0x40u >= 0x80000000u) {
            return (sign << 31) | 0x7F800000u;
        }
    }
    sig = (sig + 0x40u) >> 7;
    if (roundBits == 0x40u) sig &= ~1u;
    if (sig == 0u) e = 0;
    return (sign << 31) + ((uint)e << 23) + sig;
}

// toward zero; NaN gives 0, out of range saturates (what .NET does on arm64)
static inline long hybd_to_long(ulong a) {
    if (hybd_isnan(a)) return 0L;
    int exp = HYBD_EXP(a);
    uint sign = HYBD_SIGN(a);
    int k = exp - 0x3FF;
    if (k < 0) return 0L;
    if (k >= 63) return sign != 0u ? (long)0x8000000000000000UL : (long)0x7FFFFFFFFFFFFFFFUL;
    ulong sig = HYBD_FRAC(a) | 0x0010000000000000UL;
    ulong mag = k >= 52 ? sig << (k - 52) : sig >> (52 - k);
    return sign != 0u ? -(long)mag : (long)mag;
}

static inline ulong hybd_to_ulong(ulong a) {
    if (hybd_isnan(a) || HYBD_SIGN(a) != 0u) return 0UL;
    int k = HYBD_EXP(a) - 0x3FF;
    if (k < 0) return 0UL;
    if (k >= 64) return 0xFFFFFFFFFFFFFFFFUL;
    ulong sig = HYBD_FRAC(a) | 0x0010000000000000UL;
    return k >= 52 ? sig << (k - 52) : sig >> (52 - k);
}

static inline int hybd_to_int(ulong a) {
    long l = hybd_to_long(a);
    return l > 2147483647L ? 2147483647 : (l < -2147483648L ? (int)0x80000000 : (int)l);
}

// rounding to an integral value: toward zero, down, up, to nearest even
static inline ulong hybd_trunc(ulong a) {
    int k = HYBD_EXP(a) - 0x3FF;
    if (k >= 52) return hybd_isnan(a) ? a | 0x0008000000000000UL : a;
    if (k < 0) return a & 0x8000000000000000UL;
    return a & ~(0x000FFFFFFFFFFFFFUL >> k);
}

static inline bool hybd_is_integral(ulong a) { return hybd_trunc(a) == a || (a & 0x7FFFFFFFFFFFFFFFUL) == 0UL; }

static inline ulong hybd_floor(ulong a) {
    if (hybd_isnan(a) || HYBD_EXP(a) - 0x3FF >= 52) return hybd_isnan(a) ? a | 0x0008000000000000UL : a;
    ulong t = hybd_trunc(a);
    if (t == a || HYBD_SIGN(a) == 0u) return t;
    return hybd_sub(t, 0x3FF0000000000000UL);
}

static inline ulong hybd_ceil(ulong a) {
    if (hybd_isnan(a) || HYBD_EXP(a) - 0x3FF >= 52) return hybd_isnan(a) ? a | 0x0008000000000000UL : a;
    ulong t = hybd_trunc(a);
    if (t == a || HYBD_SIGN(a) != 0u) return t == 0UL && HYBD_SIGN(a) != 0u ? 0x8000000000000000UL : t;
    return hybd_add(t, 0x3FF0000000000000UL);
}

// Math.Round: to nearest, ties to even
static inline ulong hybd_round_even(ulong a) {
    int k = HYBD_EXP(a) - 0x3FF;
    if (k >= 52) return hybd_isnan(a) ? a | 0x0008000000000000UL : a;
    if (k < -1) return a & 0x8000000000000000UL;
    // adding and subtracting 2^52 rounds to an integer, to nearest even
    ulong big = HYBD_PACK(HYBD_SIGN(a), 0x433, 0UL);
    ulong r = hybd_sub(hybd_add(a, big), big);
    return (r & 0x7FFFFFFFFFFFFFFFUL) == 0UL ? a & 0x8000000000000000UL : r;
}

// ---- fdlibm's exp and log, on the operations above ----------------------------------------------------------
#define HYBD_ONE 0x3FF0000000000000UL
#define HYBD_TWO 0x4000000000000000UL

static inline ulong hybd_log(ulong x) {
    const ulong ln2_hi = 0x3FE62E42FEE00000UL, ln2_lo = 0x3DEA39EF35793C76UL, two54 = 0x4350000000000000UL;
    const ulong Lg1 = 0x3FE5555555555593UL, Lg2 = 0x3FD999999997FA04UL, Lg3 = 0x3FD2492494229359UL,
                Lg4 = 0x3FCC71C51D8E78AFUL, Lg5 = 0x3FC7466496CB03DEUL, Lg6 = 0x3FC39A09D078C69FUL,
                Lg7 = 0x3FC2F112DF3E5244UL;
    int hx = (int)(x >> 32);
    uint lx = (uint)x;
    int k = 0;
    if (hx < 0x00100000) {
        if (((hx & 0x7FFFFFFF) | (int)lx) == 0) return 0xFFF0000000000000UL;   // log(+-0) = -inf
        if (hx < 0) return HYBD_DEFAULT_NAN;                                     // log(-x) = NaN
        k -= 54;
        x = hybd_mul(x, two54);                                                 // subnormal: scaled up
        hx = (int)(x >> 32);
    }
    if (hx >= 0x7FF00000) return hybd_add(x, x);
    k += (hx >> 20) - 1023;
    hx &= 0x000FFFFF;
    int i = (hx + 0x95F64) & 0x100000;
    x = ((ulong)(uint)(hx | (i ^ 0x3FF00000)) << 32) | (x & 0xFFFFFFFFUL);    // x or x/2 normalized
    k += i >> 20;
    ulong f = hybd_sub(x, HYBD_ONE);
    ulong dk = hybd_from_long(k);
    if ((0x000FFFFF & (2 + hx)) < 3) {                                          // |f| < 2^-20
        if ((f & 0x7FFFFFFFFFFFFFFFUL) == 0UL)
            return k == 0 ? 0UL : hybd_add(hybd_mul(dk, ln2_hi), hybd_mul(dk, ln2_lo));
        ulong R = hybd_mul(hybd_mul(f, f), hybd_sub(0x3FE0000000000000UL, hybd_mul(0x3FD5555555555555UL, f)));
        if (k == 0) return hybd_sub(f, R);
        return hybd_sub(hybd_mul(dk, ln2_hi), hybd_sub(hybd_sub(R, hybd_mul(dk, ln2_lo)), f));
    }
    ulong s = hybd_div(f, hybd_add(HYBD_TWO, f));
    ulong z = hybd_mul(s, s);
    i = hx - 0x6147A;
    ulong w = hybd_mul(z, z);
    int j = 0x6B851 - hx;
    ulong t1 = hybd_mul(w, hybd_add(Lg2, hybd_mul(w, hybd_add(Lg4, hybd_mul(w, Lg6)))));
    ulong t2 = hybd_mul(z, hybd_add(Lg1, hybd_mul(w, hybd_add(Lg3, hybd_mul(w, hybd_add(Lg5, hybd_mul(w, Lg7)))))));
    i |= j;
    ulong R = hybd_add(t2, t1);
    if (i > 0) {
        ulong hfsq = hybd_mul(hybd_mul(0x3FE0000000000000UL, f), f);
        if (k == 0) return hybd_sub(f, hybd_sub(hfsq, hybd_mul(s, hybd_add(hfsq, R))));
        return hybd_sub(hybd_mul(dk, ln2_hi),
                        hybd_sub(hybd_sub(hfsq, hybd_add(hybd_mul(s, hybd_add(hfsq, R)), hybd_mul(dk, ln2_lo))), f));
    }
    if (k == 0) return hybd_sub(f, hybd_mul(s, hybd_sub(f, R)));
    return hybd_sub(hybd_mul(dk, ln2_hi), hybd_sub(hybd_sub(hybd_mul(s, hybd_sub(f, R)), hybd_mul(dk, ln2_lo)), f));
}

static inline ulong hybd_exp(ulong x) {
    const ulong o_threshold = 0x40862E42FEFA39EFUL, u_threshold = 0xC0874910D52D3051UL;
    const ulong ln2HI = 0x3FE62E42FEE00000UL, ln2LO = 0x3DEA39EF35793C76UL, invln2 = 0x3FF71547652B82FEUL;
    const ulong P1 = 0x3FC555555555553EUL, P2 = 0xBF66C16C16BEBD93UL, P3 = 0x3F11566AAF25DE2CUL,
                P4 = 0xBEBBBD41C5D26BF1UL, P5 = 0x3E66376972BEA4D0UL, twom1000 = 0x0170000000000000UL;
    uint hx = (uint)(x >> 32);
    uint xsb = (hx >> 31) & 1u;
    hx &= 0x7FFFFFFFu;
    if (hx >= 0x40862E42u) {
        if (hx >= 0x7FF00000u) {
            if (((hx & 0xFFFFFu) | (uint)x) != 0u) return hybd_add(x, x);        // NaN
            return xsb == 0u ? x : 0UL;                                          // exp(+-inf) = inf, 0
        }
        if (xsb == 0u && (long)x > (long)o_threshold) return 0x7FF0000000000000UL;               // overflow
        if (xsb != 0u && x > u_threshold) return 0UL;                           // underflow
    }
    ulong hi = 0UL, lo = 0UL;
    int k = 0;
    if (hx > 0x3FD62E42u) {                                                     // |x| > ln2/2
        if (hx < 0x3FF0A2B2u) {                                                 // and < 3ln2/2
            hi = hybd_sub(x, xsb == 0u ? ln2HI : (ln2HI | 0x8000000000000000UL));
            lo = xsb == 0u ? ln2LO : (ln2LO | 0x8000000000000000UL);
            k = 1 - (int)xsb - (int)xsb;
        } else {
            k = hybd_to_int(hybd_add(hybd_mul(invln2, x), xsb == 0u ? 0x3FE0000000000000UL : 0xBFE0000000000000UL));
            ulong t = hybd_from_long(k);
            hi = hybd_sub(x, hybd_mul(t, ln2HI));
            lo = hybd_mul(t, ln2LO);
        }
        x = hybd_sub(hi, lo);
    } else if (hx < 0x3E300000u) {                                              // |x| < 2^-28
        return hybd_add(HYBD_ONE, x);
    }
    ulong t = hybd_mul(x, x);
    ulong c = hybd_sub(x, hybd_mul(t, hybd_add(P1, hybd_mul(t, hybd_add(P2, hybd_mul(t, hybd_add(P3, hybd_mul(t, hybd_add(P4, hybd_mul(t, P5))))))))));
    if (k == 0) return hybd_sub(HYBD_ONE, hybd_sub(hybd_div(hybd_mul(x, c), hybd_sub(c, HYBD_TWO)), x));
    ulong y = hybd_sub(HYBD_ONE, hybd_sub(hybd_sub(lo, hybd_div(hybd_mul(x, c), hybd_sub(HYBD_TWO, c))), hi));
    if (k >= -1021) return (ulong)((long)y + ((long)k << 52));
    return hybd_mul((ulong)((long)y + ((long)(k + 1000) << 52)), twom1000);
}

struct hyb_double {
    ulong u;   // the IEEE-754 bits

    hyb_double() = default;

    static inline hyb_double from_bits(ulong raw) { hyb_double r; r.u = raw; return r; }

    inline hyb_double(float f) { u = hybd_from_float_bits(as_type<uint>(f)); }
    inline hyb_double(int i)   { u = hybd_from_long((long)i); }
    inline hyb_double(uint i)  { u = hybd_from_ulong((ulong)i); }
    inline hyb_double(long i)  { u = hybd_from_long(i); }
    inline hyb_double(ulong i) { u = hybd_from_ulong(i); }

    inline float to_float() const { return as_type<float>(hybd_to_float_bits(u)); }
    inline int   to_int()   const { return hybd_to_int(u); }
    inline long  to_long()  const { return hybd_to_long(u); }
    inline ulong to_ulong() const { return hybd_to_ulong(u); }

    // the C casts the conv.* of a double become, narrower integers through int as in C#; one set per address
    // space of the value cast (a member function takes a thread object otherwise)
#define HYB_DOUBLE_CASTS(AS) \
    explicit inline operator int()    const AS { return hybd_to_int(u); } \
    explicit inline operator long()   const AS { return hybd_to_long(u); } \
    explicit inline operator uint()   const AS { return (uint)hybd_to_long(u); } \
    explicit inline operator ulong()  const AS { return hybd_to_ulong(u); } \
    explicit inline operator short()  const AS { return (short)hybd_to_int(u); } \
    explicit inline operator ushort() const AS { return (ushort)hybd_to_int(u); } \
    explicit inline operator char()   const AS { return (char)hybd_to_int(u); } \
    explicit inline operator signed char() const AS { return (signed char)hybd_to_int(u); } \
    explicit inline operator uchar()  const AS { return (uchar)hybd_to_int(u); } \
    explicit inline operator float()  const AS { return as_type<float>(hybd_to_float_bits(u)); }
    HYB_DOUBLE_CASTS(thread)
    HYB_DOUBLE_CASTS(device)
    HYB_DOUBLE_CASTS(constant)
    HYB_DOUBLE_CASTS(threadgroup)
#undef HYB_DOUBLE_CASTS
};

// ---- operators, free functions taking values: a member would take a thread object only ----
inline hyb_double operator-(hyb_double a) { return hyb_double::from_bits(a.u ^ (1UL << 63)); }
inline hyb_double operator+(hyb_double a, hyb_double b) { return hyb_double::from_bits(hybd_add(a.u, b.u)); }
inline hyb_double operator-(hyb_double a, hyb_double b) { return hyb_double::from_bits(hybd_sub(a.u, b.u)); }
inline hyb_double operator*(hyb_double a, hyb_double b) { return hyb_double::from_bits(hybd_mul(a.u, b.u)); }
inline hyb_double operator/(hyb_double a, hyb_double b) { return hyb_double::from_bits(hybd_div(a.u, b.u)); }

// IEEE-754: -0 == +0; NaN comparisons return false.
inline bool hyb_double_isnan(hyb_double a) { return hybd_isnan(a.u); }
inline bool operator==(hyb_double a, hyb_double b) {
    return !hybd_isnan(a.u) && !hybd_isnan(b.u) && ((a.u == b.u) || ((a.u | b.u) & 0x7FFFFFFFFFFFFFFFUL) == 0UL);
}
inline bool operator!=(hyb_double a, hyb_double b) { return !(a == b); }
// Sign-magnitude to an unsigned key that sorts like the doubles: all bits of a negative flipped, the sign bit of a
// positive set; -0 and +0 compare equal, NaN compares false
inline ulong hybd_order_key(ulong a) { return (a >> 63) != 0UL ? ~a : a | (1UL << 63); }
inline bool operator<(hyb_double a, hyb_double b) {
    if (hybd_isnan(a.u) || hybd_isnan(b.u) || ((a.u | b.u) & 0x7FFFFFFFFFFFFFFFUL) == 0UL) return false;
    return hybd_order_key(a.u) < hybd_order_key(b.u);
}
inline bool operator>(hyb_double a, hyb_double b)  { return b < a; }
inline bool operator<=(hyb_double a, hyb_double b) { return a < b || a == b; }
inline bool operator>=(hyb_double a, hyb_double b) { return b < a || a == b; }

// ---- Compound assignment as free functions --------
inline thread hyb_double& operator+=(thread hyb_double& a, hyb_double b) { a = a + b; return a; }
inline thread hyb_double& operator-=(thread hyb_double& a, hyb_double b) { a = a - b; return a; }
inline thread hyb_double& operator*=(thread hyb_double& a, hyb_double b) { a = a * b; return a; }
inline thread hyb_double& operator/=(thread hyb_double& a, hyb_double b) { a = a / b; return a; }

// ---- Math functions ------------------------------------------------
inline hyb_double fabs(hyb_double x)  { return hyb_double::from_bits(x.u & ~(1UL << 63)); }
inline hyb_double sqrt(hyb_double x)  { return hyb_double::from_bits(hybd_sqrt(x.u)); }
inline hyb_double exp(hyb_double x)   { return hyb_double::from_bits(hybd_exp(x.u)); }
inline hyb_double log(hyb_double x)   { return hyb_double::from_bits(hybd_log(x.u)); }
inline hyb_double log10(hyb_double x) { return hyb_double::from_bits(hybd_mul(hybd_log(x.u), 0x3FDBCB7B1526E50EUL)); }   // 1 / ln 10
inline hyb_double floor(hyb_double x) { return hyb_double::from_bits(hybd_floor(x.u)); }
inline hyb_double ceil(hyb_double x)  { return hyb_double::from_bits(hybd_ceil(x.u)); }
inline hyb_double trunc(hyb_double x) { return hyb_double::from_bits(hybd_trunc(x.u)); }
inline hyb_double round(hyb_double x) { return hyb_double::from_bits(hybd_round_even(x.u)); }   // Math.Round: ties to even
// C's rint under the default rounding mode, which is what Python's round() is: ties to even, as round above.
inline hyb_double rint(hyb_double x)  { return hyb_double::from_bits(hybd_round_even(x.u)); }
inline hyb_double copysign(hyb_double x, hyb_double y) { return hyb_double::from_bits((x.u & 0x7FFFFFFFFFFFFFFFUL) | (y.u & 0x8000000000000000UL)); }
// log2 as log10 is, through log: within an ulp or two, not correctly rounded.
inline hyb_double log2(hyb_double x)  { return hyb_double::from_bits(hybd_mul(hybd_log(x.u), 0x3FF71547652B82FEUL)); }   // 1 / ln 2

// fdlibm's fmod (e_fmod.c), on the 64-bit significands: shift and subtract, one bit of quotient at a time. The result
// is exact -- it is representable, so nothing is rounded -- and takes the sign of x.
static inline ulong hybd_fmod(ulong x, ulong y) {
    ulong sx = x & 0x8000000000000000UL, ax = x & 0x7FFFFFFFFFFFFFFFUL, ay = y & 0x7FFFFFFFFFFFFFFFUL;
    if (ay == 0UL || ax >= 0x7FF0000000000000UL || ay > 0x7FF0000000000000UL)   // y 0, x not finite, or y NaN
        return hybd_isnan(x) || hybd_isnan(y) ? hybd_propagate_nan(x, y) : HYBD_DEFAULT_NAN;
    if (ax < ay) return x;           // |x| < |y|, an infinite y included
    if (ax == ay) return sx;         // a zero with the sign of x
    int ex = HYBD_EXP(ax), ey = HYBD_EXP(ay);
    ulong mx = ex == 0 ? hybd_norm_subnormal(HYBD_FRAC(ax), ex) : HYBD_FRAC(ax) | 0x0010000000000000UL;
    ulong my = ey == 0 ? hybd_norm_subnormal(HYBD_FRAC(ay), ey) : HYBD_FRAC(ay) | 0x0010000000000000UL;
    // both significands now have their leading 1 at bit 52; value = m * 2^(e - 1075)
    for (int n = ex - ey; n > 0; --n) {
        if (mx >= my) {
            if (mx == my) return sx;
            mx -= my;
        }
        mx <<= 1;
    }
    if (mx >= my) mx -= my;
    if (mx == 0UL) return sx;
    while (mx < 0x0010000000000000UL) { mx <<= 1; --ey; }
    if (ey >= 1) return sx | ((ulong)ey << 52) | (mx & 0x000FFFFFFFFFFFFFUL);
    return sx | (mx >> (1 - ey));    // subnormal: the bits shifted out are zeros
}
inline hyb_double fmod(hyb_double x, hyb_double y) { return hyb_double::from_bits(hybd_fmod(x.u, y.u)); }

// x * 2^n, rounded once: the significand is repacked with the new exponent, so a result in the subnormal range is
// rounded to nearest even there and an overflow gives an infinity.
static inline ulong hybd_ldexp(ulong x, int n) {
    int e = HYBD_EXP(x);
    ulong frac = HYBD_FRAC(x);
    if (e == 0x7FF || (x & 0x7FFFFFFFFFFFFFFFUL) == 0UL) return x;   // NaN, infinity, zero
    if (e == 0) frac = hybd_norm_subnormal(frac, e);
    else frac |= 0x0010000000000000UL;
    n = n > 4000 ? 4000 : (n < -4000 ? -4000 : n);
    // hybd_round_pack: sig with its leading 1 at bit 62, exp the biased exponent minus one
    return hybd_round_pack(HYBD_SIGN(x), e - 1 + n, frac << 10);
}
inline hyb_double ldexp(hyb_double x, int n) { return hyb_double::from_bits(hybd_ldexp(x.u, n)); }
inline hyb_double min(hyb_double a, hyb_double b) { return hybd_isnan(a.u) || hybd_isnan(b.u) ? hyb_double::from_bits(hybd_propagate_nan(a.u, b.u)) : (b < a ? b : a); }
inline hyb_double max(hyb_double a, hyb_double b) { return hybd_isnan(a.u) || hybd_isnan(b.u) ? hyb_double::from_bits(hybd_propagate_nan(a.u, b.u)) : (a < b ? b : a); }

// pow through exp and log in double precision: within a few ulps for moderate results, the error growing with
// |y log x|; the special cases of C's pow
inline hyb_double pow(hyb_double x, hyb_double y) {
    if ((y.u & 0x7FFFFFFFFFFFFFFFUL) == 0UL || x.u == HYBD_ONE) return hyb_double::from_bits(HYBD_ONE);
    if (hybd_isnan(x.u) || hybd_isnan(y.u)) return hyb_double::from_bits(hybd_propagate_nan(x.u, y.u));
    bool integral = hybd_is_integral(y.u);
    bool odd = integral && HYBD_EXP(y.u) - 0x3FF < 53 && (hybd_to_long(fabs(y).u) & 1L) != 0L;
    if (HYBD_SIGN(x.u) != 0u && (x.u & 0x7FFFFFFFFFFFFFFFUL) != 0UL && !integral) return hyb_double::from_bits(HYBD_DEFAULT_NAN);
    hyb_double r = exp(y * log(fabs(x)));
    return HYBD_SIGN(x.u) != 0u && odd ? -r : r;
}

// ---- fdlibm's trigonometric and hyperbolic functions, on hyb_double -----------------------------------------
// FreeBSD msun's sin, cos, tan, asin, acos, atan, atan2, expm1, sinh, cosh and tanh, within 1 ulp, on the operations
// above. sin, cos and tan reduce their argument modulo pi/2 in integer arithmetic instead of fdlibm's
// __ieee754_rem_pio2: x 2/pi with 192 bits of 2/pi (Payne-Hanek), exact for every double, then the remainder times
// pi/2 on 128 bits, as two doubles y0 + y1. The integer reduction is cheaper than the double one in software.
// They are templates of D, which is hyb_double, so that the Metal compiler only resolves their hundreds of
// overloaded operators in the libraries that call them: as plain functions they made every satellite compile 25 to
// 35 ms slower.
#define HYBD_K(bits) D::from_bits(bits##UL)
#define HYBD_HI(x) ((int)((x).u >> 32))
#define HYBD_LO(x) ((uint)(x).u)
#define HYBD_CLEAR_LO(x) D::from_bits((x).u & 0xFFFFFFFF00000000UL)

// the bits of 2/pi after the binary point, 32 at a time: enough for the reduction of the largest double
constant uint hybd_two_over_pi[40] = {
    0xA2F9836Eu, 0x4E441529u, 0xFC2757D1u, 0xF534DDC0u, 0xDB629599u, 0x3C439041u, 0xFE5163ABu, 0xDEBBC561u,
    0xB7246E3Au, 0x424DD2E0u, 0x06492EEAu, 0x09D1921Cu, 0xFE1DEB1Cu, 0xB129A73Eu, 0xE88235F5u, 0x2EBB4484u,
    0xE99C7026u, 0xB45F7E41u, 0x3991D639u, 0x835339F4u, 0x9C845F8Bu, 0xBDF9283Bu, 0x1FF897FFu, 0xDE05980Fu,
    0xEF2F118Bu, 0x5A0A6D1Fu, 0x6D367ECFu, 0x27CB09B7u, 0x4F463F66u, 0x9E5FEA2Du, 0x7527BAC7u, 0xEBE5F17Bu,
    0x3D0739F7u, 0x8A5292EAu, 0x6BFB5FB1u, 0x1F8D5D08u, 0x56033046u, 0xFC7B6BABu, 0xF0CFBC20u, 0x9AF4361Du };

// the 32 bits of 2/pi from bit q on (bit 0 is the first after the binary point), those before the point zeros;
// q >= -128
static inline uint hybd_two_over_pi_bits(int q) {
    int w = (q + 128) / 32 - 4;
    int s = q - 32 * w;
    uint a = (w >= 0 && w < 40) ? hybd_two_over_pi[w] : 0u;
    if (s == 0) return a;
    uint b = (w + 1 >= 0 && w + 1 < 40) ? hybd_two_over_pi[w + 1] : 0u;
    return (a << s) | (b >> (32 - s));
}

// a = |x|, finite and above pi/4, as n pi/2 + y0 + y1 with |y0 + y1| <= pi/4 and |y1| <= ulp(y0) / 2; returns n mod 4
static inline int hybd_rem_pio2(ulong a, thread ulong& y0, thread ulong& y1) {
    // a = m 2^e: x 2/pi mod 4 takes the bits of 2/pi from bit e - 2 on, those before giving multiples of 4
    int e = HYBD_EXP(a) - 1075;
    ulong m = HYBD_FRAC(a) | 0x0010000000000000UL;
    int j = e - 2;
    ulong t2 = ((ulong)hybd_two_over_pi_bits(j) << 32) | (ulong)hybd_two_over_pi_bits(j + 32);
    ulong t1 = ((ulong)hybd_two_over_pi_bits(j + 64) << 32) | (ulong)hybd_two_over_pi_bits(j + 96);
    ulong t0 = ((ulong)hybd_two_over_pi_bits(j + 128) << 32) | (ulong)hybd_two_over_pi_bits(j + 160);
    // p = m t mod 2^192, x 2/pi mod 4 being p 2^-190: n in the top two bits, the fraction in the 190 under them
    ulong h0, l0, h1, l1, h2, l2;
    hybd_mul128(m, t0, h0, l0);
    hybd_mul128(m, t1, h1, l1);
    hybd_mul128(m, t2, h2, l2);
    ulong p0 = l0, p1 = h0 + l1;
    ulong p2 = h1 + l2 + (p1 < h0 ? 1UL : 0UL);
    int n = (int)(p2 >> 62);
    p2 &= 0x3FFFFFFFFFFFFFFFUL;
    uint sign = 0u;
    if ((p2 >> 61) != 0UL) {                       // fraction >= 1/2: x is nearer (n + 1) pi/2, the remainder negative
        n += 1;
        sign = 1u;
        p0 = ~p0; p1 = ~p1; p2 = ~p2 & 0x3FFFFFFFFFFFFFFFUL;   // 2^190 - p
        p0 += 1UL;
        if (p0 == 0UL) { p1 += 1UL; if (p1 == 0UL) p2 += 1UL; }
    }
    // the fraction on 128 bits, f = (fh, fl) 2^k, the top bit of fh set; it is above 2^-125 for every double, so
    // one word shift at most
    int k = -190;
    if (p2 == 0UL) { p2 = p1; p1 = p0; p0 = 0UL; k -= 64; }
    if (p2 == 0UL) { y0 = 0UL; y1 = 0UL; return n & 3; }
    int lz = hybd_clz64(p2);
    ulong fh = lz == 0 ? p2 : (p2 << lz) | (p1 >> (64 - lz));
    ulong fl = lz == 0 ? p1 : (p1 << lz) | (p0 >> (64 - lz));
    k += 64 - lz;
    // r = f pi/2, pi/2 being (0xC90FDAA22168C234, 0xC4C6628B80DC1CD1) 2^-127: the top 128 bits of the product
    const ulong pio2h = 0xC90FDAA22168C234UL, pio2l = 0xC4C6628B80DC1CD1UL;
    ulong a1, a0, b1, b0, c1, c0, d1, d0;
    hybd_mul128(fh, pio2h, a1, a0);
    hybd_mul128(fh, pio2l, b1, b0);
    hybd_mul128(fl, pio2h, c1, c0);
    hybd_mul128(fl, pio2l, d1, d0);
    ulong w1 = d1 + b0;
    ulong cw1 = w1 < d1 ? 1UL : 0UL;
    w1 += c0;
    cw1 += w1 < c0 ? 1UL : 0UL;
    ulong w2 = a0 + b1;
    ulong cw2 = w2 < a0 ? 1UL : 0UL;
    w2 += c1;
    cw2 += w2 < c1 ? 1UL : 0UL;
    w2 += cw1;
    cw2 += w2 < cw1 ? 1UL : 0UL;
    ulong w3 = a1 + cw2;
    int kq = k + 1;                                // r = (w3, w2) 2^kq
    if ((w3 >> 63) == 0UL) { w3 = (w3 << 1) | (w2 >> 63); w2 = (w2 << 1) | (w1 >> 63); kq -= 1; }
    // y0: the top 53 bits rounded to nearest even; y1: what is left, on 75 bits
    ulong mant = w3 >> 11;
    ulong remh = w3 & 0x7FFUL, reml = w2;
    bool up = remh > 0x400UL || (remh == 0x400UL && (reml != 0UL || (mant & 1UL) != 0UL));
    uint sign1 = sign;
    ulong dh = remh, dl = reml;
    if (up) {                                      // y1 = rem - 2^75, negative
        mant += 1UL;
        sign1 ^= 1u;
        dh = 0x800UL - remh - (reml != 0UL ? 1UL : 0UL);
        dl = ~reml + 1UL;
    }
    y0 = hybd_norm_round_pack(sign, 1084 + kq + 75, mant);
    if ((dh | dl) == 0UL) y1 = 0UL;
    else if (dh != 0UL) y1 = hybd_norm_round_pack(sign1, 1084 + kq + 11, (dh << 53) | (dl >> 11) | ((dl & 0x7FFUL) != 0UL ? 1UL : 0UL));
    else y1 = hybd_norm_round_pack(sign1, 1084 + kq, dl);
    return n & 3;
}

// x (finite, |x| above pi/4) as n pi/2 + y0 + y1; returns n mod 4
template <class D>
static inline int hybd_reduce_pio2(D x, thread D& y0, thread D& y1) {
    ulong r0, r1;
    int n = hybd_rem_pio2(x.u & 0x7FFFFFFFFFFFFFFFUL, r0, r1);
    if (HYBD_SIGN(x.u) != 0u) { r0 ^= 0x8000000000000000UL; r1 ^= 0x8000000000000000UL; n = (4 - n) & 3; }
    y0 = D::from_bits(r0);
    y1 = D::from_bits(r1);
    return n;
}

// sin(x + y) for |x| <= pi/4, y the tail of x (iy 1) or 0 (iy 0)
template <class D>
static inline D hybd_kernel_sin(D x, D y, int iy) {
    const D S1 = HYBD_K(0xBFC5555555555549), S2 = HYBD_K(0x3F8111111110F8A6), S3 = HYBD_K(0xBF2A01A019C161D5),
                     S4 = HYBD_K(0x3EC71DE357B1FE7D), S5 = HYBD_K(0xBE5AE5E68A2B9CEB), S6 = HYBD_K(0x3DE5D93A5ACFD57C);
    D z = x * x;
    D w = z * z;
    D r = S2 + z * (S3 + z * S4) + z * w * (S5 + z * S6);
    D v = z * x;
    if (iy == 0) return x + v * (S1 + z * r);
    return x - ((z * (HYBD_K(0x3FE0000000000000) * y - v * r) - y) - v * S1);
}

// cos(x + y) for |x| <= pi/4
template <class D>
static inline D hybd_kernel_cos(D x, D y) {
    const D C1 = HYBD_K(0x3FA555555555554C), C2 = HYBD_K(0xBF56C16C16C15177), C3 = HYBD_K(0x3EFA01A019CB1590),
                     C4 = HYBD_K(0xBE927E4F809C52AD), C5 = HYBD_K(0x3E21EE9EBDB4B1C4), C6 = HYBD_K(0xBDA8FAE9BE8838D4);
    const D one = HYBD_K(0x3FF0000000000000);
    D z = x * x;
    D w = z * z;
    D r = z * (C1 + z * (C2 + z * C3)) + w * w * (C4 + z * (C5 + z * C6));
    D hz = HYBD_K(0x3FE0000000000000) * z;
    w = one - hz;
    return w + (((one - w) - hz) + (z * r - x * y));
}

// tan(x + y) (iy 1) or -1 / tan(x + y) (iy -1) for |x| <= pi/4
template <class D>
static inline D hybd_kernel_tan(D x, D y, int iy) {
    const D T0 = HYBD_K(0x3FD5555555555563), T1 = HYBD_K(0x3FC111111110FE7A), T2 = HYBD_K(0x3FABA1BA1BB341FE),
                     T3 = HYBD_K(0x3F9664F48406D637), T4 = HYBD_K(0x3F8226E3E96E8493), T5 = HYBD_K(0x3F6D6D22C9560328),
                     T6 = HYBD_K(0x3F57DBC8FEE08315), T7 = HYBD_K(0x3F4344D8F2F26501), T8 = HYBD_K(0x3F3026F71A8D1068),
                     T9 = HYBD_K(0x3F147E88A03792A6), T10 = HYBD_K(0x3F12B80F32F0A7E9), T11 = HYBD_K(0xBEF375CBDB605373),
                     T12 = HYBD_K(0x3EFB2A7074BF7AD4);
    const D one = HYBD_K(0x3FF0000000000000), two = HYBD_K(0x4000000000000000);
    const D pio4 = HYBD_K(0x3FE921FB54442D18), pio4lo = HYBD_K(0x3C81A62633145C07);
    int hx = HYBD_HI(x);
    int ix = hx & 0x7FFFFFFF;
    bool big = ix >= 0x3FE59428;                   // |x| >= 0.6744: tan(pi/4 - x) is evaluated instead
    if (big) {
        if (hx < 0) { x = -x; y = -y; }
        D z = pio4 - x;
        D w = pio4lo - y;
        x = z + w;
        y = D::from_bits(0UL);
    }
    D z = x * x;
    D w = z * z;
    D r = T1 + w * (T3 + w * (T5 + w * (T7 + w * (T9 + w * T11))));
    D v = z * (T2 + w * (T4 + w * (T6 + w * (T8 + w * (T10 + w * T12)))));
    D s = z * x;
    r = y + z * (s * (r + v) + y);
    r = r + T0 * s;
    w = x + r;
    if (big) {
        v = D(iy);
        D t = v - two * (x - (w * w / (w + v) - r));
        return (hx >> 30) & 2 ? -t : t;
    }
    if (iy == 1) return w;
    // -1 / (x + r), accurately
    z = HYBD_CLEAR_LO(w);
    v = r - (z - x);                               // z + v = r + x
    D a = -one / w;
    D t = HYBD_CLEAR_LO(a);
    s = one + t * z;
    return t + a * (s + t * v);
}

template <class D, metal::enable_if_t<metal::is_same_v<D, hyb_double>, int> = 0>
inline D sin(D x) {
    int ix = HYBD_HI(x) & 0x7FFFFFFF;
    if (ix <= 0x3FE921FB) {                        // |x| ~<= pi/4
        if (ix < 0x3E500000) return x;             // |x| < 2^-26
        return hybd_kernel_sin(x, D::from_bits(0UL), 0);
    }
    if (ix >= 0x7FF00000) return x - x;            // NaN
    D y0, y1;
    switch (hybd_reduce_pio2(x, y0, y1)) {
        case 0: return hybd_kernel_sin(y0, y1, 1);
        case 1: return hybd_kernel_cos(y0, y1);
        case 2: return -hybd_kernel_sin(y0, y1, 1);
        default: return -hybd_kernel_cos(y0, y1);
    }
}

template <class D, metal::enable_if_t<metal::is_same_v<D, hyb_double>, int> = 0>
inline D cos(D x) {
    int ix = HYBD_HI(x) & 0x7FFFFFFF;
    if (ix <= 0x3FE921FB) {
        if (ix < 0x3E46A09E) return HYBD_K(0x3FF0000000000000);   // |x| < 2^-27 sqrt(2)
        return hybd_kernel_cos(x, D::from_bits(0UL));
    }
    if (ix >= 0x7FF00000) return x - x;
    D y0, y1;
    switch (hybd_reduce_pio2(x, y0, y1)) {
        case 0: return hybd_kernel_cos(y0, y1);
        case 1: return -hybd_kernel_sin(y0, y1, 1);
        case 2: return -hybd_kernel_cos(y0, y1);
        default: return hybd_kernel_sin(y0, y1, 1);
    }
}

template <class D, metal::enable_if_t<metal::is_same_v<D, hyb_double>, int> = 0>
inline D tan(D x) {
    int ix = HYBD_HI(x) & 0x7FFFFFFF;
    if (ix <= 0x3FE921FB) {
        if (ix < 0x3E400000) return x;             // |x| < 2^-27
        return hybd_kernel_tan(x, D::from_bits(0UL), 1);
    }
    if (ix >= 0x7FF00000) return x - x;
    D y0, y1;
    int n = hybd_reduce_pio2(x, y0, y1);
    return hybd_kernel_tan(y0, y1, 1 - ((n & 1) << 1));
}

// the rational approximation of asin and acos, p(t) / q(t)
template <class D>
static inline D hybd_asin_r(D t) {
    const D pS0 = HYBD_K(0x3FC5555555555555), pS1 = HYBD_K(0xBFD4D61203EB6F7D), pS2 = HYBD_K(0x3FC9C1550E884455),
                     pS3 = HYBD_K(0xBFA48228B5688F3B), pS4 = HYBD_K(0x3F49EFE07501B288), pS5 = HYBD_K(0x3F023DE10DFDF709),
                     qS1 = HYBD_K(0xC0033A271C8A2D4B), qS2 = HYBD_K(0x40002AE59C598AC8), qS3 = HYBD_K(0xBFE6066C1B8D0159),
                     qS4 = HYBD_K(0x3FB3B8C5B12E9282);
    D p = t * (pS0 + t * (pS1 + t * (pS2 + t * (pS3 + t * (pS4 + t * pS5)))));
    D q = HYBD_K(0x3FF0000000000000) + t * (qS1 + t * (qS2 + t * (qS3 + t * qS4)));
    return p / q;
}

template <class D, metal::enable_if_t<metal::is_same_v<D, hyb_double>, int> = 0>
inline D asin(D x) {
    const D one = HYBD_K(0x3FF0000000000000), two = HYBD_K(0x4000000000000000), one_half = HYBD_K(0x3FE0000000000000);
    const D pio2_hi = HYBD_K(0x3FF921FB54442D18), pio2_lo = HYBD_K(0x3C91A62633145C07),
                     pio4_hi = HYBD_K(0x3FE921FB54442D18);
    int hx = HYBD_HI(x);
    int ix = hx & 0x7FFFFFFF;
    if (ix >= 0x3FF00000) {                        // |x| >= 1
        if (((ix - 0x3FF00000) | (int)HYBD_LO(x)) == 0) return x * pio2_hi + x * pio2_lo;   // asin(+-1) = +-pi/2
        return (x - x) / (x - x);                  // NaN
    }
    if (ix < 0x3FE00000) {                         // |x| < 0.5
        if (ix < 0x3E500000) return x;             // |x| < 2^-26
        return x + x * hybd_asin_r(x * x);
    }
    D w = one - fabs(x);
    D t = w * one_half;
    D r = hybd_asin_r(t);
    D s = sqrt(t);
    if (ix >= 0x3FEF3333) {                        // |x| > 0.975
        t = pio2_hi - (two * (s + s * r) - pio2_lo);
    } else {
        w = HYBD_CLEAR_LO(s);
        D c = (t - w * w) / (s + w);
        D p = two * s * r - (pio2_lo - two * c);
        D q = pio4_hi - two * w;
        t = pio4_hi - (p - q);
    }
    return hx > 0 ? t : -t;
}

template <class D, metal::enable_if_t<metal::is_same_v<D, hyb_double>, int> = 0>
inline D acos(D x) {
    const D one = HYBD_K(0x3FF0000000000000), two = HYBD_K(0x4000000000000000), one_half = HYBD_K(0x3FE0000000000000);
    const D pi = HYBD_K(0x400921FB54442D18), pio2_hi = HYBD_K(0x3FF921FB54442D18), pio2_lo = HYBD_K(0x3C91A62633145C07);
    int hx = HYBD_HI(x);
    int ix = hx & 0x7FFFFFFF;
    if (ix >= 0x3FF00000) {                        // |x| >= 1
        if (((ix - 0x3FF00000) | (int)HYBD_LO(x)) == 0)
            return hx > 0 ? D::from_bits(0UL) : pi + two * pio2_lo;   // acos(1) = 0, acos(-1) = pi
        return (x - x) / (x - x);                  // NaN
    }
    if (ix < 0x3FE00000) {                         // |x| < 0.5
        if (ix <= 0x3C600000) return pio2_hi + pio2_lo;   // |x| < 2^-57
        return pio2_hi - (x - (pio2_lo - x * hybd_asin_r(x * x)));
    }
    if (hx < 0) {                                  // x < -0.5
        D z = (one + x) * one_half;
        D s = sqrt(z);
        D w = hybd_asin_r(z) * s - pio2_lo;
        return pi - two * (s + w);
    }
    D z = (one - x) * one_half;               // x > 0.5
    D s = sqrt(z);
    D df = HYBD_CLEAR_LO(s);
    D c = (z - df * df) / (s + df);
    D w = hybd_asin_r(z) * s + c;
    return two * (df + w);
}

template <class D, metal::enable_if_t<metal::is_same_v<D, hyb_double>, int> = 0>
inline D atan(D x) {
    const D aT0 = HYBD_K(0x3FD555555555550D), aT1 = HYBD_K(0xBFC999999998EBC4), aT2 = HYBD_K(0x3FC24924920083FF),
                     aT3 = HYBD_K(0xBFBC71C6FE231671), aT4 = HYBD_K(0x3FB745CDC54C206E), aT5 = HYBD_K(0xBFB3B0F2AF749A6D),
                     aT6 = HYBD_K(0x3FB10D66A0D03D51), aT7 = HYBD_K(0xBFADDE2D52DEFD9A), aT8 = HYBD_K(0x3FA97B4B24760DEB),
                     aT9 = HYBD_K(0xBFA2B4442C6A6C2F), aT10 = HYBD_K(0x3F90AD3AE322DA11);
    const D one = HYBD_K(0x3FF0000000000000), two = HYBD_K(0x4000000000000000), onehalf = HYBD_K(0x3FF8000000000000);
    int hx = HYBD_HI(x);
    int ix = hx & 0x7FFFFFFF;
    D hi, lo;                             // atan of the point x is reduced around
    int id;
    if (ix >= 0x44100000) {                        // |x| >= 2^66
        if (hybd_isnan(x.u)) return x + x;
        D r = HYBD_K(0x3FF921FB54442D18) + HYBD_K(0x3C91A62633145C07);
        return hx > 0 ? r : -r;
    }
    if (ix < 0x3FDC0000) {                         // |x| < 0.4375
        if (ix < 0x3E400000) return x;             // |x| < 2^-27
        id = -1;
    } else {
        x = fabs(x);
        if (ix < 0x3FF30000) {                     // |x| < 1.1875
            if (ix < 0x3FE60000) { id = 0; x = (two * x - one) / (two + x); }      // 7/16 <= |x| < 11/16
            else { id = 1; x = (x - one) / (x + one); }                            // 11/16 <= |x| < 19/16
        } else {
            if (ix < 0x40038000) { id = 2; x = (x - onehalf) / (one + onehalf * x); }   // |x| < 2.4375
            else { id = 3; x = -one / x; }                                         // 2.4375 <= |x| < 2^66
        }
    }
    D z = x * x;
    D w = z * z;
    D s1 = z * (aT0 + w * (aT2 + w * (aT4 + w * (aT6 + w * (aT8 + w * aT10)))));
    D s2 = w * (aT1 + w * (aT3 + w * (aT5 + w * (aT7 + w * aT9))));
    if (id < 0) return x - x * (s1 + s2);
    switch (id) {
        case 0: hi = HYBD_K(0x3FDDAC670561BB4F); lo = HYBD_K(0x3C7A2B7F222F65E2); break;   // atan(0.5)
        case 1: hi = HYBD_K(0x3FE921FB54442D18); lo = HYBD_K(0x3C81A62633145C07); break;   // atan(1)
        case 2: hi = HYBD_K(0x3FEF730BD281F69B); lo = HYBD_K(0x3C7007887AF0CBBD); break;   // atan(1.5)
        default: hi = HYBD_K(0x3FF921FB54442D18); lo = HYBD_K(0x3C91A62633145C07); break;  // atan(inf)
    }
    z = hi - ((x * (s1 + s2) - lo) - x);
    return hx < 0 ? -z : z;
}

template <class D, metal::enable_if_t<metal::is_same_v<D, hyb_double>, int> = 0>
inline D atan2(D y, D x) {
    const D pi_o_4 = HYBD_K(0x3FE921FB54442D18), pi_o_2 = HYBD_K(0x3FF921FB54442D18),
                     pi = HYBD_K(0x400921FB54442D18), pi_lo = HYBD_K(0x3CA1A62633145C07),
                     three_pi_o_4 = HYBD_K(0x4002D97C7F3321D2);
    if (hybd_isnan(x.u) || hybd_isnan(y.u)) return x + y;
    int hx = HYBD_HI(x), hy = HYBD_HI(y);
    int ix = hx & 0x7FFFFFFF, iy = hy & 0x7FFFFFFF;
    uint lx = HYBD_LO(x), ly = HYBD_LO(y);
    if (x.u == 0x3FF0000000000000UL) return atan(y);   // x = 1
    int m = ((hy >> 31) & 1) | ((hx >> 30) & 2);   // 2 sign(x) + sign(y)
    if ((iy | (int)ly) == 0) {                     // y = 0
        switch (m) {
            case 0: case 1: return y;              // atan(+-0, +anything) = +-0
            case 2: return pi;                     // atan(+0, -anything) = pi
            default: return -pi;                   // atan(-0, -anything) = -pi
        }
    }
    if ((ix | (int)lx) == 0) return hy < 0 ? -pi_o_2 : pi_o_2;   // x = 0
    if (ix == 0x7FF00000) {                        // x = +-inf
        if (iy == 0x7FF00000) {
            switch (m) {
                case 0: return pi_o_4;
                case 1: return -pi_o_4;
                case 2: return three_pi_o_4;
                default: return -three_pi_o_4;
            }
        }
        switch (m) {
            case 0: return D::from_bits(0UL);
            case 1: return D::from_bits(0x8000000000000000UL);
            case 2: return pi;
            default: return -pi;
        }
    }
    if (iy == 0x7FF00000) return hy < 0 ? -pi_o_2 : pi_o_2;   // y = +-inf
    int k = (iy - ix) >> 20;
    D z;
    if (k > 60) {                                  // |y / x| > 2^60
        z = pi_o_2 + HYBD_K(0x3FE0000000000000) * pi_lo;
        m &= 1;
    } else if (hx < 0 && k < -60) {                // 0 > |y| / x > -2^-60
        z = D::from_bits(0UL);
    } else {
        z = atan(fabs(y / x));
    }
    switch (m) {
        case 0: return z;                          // atan(+, +)
        case 1: return -z;                         // atan(-, +)
        case 2: return pi - (z - pi_lo);           // atan(+, -)
        default: return (z - pi_lo) - pi;          // atan(-, -)
    }
}

template <class D>
static inline D hybd_expm1(D x) {
    const D one = HYBD_K(0x3FF0000000000000), one_half = HYBD_K(0x3FE0000000000000), two = HYBD_K(0x4000000000000000);
    const D o_threshold = HYBD_K(0x40862E42FEFA39EF), ln2_hi = HYBD_K(0x3FE62E42FEE00000),
                     ln2_lo = HYBD_K(0x3DEA39EF35793C76), invln2 = HYBD_K(0x3FF71547652B82FE);
    const D Q1 = HYBD_K(0xBFA11111111110F4), Q2 = HYBD_K(0x3F5A01A019FE5585), Q3 = HYBD_K(0xBF14CE199EAADBB7),
                     Q4 = HYBD_K(0x3ED0CFCA86E65239), Q5 = HYBD_K(0xBE8AFDB76E09C32D);
    uint hx = (uint)(x.u >> 32);
    uint xsb = hx & 0x80000000u;
    hx &= 0x7FFFFFFFu;
    if (hx >= 0x4043687Au) {                       // |x| >= 56 ln2
        if (hx >= 0x40862E42u) {                   // |x| >= 709.78...
            if (hx >= 0x7FF00000u) {
                if (hybd_isnan(x.u)) return x + x;
                return xsb == 0u ? x : -one;       // expm1(+-inf) = inf, -1
            }
            if (x > o_threshold) return HYBD_K(0x7FF0000000000000);   // overflow
        }
        if (xsb != 0u) return -one;                // x < -56 ln2
    }
    D hi, lo, c = D::from_bits(0UL);
    int k;
    if (hx > 0x3FD62E42u) {                        // |x| > ln2 / 2
        if (hx < 0x3FF0A2B2u) {                    // and < 3 ln2 / 2
            if (xsb == 0u) { hi = x - ln2_hi; lo = ln2_lo; k = 1; }
            else { hi = x + ln2_hi; lo = -ln2_lo; k = -1; }
        } else {
            k = hybd_to_int((invln2 * x + (xsb == 0u ? one_half : -one_half)).u);
            D t = D(k);
            hi = x - t * ln2_hi;                   // exact
            lo = t * ln2_lo;
        }
        x = hi - lo;
        c = (hi - x) - lo;
    } else if (hx < 0x3C900000u) {                 // |x| < 2^-54
        return x;
    } else {
        k = 0;
    }
    D hfx = one_half * x;
    D hxs = x * hfx;
    D r1 = one + hxs * (Q1 + hxs * (Q2 + hxs * (Q3 + hxs * (Q4 + hxs * Q5))));
    D t = HYBD_K(0x4008000000000000) - r1 * hfx;
    D e = hxs * ((r1 - t) / (HYBD_K(0x4018000000000000) - x * t));
    if (k == 0) return x - (x * e - hxs);
    e = x * (e - c) - c;
    e = e - hxs;
    if (k == -1) return one_half * (x - e) - one_half;
    if (k == 1) {
        if (x < HYBD_K(0xBFD0000000000000)) return -two * (e - (x + one_half));   // x < -0.25
        return one + two * (x - e);
    }
    D twopk = D::from_bits((ulong)(0x3FF + k) << 52);   // 2^k, for k <= 1023
    if (k <= -2 || k > 56) {                       // exp(x) - 1 is then exp(x) and 1 rounded
        D y = one - (e - x);
        if (k == 1024) y = y * two * HYBD_K(0x7FE0000000000000);
        else y = y * twopk;
        return y - one;
    }
    D y;
    if (k < 20) {
        t = D::from_bits((ulong)(uint)(0x3FF00000 - (0x200000 >> k)) << 32);   // 1 - 2^-k
        y = t - (e - x);
        y = y * twopk;
    } else {
        t = D::from_bits((ulong)(uint)((0x3FF - k) << 20) << 32);               // 2^-k
        y = x - (e + t);
        y = y + one;
        y = y * twopk;
    }
    return y;
}

template <class D, metal::enable_if_t<metal::is_same_v<D, hyb_double>, int> = 0>
inline D sinh(D x) {
    const D one = HYBD_K(0x3FF0000000000000), two = HYBD_K(0x4000000000000000);
    int jx = HYBD_HI(x);
    int ix = jx & 0x7FFFFFFF;
    if (ix >= 0x7FF00000) return x + x;            // inf or NaN
    D h = HYBD_K(0x3FE0000000000000);
    if (jx < 0) h = -h;
    if (ix < 0x40360000) {                         // |x| < 22: sign(x) (E + E / (E + 1)) / 2, E = expm1(|x|)
        if (ix < 0x3E300000) return x;             // |x| < 2^-28
        D t = hybd_expm1(fabs(x));
        if (ix < 0x3FF00000) return h * (two * t - t * t / (t + one));
        return h * (t + t / (t + one));
    }
    if (ix < 0x40862E42) return h * exp(fabs(x));  // |x| in [22, log(maxdouble)]
    if ((x.u & 0x7FFFFFFFFFFFFFFFUL) <= 0x408633CE8FB9F87DUL) {   // up to the overflow threshold
        D w = exp(HYBD_K(0x3FE0000000000000) * fabs(x));
        D t = h * w;
        return t * w;
    }
    return x * HYBD_K(0x7FE0000000000000);         // overflow: x 2^1023
}

template <class D, metal::enable_if_t<metal::is_same_v<D, hyb_double>, int> = 0>
inline D cosh(D x) {
    const D one = HYBD_K(0x3FF0000000000000), one_half = HYBD_K(0x3FE0000000000000);
    int ix = HYBD_HI(x) & 0x7FFFFFFF;
    if (ix >= 0x7FF00000) return x * x;            // inf or NaN
    if (ix < 0x3FD62E43) {                         // |x| in [0, ln2 / 2]: 1 + expm1(|x|)^2 / (2 exp(|x|))
        D t = hybd_expm1(fabs(x));
        D w = one + t;
        if (ix < 0x3C800000) return w;             // cosh(tiny) = 1
        return one + (t * t) / (w + w);
    }
    if (ix < 0x40360000) {                         // |x| in [ln2 / 2, 22]: (exp(|x|) + 1 / exp(|x|)) / 2
        D t = exp(fabs(x));
        return one_half * t + one_half / t;
    }
    if (ix < 0x40862E42) return one_half * exp(fabs(x));   // |x| in [22, log(maxdouble)]
    if ((x.u & 0x7FFFFFFFFFFFFFFFUL) <= 0x408633CE8FB9F87DUL) {
        D w = exp(one_half * fabs(x));
        D t = one_half * w;
        return t * w;
    }
    return HYBD_K(0x7FF0000000000000);             // overflow
}

template <class D, metal::enable_if_t<metal::is_same_v<D, hyb_double>, int> = 0>
inline D tanh(D x) {
    const D one = HYBD_K(0x3FF0000000000000), two = HYBD_K(0x4000000000000000);
    int jx = HYBD_HI(x);
    int ix = jx & 0x7FFFFFFF;
    if (ix >= 0x7FF00000) {                        // tanh(+-inf) = +-1, tanh(NaN) = NaN
        if (jx >= 0) return one / x + one;
        return one / x - one;
    }
    D z;
    if (ix < 0x40360000) {                         // |x| < 22
        if (ix < 0x3E300000) return x;             // |x| < 2^-28
        if (ix >= 0x3FF00000) {                    // |x| >= 1
            D t = hybd_expm1(two * fabs(x));
            z = one - two / (t + two);
        } else {
            D t = hybd_expm1(-two * fabs(x));
            z = -t / (t + two);
        }
    } else {
        z = one;                                   // |x| >= 22: 1 - tiny rounds to 1
    }
    return jx >= 0 ? z : -z;
}

template <class D, metal::enable_if_t<metal::is_same_v<D, hyb_double>, int> = 0>
inline D expm1(D x) { return hybd_expm1(x); }

// ---- fdlibm's erf and erfc (s_erf.c), on hyb_double ----------------------------------------------------------
// The rational approximations of FreeBSD msun's s_erf.c, within 1 ulp. Each interval of |x| has its own
// coefficients; above 1.25 the result is exp(-x^2 - 0.5625 + R/S) / x, with x^2 split as z^2 + (z - x)(z + x),
// z being x with its low word cleared, so that exp sees -z^2 exactly. Where fdlibm returns 1 - tiny or tiny * tiny,
// to raise the inexact and underflow flags, hyb_double has no flags and returns the rounded value.
template <class D>
static inline D hybd_erf_tail(D x, int ix, bool erfc_side) {   // exp(-x^2 - 0.5625 + R/S) / x, x = |x| in [1.25, 28)
    const D one = HYBD_K(0x3FF0000000000000);
    const D ra0 = HYBD_K(0xBF843412600D6435), ra1 = HYBD_K(0xBFE63416E4BA7360), ra2 = HYBD_K(0xC0251E0441B0E726),
        ra3 = HYBD_K(0xC04F300AE4CBA38D), ra4 = HYBD_K(0xC0644CB184282266), ra5 = HYBD_K(0xC067135CEBCCABB2),
        ra6 = HYBD_K(0xC054526557E4D2F2), ra7 = HYBD_K(0xC023A0EFC69AC25C), sa1 = HYBD_K(0x4033A6B9BD707687),
        sa2 = HYBD_K(0x4061350C526AE721), sa3 = HYBD_K(0x407B290DD58A1A71), sa4 = HYBD_K(0x40842B1921EC2868),
        sa5 = HYBD_K(0x407AD02157700314), sa6 = HYBD_K(0x405B28A3EE48AE2C), sa7 = HYBD_K(0x401A47EF8E484A93),
        sa8 = HYBD_K(0xBFAEEFF2EE749A62);
    const D rb0 = HYBD_K(0xBF84341239E86F4A), rb1 = HYBD_K(0xBFE993BA70C285DE), rb2 = HYBD_K(0xC031C209555F995A),
        rb3 = HYBD_K(0xC064145D43C5ED98), rb4 = HYBD_K(0xC083EC881375F228), rb5 = HYBD_K(0xC09004616A2E5992),
        rb6 = HYBD_K(0xC07E384E9BDC383F), sb1 = HYBD_K(0x403E568B261D5190), sb2 = HYBD_K(0x40745CAE221B9F0A),
        sb3 = HYBD_K(0x409802EB189D5118), sb4 = HYBD_K(0x40A8FFB7688C246A), sb5 = HYBD_K(0x40A3F219CEDF3BE6),
        sb6 = HYBD_K(0x407DA874E79FE763), sb7 = HYBD_K(0xC03670E242712D62);
    D s = one / (x * x);
    D R, S;
    if (ix < (erfc_side ? 0x4006DB6D : 0x4006DB6E)) {   // |x| < 1 / 0.35
        R = ra0 + s * (ra1 + s * (ra2 + s * (ra3 + s * (ra4 + s * (ra5 + s * (ra6 + s * ra7))))));
        S = one + s * (sa1 + s * (sa2 + s * (sa3 + s * (sa4 + s * (sa5 + s * (sa6 + s * (sa7 + s * sa8)))))));
    } else {
        R = rb0 + s * (rb1 + s * (rb2 + s * (rb3 + s * (rb4 + s * (rb5 + s * rb6)))));
        S = one + s * (sb1 + s * (sb2 + s * (sb3 + s * (sb4 + s * (sb5 + s * (sb6 + s * sb7))))));
    }
    D z = HYBD_CLEAR_LO(x);
    D r = exp(-z * z - HYBD_K(0x3FE2000000000000)) * exp((z - x) * (z + x) + R / S);
    return r / x;
}

template <class D>
static inline D hybd_erf_small(D x) {                // x y with erf(x) = x + x y, for |x| < 0.84375
    const D one = HYBD_K(0x3FF0000000000000);
    const D pp0 = HYBD_K(0x3FC06EBA8214DB68), pp1 = HYBD_K(0xBFD4CD7D691CB913), pp2 = HYBD_K(0xBF9D2A51DBD7194F),
        pp3 = HYBD_K(0xBF77A291236668E4), pp4 = HYBD_K(0xBEF8EAD6120016AC), qq1 = HYBD_K(0x3FD97779CDDADC09),
        qq2 = HYBD_K(0x3FB0A54C5536CEBA), qq3 = HYBD_K(0x3F74D022C4D36B0F), qq4 = HYBD_K(0x3F215DC9221C1A10),
        qq5 = HYBD_K(0xBED09C4342A26120);
    D z = x * x;
    D r = pp0 + z * (pp1 + z * (pp2 + z * (pp3 + z * pp4)));
    D s = one + z * (qq1 + z * (qq2 + z * (qq3 + z * (qq4 + z * qq5))));
    return x * (r / s);
}

template <class D>
static inline D hybd_erf_mid(D x) {                  // P / Q, erf(|x|) being erx + P / Q, for |x| in [0.84375, 1.25)
    const D one = HYBD_K(0x3FF0000000000000);
    const D pa0 = HYBD_K(0xBF6359B8BEF77538), pa1 = HYBD_K(0x3FDA8D00AD92B34D), pa2 = HYBD_K(0xBFD7D240FBB8C3F1),
        pa3 = HYBD_K(0x3FD45FCA805120E4), pa4 = HYBD_K(0xBFBC63983D3E28EC), pa5 = HYBD_K(0x3FA22A36599795EB),
        pa6 = HYBD_K(0xBF61BF380A96073F), qa1 = HYBD_K(0x3FBB3E6618EEE323), qa2 = HYBD_K(0x3FE14AF092EB6F33),
        qa3 = HYBD_K(0x3FB2635CD99FE9A7), qa4 = HYBD_K(0x3FC02660E763351F), qa5 = HYBD_K(0x3F8BEDC26B51DD1C),
        qa6 = HYBD_K(0x3F888B545735151D);
    D s = fabs(x) - one;
    D P = pa0 + s * (pa1 + s * (pa2 + s * (pa3 + s * (pa4 + s * (pa5 + s * pa6)))));
    D Q = one + s * (qa1 + s * (qa2 + s * (qa3 + s * (qa4 + s * (qa5 + s * qa6)))));
    return P / Q;
}

template <class D, metal::enable_if_t<metal::is_same_v<D, hyb_double>, int> = 0>
inline D erf(D x) {
    const D one = HYBD_K(0x3FF0000000000000);
    const D erx = HYBD_K(0x3FEB0AC160000000), efx = HYBD_K(0x3FC06EBA8214DB69), efx8 = HYBD_K(0x3FF06EBA8214DB69);
    int hx = HYBD_HI(x);
    int ix = hx & 0x7FFFFFFF;
    if (ix >= 0x7FF00000) return (hx < 0 ? -one : one) + one / x;   // erf(+-inf) = +-1, erf(NaN) = NaN
    if (ix < 0x3FEB0000) {                         // |x| < 0.84375
        if (ix < 0x3E300000) {                     // |x| < 2^-28
            if (ix < 0x00800000) return (HYBD_K(0x4020000000000000) * x + efx8 * x) * HYBD_K(0x3FC0000000000000);
            return x + efx * x;
        }
        return x + hybd_erf_small(x);
    }
    if (ix < 0x3FF40000) {                         // |x| < 1.25
        D pq = hybd_erf_mid(x);
        return hx >= 0 ? erx + pq : -erx - pq;
    }
    if (ix >= 0x40180000) return hx >= 0 ? one : -one;   // |x| >= 6: 1 - tiny rounds to 1
    D r = hybd_erf_tail(fabs(x), ix, false);
    return hx >= 0 ? one - r : r - one;
}

template <class D, metal::enable_if_t<metal::is_same_v<D, hyb_double>, int> = 0>
inline D erfc(D x) {
    const D one = HYBD_K(0x3FF0000000000000), two = HYBD_K(0x4000000000000000);
    const D one_half = HYBD_K(0x3FE0000000000000);
    const D erx = HYBD_K(0x3FEB0AC160000000);
    int hx = HYBD_HI(x);
    int ix = hx & 0x7FFFFFFF;
    if (ix >= 0x7FF00000) return (hx < 0 ? two : D::from_bits(0UL)) + one / x;   // erfc(+inf) = 0, erfc(-inf) = 2
    if (ix < 0x3FEB0000) {                         // |x| < 0.84375
        if (ix < 0x3C700000) return one - x;       // |x| < 2^-56
        D xy = hybd_erf_small(x);
        if (hx < 0x3FD00000) return one - (x + xy);   // x < 1/4
        return one_half - (xy + (x - one_half));
    }
    if (ix < 0x3FF40000) {                         // |x| < 1.25
        D pq = hybd_erf_mid(x);
        return hx >= 0 ? (one - erx) - pq : one + (erx + pq);
    }
    if (ix < 0x403C0000) {                         // |x| < 28
        if (hx < 0 && ix >= 0x40180000) return two;   // x <= -6: 2 - tiny rounds to 2
        D r = hybd_erf_tail(fabs(x), ix, true);
        return hx > 0 ? r : two - r;
    }
    return hx > 0 ? D::from_bits(0UL) : two;       // tiny * tiny underflows to 0, 2 - tiny rounds to 2
}

#undef HYBD_CLEAR_LO
#undef HYBD_LO
#undef HYBD_HI
#undef HYBD_K
// ---- end of fdlibm's trigonometric and hyperbolic functions -------------------------------------------------

// Double.IsNaN & co. (hybridizer.metal.builtins)
namespace hybridizer {
    inline bool is_nan(hyb_double x)               { return hybd_isnan(x.u); }
    inline bool is_infinity(hyb_double x)          { return (x.u & 0x7FFFFFFFFFFFFFFFUL) == 0x7FF0000000000000UL; }
    inline bool is_positive_infinity(hyb_double x) { return x.u == 0x7FF0000000000000UL; }
    inline bool is_negative_infinity(hyb_double x) { return x.u == 0xFFF0000000000000UL; }
    inline bool is_finite(hyb_double x)            { return HYBD_EXP(x.u) != 0x7FF; }
    inline bool is_normal(hyb_double x)            { return HYBD_EXP(x.u) != 0x7FF && HYBD_EXP(x.u) != 0; }
    inline bool is_subnormal(hyb_double x)         { return HYBD_EXP(x.u) == 0 && HYBD_FRAC(x.u) != 0UL; }
    inline bool is_negative(hyb_double x)          { return HYBD_SIGN(x.u) != 0u; }
    inline bool is_positive(hyb_double x)          { return HYBD_SIGN(x.u) == 0u; }
    inline bool is_real_number(hyb_double x)       { return !hybd_isnan(x.u); }
    inline bool is_integer(hyb_double x)           { return HYBD_EXP(x.u) != 0x7FF && hybd_is_integral(x.u); }
    inline bool is_even_integer(hyb_double x)      { return is_integer(x) && (HYBD_EXP(x.u) - 0x3FF >= 53 || (hybd_to_long(fabs(x).u) & 1L) == 0L); }
    inline bool is_odd_integer(hyb_double x)       { return is_integer(x) && HYBD_EXP(x.u) - 0x3FF < 53 && (hybd_to_long(fabs(x).u) & 1L) != 0L; }
}

// Nan / Inf sentinels replacing hybridizer::nan<double>() from CUDA path
inline hyb_double hyb_double_nan()    { return hyb_double::from_bits(0x7FF8000000000000UL); }
inline hyb_double hyb_double_posinf() { return hyb_double::from_bits(0x7FF0000000000000UL); }
inline hyb_double hyb_double_neginf() { return hyb_double::from_bits(0xFFF0000000000000UL); }

// Mixed-type arithmetic and comparisons: any other arithmetic type converts to
// hyb_double first, as C++'s usual arithmetic conversions take it to double.
// One template per operator rather than an overload per type, which left
// long * hyb_double ambiguous between the int and the float overloads.
#define HYBD_MIXED(op, R) \
    template <typename A, metal::enable_if_t<metal::is_arithmetic_v<A>, int> = 0> \
    inline R operator op(A a, hyb_double b) { return hyb_double(a) op b; } \
    template <typename A, metal::enable_if_t<metal::is_arithmetic_v<A>, int> = 0> \
    inline R operator op(hyb_double a, A b) { return a op hyb_double(b); }
HYBD_MIXED(+, hyb_double)
HYBD_MIXED(-, hyb_double)
HYBD_MIXED(*, hyb_double)
HYBD_MIXED(/, hyb_double)
HYBD_MIXED(<, bool)
HYBD_MIXED(>, bool)
HYBD_MIXED(<=, bool)
HYBD_MIXED(>=, bool)
HYBD_MIXED(==, bool)
HYBD_MIXED(!=, bool)
#undef HYBD_MIXED

#pragma endregion  // fp64 emulation
