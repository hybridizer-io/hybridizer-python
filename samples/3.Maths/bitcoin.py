# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Find the nonce for Bitcoin block 840,000 offline using a GPU.

Requires hybridizer-python >= 7.1.0 and NumPy.
Run python bitcoin.py --compare --seconds 10 to compare all three variants.
"""

import argparse
import hashlib
import math
import os
import struct
import sys
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from common import init, report, skip  # noqa: E402

import hybridizer  # noqa: E402
from hybridizer import blockDim, blockIdx, gridDim, parallel, threadIdx  # noqa: E402


# Serialized 80-byte header from https://www.blockchain.com/explorer/blocks/btc/840000
HEADER = bytes.fromhex(
    "00e05f2a"
    "ab948491071265ad552351d0ad625745668da54b017201000000000000000000"
    "4f89a5d73bd4d4887f25981fe81892ccafda10c27f52d6f3dd28183a7c411b03"
    "b7072366194203177d9863ea"  # timestamp, nBits, nonce
)
BLOCK_HASH = "0000000000000000000320283a032748cef8227873ff4872689bf23f1cda83a5"
TIMESTAMP, BITS, NONCE = struct.unpack_from("<3I", HEADER, 68)
TARGET = (BITS & 0x7FFFFF) << (8 * ((BITS >> 24) - 3))
THREADS = 128
BLOCKS = 16_384  # Same grid cap for all three variants.

# SHA-256 initial state and round constants (FIPS 180-4).
IV = (
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
)
K = (
    0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5, 0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
    0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3, 0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
    0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC, 0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
    0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7, 0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
    0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13, 0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
    0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3, 0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070,
    0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5, 0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
    0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208, 0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2,
)


def rotr(x, n):
    return ((x >> n) | (x << (32 - n))) & 0xFFFFFFFF


def compress(w: NDArray[np.uint32], state: NDArray[np.uint32], k: NDArray[np.uint32]):
    a = state[0]
    b = state[1]
    c = state[2]
    d = state[3]
    e = state[4]
    f = state[5]
    g = state[6]
    h = state[7]
    for r in range(64):
        j = r & 15
        if r >= 16:
            # Keep only the last 16 words of the message schedule.
            x = w[(r - 15) & 15]
            y = w[(r - 2) & 15]
            s0 = rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3)
            s1 = rotr(y, 17) ^ rotr(y, 19) ^ (y >> 10)
            z = w[(r - 7) & 15]
            w[j] = (w[j] + s0 + z + s1) & 0xFFFFFFFF
        sigma1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)
        choose = (e & f) ^ ((~e) & g)
        t1 = h + sigma1 + choose + k[r] + w[j]
        sigma0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)
        majority = (a & b) ^ (a & c) ^ (b & c)
        t2 = sigma0 + majority
        h = g
        g = f
        f = e
        e = (d + t1) & 0xFFFFFFFF
        d = c
        c = b
        b = a
        a = (t1 + t2) & 0xFFFFFFFF

    w[0] = (a + state[0]) & 0xFFFFFFFF
    w[1] = (b + state[1]) & 0xFFFFFFFF
    w[2] = (c + state[2]) & 0xFFFFFFFF
    w[3] = (d + state[3]) & 0xFFFFFFFF
    w[4] = (e + state[4]) & 0xFFFFFFFF
    w[5] = (f + state[5]) & 0xFFFFFFFF
    w[6] = (g + state[6]) & 0xFFFFFFFF
    w[7] = (h + state[7]) & 0xFFFFFFFF
    return w[7]


def check_nonce(offset, tail: NDArray[np.uint32], midstate: NDArray[np.uint32],
                iv: NDArray[np.uint32], k: NDArray[np.uint32], result: NDArray[np.uint32]):
    # Keep the 16-word schedule in scalars so the compiler can use
    # registers. Each iteration now handles one nonce without a scratch array.
    nonce = tail[3] + int(offset)
    hi = ((nonce & 0xFF) << 24) | ((nonce & 0xFF00) << 8)
    lo = ((nonce >> 8) & 0xFF00) | (nonce >> 24)
    w0, w1, w2, w3 = tail[0], tail[1], tail[2], hi | lo
    w4 = 0x80000000
    w5, w6, w7, w8, w9 = 0, 0, 0, 0, 0
    w10, w11, w12, w13, w14 = 0, 0, 0, 0, 0
    w15 = 640  # 80-byte header
    a, b, c, d = midstate[0], midstate[1], midstate[2], midstate[3]
    e, f, g, h = midstate[4], midstate[5], midstate[6], midstate[7]

    for stage in range(2):
        # Eight rounds per group lets the compiler unroll the inner loop.
        for start in range(0, 64, 8):
            for j in range(8):
                r = start + j
                # Repeat the word in both halves of a 64-bit integer.
                # Right shifts then give rotations in the low 32 bits.
                doubled = e | (e << 32)
                sigma1 = ((doubled >> 6) ^ (doubled >> 11) ^ (doubled >> 25)) & 0xFFFFFFFF
                choose = (e & f) ^ ((~e) & g)
                t1 = h + sigma1 + choose + k[r] + w0
                doubled = a | (a << 32)
                sigma0 = ((doubled >> 2) ^ (doubled >> 13) ^ (doubled >> 22)) & 0xFFFFFFFF
                majority = (a & b) ^ (a & c) ^ (b & c)
                t2 = sigma0 + majority
                e, f, g, h = (d + t1) & 0xFFFFFFFF, e, f, g
                a, b, c, d = (t1 + t2) & 0xFFFFFFFF, a, b, c

                # Consume W[r] and append W[r + 16] to the sliding window.
                doubled = w1 | (w1 << 32)
                s0 = ((doubled >> 7) ^ (doubled >> 18) ^ (w1 >> 3)) & 0xFFFFFFFF
                doubled = w14 | (w14 << 32)
                s1 = ((doubled >> 17) ^ (doubled >> 19) ^ (w14 >> 10)) & 0xFFFFFFFF
                next_word = (w0 + s0 + w9 + s1) & 0xFFFFFFFF
                w0, w1, w2, w3, w4, w5, w6, w7 = w1, w2, w3, w4, w5, w6, w7, w8
                w8, w9, w10, w11, w12, w13, w14, w15 = w9, w10, w11, w12, w13, w14, w15, next_word

        if stage == 0:
            # The first digest becomes the padded input to the second SHA-256.
            w0 = (a + midstate[0]) & 0xFFFFFFFF
            w1 = (b + midstate[1]) & 0xFFFFFFFF
            w2 = (c + midstate[2]) & 0xFFFFFFFF
            w3 = (d + midstate[3]) & 0xFFFFFFFF
            w4 = (e + midstate[4]) & 0xFFFFFFFF
            w5 = (f + midstate[5]) & 0xFFFFFFFF
            w6 = (g + midstate[6]) & 0xFFFFFFFF
            w7 = (h + midstate[7]) & 0xFFFFFFFF
            w8 = 0x80000000
            w9, w10, w11, w12, w13, w14 = 0, 0, 0, 0, 0, 0
            w15 = 256
            a, b, c, d = iv[0], iv[1], iv[2], iv[3]
            e, f, g, h = iv[4], iv[5], iv[6], iv[7]

    # The target requires at least 64 leading zero bits. The host checks all 256.
    high = (h + iv[7]) & 0xFFFFFFFF
    if high == 0 and ((g + iv[6]) & 0xFFFFFFFF) == 0:
        result[0] = nonce
        result[1] = (a + iv[0]) & 0xFFFFFFFF
        result[2] = (b + iv[1]) & 0xFFFFFFFF
        result[3] = (c + iv[2]) & 0xFFFFFFFF
        result[4] = (d + iv[3]) & 0xFFFFFFFF
        result[5] = (e + iv[4]) & 0xFFFFFFFF
        result[6] = (f + iv[5]) & 0xFFFFFFFF
        result[7] = (g + iv[6]) & 0xFFFFFFFF
        result[8] = high
    return high


def search(count: int, tail: NDArray[np.uint32], midstate: NDArray[np.uint32],
           iv: NDArray[np.uint32], k: NDArray[np.uint32], result: NDArray[np.uint32]):
    # Match the grid-stride loop generated by @parallel for large batches.
    offset = int(blockIdx.x * blockDim.x + threadIdx.x)
    stride = gridDim.x * blockDim.x
    while offset < count:
        check_nonce(offset, tail, midstate, iv, k, result)
        offset += stride


@parallel(threads=THREADS, blocks=BLOCKS)
def search_parallel(count: int, tail: NDArray[np.uint32], midstate: NDArray[np.uint32],
                    iv: NDArray[np.uint32], k: NDArray[np.uint32], result: NDArray[np.uint32]):
    for offset in range(count):
        check_nonce(offset, tail, midstate, iv, k, result)


def prepare_search(mode="explicit"):
    if mode == "parallel":
        launch = search_parallel.prepare().with_options(arrays="copy")
    else:
        # "lowered" launches exactly the code generated by @parallel, with
        # the same grid and transfers, via the low-level API.
        fn = search if mode == "explicit" else search_parallel.lowered
        kernel = hybridizer.compile(hybridizer.processfunction(fn))

        def launch(n, *args):
            blocks = min(BLOCKS, (n + THREADS - 1) // THREADS)
            hybridizer.launch(kernel, blocks, 1, 1, THREADS, 1, 1, 0, 0,
                              n, *args, arrays="copy")

    # All candidates share the first 64 bytes. Compress them just once on CPU.
    words = list(struct.unpack_from(">16I", HEADER))
    compress(words, IV, K)
    constants = [hybridizer.device_array(np.array(x, dtype=np.uint32))
                 for x in (words[:8], IV, K)]

    def run_batch(timestamp, start, count):
        prefix = HEADER[64:68] + struct.pack("<II", timestamp, BITS)
        tail = np.array((*struct.unpack(">3I", prefix), start), dtype=np.uint32)
        result = np.zeros(9, dtype=np.uint32)
        launch(count, tail, *constants, result)
        if result.any():
            nonce = int(result[0])
            digest = struct.pack(">8I", *result[1:])
            header = HEADER[:64] + prefix + struct.pack("<I", nonce)
            reference = hashlib.sha256(hashlib.sha256(header).digest()).digest()
            if digest != reference or not start <= nonce < start + count:
                raise RuntimeError("GPU result failed CPU verification")
            if int.from_bytes(digest, "little") <= TARGET:
                return nonce, digest[::-1].hex()
        return None

    return run_batch


def calibrate(run_batch):
    # Short launches keep the display responsive. Let GPU clocks settle first.
    batch = 1 << 20
    while True:
        t0 = perf_counter()
        run_batch(TIMESTAMP, 0, batch)
        if perf_counter() - t0 >= 0.03 or batch >= 1 << 28:
            break
        batch *= 4
    t0 = perf_counter()
    for _ in range(8):
        run_batch(TIMESTAMP, 0, batch)
    return batch, 8 * batch / (perf_counter() - t0)


def replay(seconds, modes=("explicit",)):
    backend = init()
    if backend == "python":
        skip("bitcoin", "the search needs a GPU: the Python interpreter is far too slow")
    print(f"Bitcoin #840000 | {backend} | Compiling and calibrating...", flush=True)
    runners = {mode: prepare_search(mode) for mode in modes}
    # The slowest variant sets the target duration. All run the same batches.
    samples = [calibrate(run) for run in runners.values()]
    batch = min(size for size, _ in samples)
    rate = min(speed for _, speed in samples)

    # Count backwards from the solution. On very fast GPUs start with an
    # earlier timestamp, then advance it when the 32-bit nonce wraps.
    solution = (TIMESTAMP << 32) + NONCE
    if seconds * rate > solution + 1:
        raise ValueError("The requested duration exceeds the available search range")
    total = max(1, round(rate * seconds))
    first = solution - total + 1
    timestamp, start = divmod(first, 1 << 32)
    print(f"{total:,} attempts per variant | timestamp={timestamp}, starting nonce={start}",
          flush=True)
    elapsed = dict.fromkeys(modes, 0.0)
    order = modes
    next_report = 1
    done = 0
    while done < total:
        timestamp, start = divmod(first + done, 1 << 32)
        count = min(batch, total - done, (1 << 32) - start)
        expected = (NONCE, BLOCK_HASH) if done + count == total else None
        for mode in order:
            t0 = perf_counter()
            found = runners[mode](timestamp, start, count)
            elapsed[mode] += perf_counter() - t0
            if found != expected:
                raise RuntimeError(f"{mode}: expected {expected}, got {found}")
        # Rotate the launch order to distribute GPU clock variations.
        order = order[1:] + order[:1]
        done += count
        if sum(elapsed.values()) >= next_report and done < total:
            rates = " | ".join(f"{m} {done / t / 1e6:.1f} MH/s" for m, t in elapsed.items())
            print(f"  {done / total:5.1%} | {rates}", flush=True)
            next_report += 1

    for mode, duration in elapsed.items():
        print(f"{mode:9}  {duration:7.3f} s  {total / duration / 1e6:7.1f} MH/s")
    if len(modes) > 1:
        for baseline in ("explicit", "lowered"):
            delta = elapsed[baseline] / elapsed["parallel"] - 1
            print(f"@parallel throughput vs {baseline} = {delta:+.2%}")
    print(f"Nonce = {found[0]}\nHash = {found[1]}")
    return found, modes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--parallel", action="store_true", help="Run only the @parallel variant")
    variant.add_argument("--compare", action="store_true",
                         help="Compare the explicit kernel, @parallel, and a direct launch "
                              "of the generated kernel (lowered)")
    parser.add_argument("--seconds", type=float, default=10.0,
                        help="Target runtime for the slowest variant in seconds, excluding "
                             "compilation and calibration (default 10)")
    parser.add_argument("--source", action="store_true",
                        help="Also print the source generated for the GPU")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be a positive, finite number")
    if args.compare:
        modes = ("explicit", "parallel", "lowered")
    elif args.parallel:
        modes = ("parallel",)
    else:
        modes = ("explicit",)

    try:
        found, _ = replay(args.seconds, modes)
    except (RuntimeError, ValueError) as error:
        report("bitcoin", False, str(error))
    report("bitcoin", found == (NONCE, BLOCK_HASH),
           f"block 840000 nonce {found[0]}, hash checked on the CPU")
    if args.source:
        print(f"\n----- {init()} source generated for search_parallel -----")
        print(hybridizer.processfunction(search_parallel.lowered)["source"])


if __name__ == "__main__":
    main()
