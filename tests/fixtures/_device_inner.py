# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""The third module in the chain, and one half of a name collision.

Three things live here, and all of them are about where a name resolves.

`INNER_OFFSET` is a module-level constant that exists only here. `offset_by`
reads it, a kernel reaches `offset_by` through _device_functions, and nothing
above this file has heard of the name. That is what makes it a test: a
constant nobody else defines cannot be resolved by accident.

`circumference` needs math, and is two levels down from the kernel. Pinning
each queued function's own module -- the commit that fixed a device function
imported from one other module -- was not enough for this one: a *function*
name was looked up in a snapshot of the kernel's module, so the chain stopped
one level up.

`scale` is deliberately the same name as _device_functions.scale, and a
different function. The device-function map used to be keyed by name, so
whichever of the two was transcoded first answered for both.
"""

import math

# Only here. coverage.py does not define it and must not start to.
INNER_OFFSET = 0.25


def offset_by(x):
    return x + INNER_OFFSET


def circumference(r):
    return 2.0 * math.pi * r


def scale(x):
    # Ten. The other scale multiplies by three.
    return x * 10.0
