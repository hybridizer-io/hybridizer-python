# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Device functions that live in a module of their own.

The point is what this module imports and the kernel's does not. A kernel in
coverage.py calls hypot2 below, and hypot2 needs math -- which only this file
imports.

Every device function a kernel calls is queued and transcoded inside
processfunction, where KernelGlobalsScope has pinned the *kernel's* globals. A
function imported from here has its own, so until each queued function pinned
its own module, hypot2's body looked for math in coverage.py and was refused
with a bare UNKNOWN_SYMBOL_TYPE. That is what any library of device helpers
would have hit.
"""

import math


def twice(x):
    """Needs nothing from this module, so it worked either way."""
    return x * 2.0


def hypot2(x, y):
    """Needs math -- which coverage.py imports as well, so this does not test
    where the name resolves. See the note above by_mid_factor."""
    return math.sqrt(x * x + y * y)


# --- a constant only this module has ---------------------------------------
#
# hypot2 above is a weaker test than it looks: coverage.py imports math too,
# so the kernel's module could resolve math.sqrt either way, and the case
# passes against the transcoder from before the commit that pinned each
# function's own module. Measured, not assumed. This is the honest version --
# a name nothing above this file defines.

MID_FACTOR = 11.0


def by_mid_factor(x):
    """Reads MID_FACTOR, which exists only in this module."""
    return x * MID_FACTOR


# --- and one module further down -------------------------------------------
#
# ring calls circumference, and from_inner reads a constant, both in
# _device_inner. The kernel reaches neither directly. Pinning each queued
# function's own module was not enough for this: a *function* name was looked
# up in a snapshot of the kernel's module, so the chain stopped one level up.

from _device_inner import circumference, offset_by


def ring(r):
    return circumference(r) + 1.0


def from_inner(x):
    return offset_by(x)


def scale(x):
    """Deliberately the same name as _device_inner.scale, and not it.

    Three, not ten. Keyed by name, the device-function map answered with
    whichever of the two was transcoded first -- for both of them.
    """
    return x * 3.0


def both_scales(x):
    """Calls this module's scale; the kernel calls the other one."""
    return scale(x)
