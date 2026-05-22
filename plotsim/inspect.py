"""plotsim.inspect — deprecation shim, renamed to ``plotsim.debug`` in 0.7.0.

This module re-exports everything from ``plotsim.debug`` for one release
cycle of backward compatibility. New code should import from
``plotsim.debug`` directly. Importing this module emits a
``DeprecationWarning``; the shim will be removed in a future release.
"""

from __future__ import annotations

import warnings as _warnings

from plotsim.debug import *  # noqa: F401, F403
from plotsim.debug import __all__ as _debug_all

__all__ = list(_debug_all)


_warnings.warn(
    "plotsim.inspect is deprecated; import from plotsim.debug instead. "
    "The shim will be removed in a future release.",
    DeprecationWarning,
    stacklevel=2,
)
