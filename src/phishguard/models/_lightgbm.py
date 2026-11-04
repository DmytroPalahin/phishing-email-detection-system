"""Single, guarded import of LightGBM.

LightGBM's compiled library links against the OpenMP runtime without bundling
it: ``libgomp`` on Linux and Homebrew's ``libomp`` on macOS. When the runtime is
missing, ``import lightgbm`` fails with an opaque ``dlopen`` ``OSError``. This
module turns it into an actionable message.
"""

from __future__ import annotations

try:
    from lightgbm import LGBMClassifier
except OSError as exc:  # pragma: no cover - depends on the host's system libraries
    msg = (
        "LightGBM could not load its OpenMP runtime. "
        "macOS: `brew install libomp`. Debian/Ubuntu: `apt-get install libgomp1`."
    )
    raise ImportError(msg) from exc

__all__ = ["LGBMClassifier"]
