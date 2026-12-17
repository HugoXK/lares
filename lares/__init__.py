"""Lares — agent-native AI companions that remember, live, and stay themselves.

The package is intentionally dependency-free: the core mechanics (persona
compilation, causal memory, proactive policy, safety gates) run on the Python
standard library so they can be audited, ported, and tested without a build
toolchain.
"""

__version__ = "0.2.0"
__all__ = ["__version__"]
