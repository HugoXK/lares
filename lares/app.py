"""Compatibility surface.

The implementation lives in :mod:`lares.service`; this module keeps the original
``from lares.app import App, ApiError`` import path stable.
"""

from .errors import ApiError
from .service import App

__all__ = ["App", "ApiError"]
