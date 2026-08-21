"""Vercel entrypoint for the FastAPI service.

The service root is ``backend/``, so Vercel loads ``main:app`` from here.
Local development can continue using ``backend.app.main:app``.
"""
try:
    # Vercel loads this module with backend/ as the service root.
    from app.main import app
except ModuleNotFoundError as error:
    # Also keep the shim importable from the repository root for local checks.
    if error.name != "app":
        raise
    from backend.app.main import app

__all__ = ["app"]
