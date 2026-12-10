from __future__ import annotations

import ctypes
import os

GL_DEBUG_ENV_VAR = "CITIZEN_PHOTOMETRY_GL_DEBUG"
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_PYOPENGL_CONFIGURED = False


def gl_debug_errors_enabled() -> bool:
    """Return True when opt-in per-frame OpenGL error checking is enabled."""
    value = os.environ.get(GL_DEBUG_ENV_VAR)
    if not value:
        return False
    return value.strip().casefold() in _TRUE_VALUES


def configure_pyopengl(*, force: bool = False) -> None:
    """Disable PyOpenGL's per-call glGetError wrapper unless GL debug is enabled.

    Must be called before ``from OpenGL import GL`` so PyOpenGL builds fast
    wrapper closures without implicit ``glGetError()`` synchronization stalls.
    """
    global _PYOPENGL_CONFIGURED
    if _PYOPENGL_CONFIGURED and not force:
        return
    try:
        import OpenGL
    except Exception:
        return
    debug = gl_debug_errors_enabled()
    OpenGL.ERROR_CHECKING = debug
    OpenGL.ERROR_LOGGING = debug
    OpenGL.FULL_LOGGING = False
    _PYOPENGL_CONFIGURED = True


def get_gl_integerv(gl, enum_value: int, count: int) -> list[int]:
    """Query integer OpenGL state without per-call imports or TypeError retries."""
    try:
        result = gl.glGetIntegerv(enum_value)
        if getattr(result, "ndim", None) == 0:
            return [int(result.item())]
        if hasattr(result, "__len__"):
            return [int(result[i]) for i in range(count)]
        return [int(result)]
    except TypeError:
        arr = (ctypes.c_int * count)()
        gl.glGetIntegerv(enum_value, arr)
        return [int(arr[i]) for i in range(count)]


_GL_SRC_ALPHA = 0x0302
_GL_ONE_MINUS_SRC_ALPHA = 0x0303
_GL_ZERO = 0x0000
_GL_ONE = 0x0001
_CACHED_GL_MODULE = None


def set_alpha_preserving_blend(functions, gl=None) -> None:
    """Set standard src-alpha RGB blending while preserving destination alpha at 1.0."""
    global _CACHED_GL_MODULE
    fn_blend_sep = getattr(functions, "glBlendFuncSeparate", None)
    if fn_blend_sep is not None:
        try:
            fn_blend_sep(_GL_SRC_ALPHA, _GL_ONE_MINUS_SRC_ALPHA, _GL_ZERO, _GL_ONE)
            return
        except Exception:
            pass
    gl_mod = gl
    if gl_mod is None:
        if _CACHED_GL_MODULE is None:
            try:
                from OpenGL import GL as _gl

                _CACHED_GL_MODULE = _gl
            except Exception:
                _CACHED_GL_MODULE = False
        gl_mod = _CACHED_GL_MODULE or None
    blend_sep = getattr(gl_mod, "glBlendFuncSeparate", None) if gl_mod is not None else None
    if blend_sep is not None:
        try:
            blend_sep(_GL_SRC_ALPHA, _GL_ONE_MINUS_SRC_ALPHA, _GL_ZERO, _GL_ONE)
            return
        except Exception:
            pass
    functions.glBlendFunc(_GL_SRC_ALPHA, _GL_ONE_MINUS_SRC_ALPHA)
