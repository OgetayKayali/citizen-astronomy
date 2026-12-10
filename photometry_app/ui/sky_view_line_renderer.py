"""GPU-instanced spherical line renderer for Sky Atlas grids and constellations.

Projects unit-sphere line segments directly in the vertex shader using Sky Atlas's
azimuthal equidistant projection and rasterizes anti-aliased screen-space quads
with butt joints (for translucent coordinate grids) or round-cap capsules (for
constellation stick figures). Static and step-quantized spherical meshes are
cached in GPU vertex buffers so panning, rotation, and sidereal playback require
zero per-frame geometry rebuilds or VBO uploads.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import logging
import math
from time import perf_counter

import numpy as np
from PySide6.QtCore import QRectF
from PySide6.QtGui import QColor
from PySide6.QtOpenGL import (
    QOpenGLBuffer,
    QOpenGLFunctions_2_0,
    QOpenGLShader,
    QOpenGLShaderProgram,
)

from photometry_app.ui.gl_runtime import (
    configure_pyopengl,
    get_gl_integerv,
    gl_debug_errors_enabled,
    set_alpha_preserving_blend,
)

_LOGGER = logging.getLogger(__name__)

_SEGMENT_INSTANCE_FLOATS = 6
_SEGMENT_INSTANCE_STRIDE = _SEGMENT_INSTANCE_FLOATS * 4
_EMPTY_SEGMENTS = np.zeros((0, 2, 3), dtype=np.float32)

_GL_BLEND = 0x0BE2
_GL_BLEND_SRC = 0x0BE1
_GL_BLEND_DST = 0x0BE0
_GL_BLEND_EQUATION = 0x8009
_GL_FUNC_ADD = 0x8006
_GL_SRC_ALPHA = 0x0302
_GL_ONE_MINUS_SRC_ALPHA = 0x0303
_GL_DEPTH_TEST = 0x0B71
_GL_DEPTH_WRITEMASK = 0x0B72
_GL_CULL_FACE = 0x0B44
_GL_SCISSOR_TEST = 0x0C11
_GL_FRAMEBUFFER_SRGB = 0x8DB9
_GL_CURRENT_PROGRAM = 0x8B8D
_GL_ARRAY_BUFFER = 0x8892
_GL_ARRAY_BUFFER_BINDING = 0x8894
_GL_FLOAT = 0x1406
_GL_TRIANGLES = 0x0004
_GL_FALSE = 0


@dataclass(frozen=True, slots=True)
class SkyViewLineCameraUniforms:
    """Azimuthal equidistant camera basis expressed in the segment layer's frame."""

    viewport_rect: QRectF
    device_pixel_ratio: float
    cam_forward: tuple[float, float, float]
    cam_right: tuple[float, float, float]
    cam_up: tuple[float, float, float]
    half_horizontal_fov_rad: float
    half_vertical_fov_rad: float


@dataclass(frozen=True, slots=True)
class SkyViewLineLayerStyle:
    """Visual styling and clipping thresholds for a GPU spherical line batch."""

    color: QColor
    width_px: float = 1.0
    round_caps: bool = False
    min_front_dot: float = -0.98
    max_segment_px: float = 10000.0


@dataclass(frozen=True, slots=True)
class SkyViewLineDrawBatch:
    """One instanced line pass backed by a lazily populated GPU VBO cache entry."""

    mesh_key: tuple[object, ...]
    segments_provider: Callable[[], np.ndarray]
    camera: SkyViewLineCameraUniforms
    style: SkyViewLineLayerStyle


@dataclass(slots=True)
class LineRendererMetrics:
    available: bool = False
    backend: str = "cpu"
    batch_count: int = 0
    segment_count: int = 0
    vbo_cache_hits: int = 0
    vbo_cache_misses: int = 0
    vbo_cache_size: int = 0
    upload_seconds: float = 0.0
    draw_seconds: float = 0.0
    fallback_reason: str = ""


def _spherical_to_unit_vectors(
    lon_rad: np.ndarray,
    lat_rad: np.ndarray,
    coordinate_system: str,
) -> np.ndarray:
    cos_lat = np.cos(lat_rad)
    sin_lat = np.sin(lat_rad)
    if coordinate_system == "horizon":
        x = cos_lat * np.sin(lon_rad)
        y = cos_lat * np.cos(lon_rad)
    else:
        x = cos_lat * np.cos(lon_rad)
        y = cos_lat * np.sin(lon_rad)
    z = np.broadcast_to(sin_lat, x.shape)
    return np.stack((x, y, z), axis=-1)


def build_spherical_grid_segments(
    lon_values_deg: Sequence[float],
    lat_values_deg: Sequence[float],
    *,
    lat_min_deg: float = -90.0,
    lat_max_deg: float = 90.0,
    lon_min_deg: float = 0.0,
    lon_max_deg: float = 360.0,
    angular_pitch_deg: float = 1.5,
    coordinate_system: str = "equatorial",
) -> np.ndarray:
    """Build unit-sphere ``(N, 2, 3)`` ``float32`` segments for a coordinate graticule.

    ``coordinate_system="equatorial"`` uses ``(cos dec cos ra, cos dec sin ra, sin dec)``.
    ``coordinate_system="horizon"`` uses ``(cos alt sin az, cos alt cos az, sin alt)``.
    """
    pitch = max(0.001, float(angular_pitch_deg))
    resolved_lat_min = max(-90.0, min(90.0, float(lat_min_deg)))
    resolved_lat_max = max(-90.0, min(90.0, float(lat_max_deg)))
    if resolved_lat_max < resolved_lat_min:
        resolved_lat_min, resolved_lat_max = resolved_lat_max, resolved_lat_min

    resolved_lon_min = float(lon_min_deg)
    resolved_lon_max = float(lon_max_deg)
    if resolved_lon_max < resolved_lon_min:
        resolved_lon_min, resolved_lon_max = resolved_lon_max, resolved_lon_min
    lon_span = resolved_lon_max - resolved_lon_min
    if lon_span > 360.0:
        resolved_lon_min = 0.0
        resolved_lon_max = 360.0
        lon_span = 360.0

    chunks: list[np.ndarray] = []

    lat_span = resolved_lat_max - resolved_lat_min
    if lon_values_deg and lat_span > 1.0e-9:
        meridian_steps = max(4, int(math.ceil(lat_span / pitch)))
        lat_rad = np.linspace(
            math.radians(resolved_lat_min),
            math.radians(resolved_lat_max),
            meridian_steps + 1,
            dtype=np.float64,
        )
        lon_arr = np.radians(np.asarray(lon_values_deg, dtype=np.float64) % 360.0)
        pts = _spherical_to_unit_vectors(lon_arr[:, np.newaxis], lat_rad[np.newaxis, :], coordinate_system)
        meridian_segments = np.stack((pts[:, :-1, :], pts[:, 1:, :]), axis=2).reshape((-1, 2, 3))
        chunks.append(meridian_segments.astype(np.float32, copy=False))

    if lat_values_deg and lon_span > 1.0e-9:
        for lat_deg_raw in lat_values_deg:
            lat_deg = float(lat_deg_raw)
            if abs(abs(lat_deg) - 90.0) <= 1.0e-6:
                continue
            lat_rad_val = math.radians(lat_deg)
            cos_lat = max(0.001, abs(math.cos(lat_rad_val)))
            # Keep polar circles smoothly tessellated (<= 6 deg chord) so butt joints remain seamless.
            parallel_step = min(6.0, pitch / cos_lat)
            parallel_steps = max(4, int(math.ceil(lon_span / parallel_step)))
            lon_rad = np.linspace(
                math.radians(resolved_lon_min),
                math.radians(resolved_lon_max),
                parallel_steps + 1,
                dtype=np.float64,
            )
            pts = _spherical_to_unit_vectors(lon_rad, np.asarray(lat_rad_val, dtype=np.float64), coordinate_system)
            parallel_segments = np.stack((pts[:-1, :], pts[1:, :]), axis=1)
            chunks.append(parallel_segments.astype(np.float32, copy=False))

    if not chunks:
        return _EMPTY_SEGMENTS.copy()
    return np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)


def _normalize_segment_array(segments: np.ndarray) -> tuple[np.ndarray, int]:
    array = np.asarray(segments, dtype=np.float32)
    if array.size == 0:
        return np.zeros((0, _SEGMENT_INSTANCE_FLOATS), dtype=np.float32), 0
    if array.ndim == 3 and array.shape[1:] == (2, 3):
        reshaped = np.ascontiguousarray(array.reshape((-1, _SEGMENT_INSTANCE_FLOATS)), dtype=np.float32)
        return reshaped, int(reshaped.shape[0])
    if array.ndim == 2 and array.shape[1] == _SEGMENT_INSTANCE_FLOATS:
        contiguous = np.ascontiguousarray(array, dtype=np.float32)
        return contiguous, int(contiguous.shape[0])
    raise ValueError(f"Expected segment array of shape (N, 2, 3) or (N, 6), got {array.shape!r}")


class SkyViewLineRenderer:
    """Instanced GPU spherical line renderer with LRU VBO mesh caching."""

    _VERTEX_SHADER = """
#version 120
attribute vec2 a_corner;
attribute vec3 a_p0;
attribute vec3 a_p1;

uniform vec3 u_cam_forward;
uniform vec3 u_cam_right;
uniform vec3 u_cam_up;
uniform vec4 u_viewport_rect;
uniform vec2 u_half_fov_rad;
uniform float u_device_pixel_ratio;
uniform float u_line_width_px;
uniform float u_round_caps;
uniform float u_min_front_dot;
uniform float u_max_segment_px;

varying vec2 v_local_phys;
varying float v_half_len_phys;
varying float v_eff_hw_phys;
varying float v_alpha_scale;

vec2 project_sphere_point(vec3 p) {
    float cf = dot(p, u_cam_forward);
    float cr = dot(p, u_cam_right);
    float cu = dot(p, u_cam_up);
    float sin_d = length(vec2(cr, cu));
    float ang = atan(sin_d, cf);
    float sc = (sin_d > 1.0e-6) ? (ang / sin_d) : 1.0;
    float x_norm = (sc * cr) / max(u_half_fov_rad.x, 1.0e-6);
    float y_norm = (sc * cu) / max(u_half_fov_rad.y, 1.0e-6);
    float cx = u_viewport_rect.x + u_viewport_rect.z * 0.5;
    float cy = u_viewport_rect.y + u_viewport_rect.w * 0.5;
    return vec2(
        cx + x_norm * (u_viewport_rect.z * 0.5),
        cy - y_norm * (u_viewport_rect.w * 0.5)
    );
}

void cull_vertex() {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    v_local_phys = vec2(0.0, 100.0);
    v_half_len_phys = 0.0;
    v_eff_hw_phys = 0.5;
    v_alpha_scale = 0.0;
}

void main() {
    float d0 = dot(a_p0, u_cam_forward);
    float d1 = dot(a_p1, u_cam_forward);
    if (d0 <= u_min_front_dot && d1 <= u_min_front_dot) {
        cull_vertex();
        return;
    }

    vec3 p0 = a_p0;
    vec3 p1 = a_p1;
    if (d0 <= u_min_front_dot) {
        float denom = d1 - d0;
        if (abs(denom) <= 1.0e-7) {
            cull_vertex();
            return;
        }
        float f = clamp((u_min_front_dot - d0) / denom, 0.0, 1.0);
        p0 = normalize(mix(a_p0, a_p1, f));
    } else if (d1 <= u_min_front_dot) {
        float denom = d0 - d1;
        if (abs(denom) <= 1.0e-7) {
            cull_vertex();
            return;
        }
        float f = clamp((u_min_front_dot - d1) / denom, 0.0, 1.0);
        p1 = normalize(mix(a_p1, a_p0, f));
    }

    vec2 s0 = project_sphere_point(p0);
    vec2 s1 = project_sphere_point(p1);
    vec2 delta = s1 - s0;
    float seg_len = length(delta);
    if (seg_len <= 1.0e-5 || seg_len > u_max_segment_px) {
        cull_vertex();
        return;
    }

    float pad = max(u_line_width_px, 1.0) + 4.0;
    float left = u_viewport_rect.x - pad;
    float right = u_viewport_rect.x + u_viewport_rect.z + pad;
    float top = u_viewport_rect.y - pad;
    float bottom = u_viewport_rect.y + u_viewport_rect.w + pad;
    if (max(s0.x, s1.x) < left || min(s0.x, s1.x) > right || max(s0.y, s1.y) < top || min(s0.y, s1.y) > bottom) {
        cull_vertex();
        return;
    }

    float dpr = max(1.0, u_device_pixel_ratio);
    float w_phys = max(0.05, u_line_width_px * dpr);
    float eff_hw_phys = max(0.5, w_phys * 0.5);
    float ext_phys = eff_hw_phys + 1.0;
    float ext_log = ext_phys / dpr;
    float cap_ext_log = (u_round_caps > 0.5) ? ext_log : 0.0;

    vec2 dir = delta / seg_len;
    vec2 normal = vec2(-dir.y, dir.x);
    float half_len = seg_len * 0.5;
    float along = mix(-half_len - cap_ext_log, half_len + cap_ext_log, a_corner.x);
    float across = a_corner.y * ext_log;
    vec2 mid = (s0 + s1) * 0.5;
    vec2 logical_pos = mid + dir * along + normal * across;

    float safe_w = max(u_viewport_rect.z, 1.0e-6);
    float safe_h = max(u_viewport_rect.w, 1.0e-6);
    float clip_x = (((logical_pos.x - u_viewport_rect.x) / safe_w) * 2.0) - 1.0;
    float clip_y = 1.0 - (((logical_pos.y - u_viewport_rect.y) / safe_h) * 2.0);
    gl_Position = vec4(clip_x, clip_y, 0.0, 1.0);

    v_local_phys = vec2(along * dpr, across * dpr);
    v_half_len_phys = half_len * dpr;
    v_eff_hw_phys = eff_hw_phys;
    v_alpha_scale = min(1.0, w_phys);
}
"""

    _FRAGMENT_SHADER = """
#version 120
uniform vec4 u_color;
uniform float u_round_caps;

varying vec2 v_local_phys;
varying float v_half_len_phys;
varying float v_eff_hw_phys;
varying float v_alpha_scale;

void main() {
    float dist_phys;
    if (u_round_caps > 0.5) {
        float dx = max(0.0, abs(v_local_phys.x) - v_half_len_phys);
        dist_phys = length(vec2(dx, v_local_phys.y));
    } else {
        dist_phys = abs(v_local_phys.y);
    }
    float cov = 1.0 - smoothstep(v_eff_hw_phys - 0.55, v_eff_hw_phys + 0.55, dist_phys);
    float alpha = u_color.a * v_alpha_scale * cov;
    if (alpha <= 0.002) {
        discard;
    }
    gl_FragColor = vec4(u_color.rgb, alpha);
}
"""

    def __init__(self, *, max_cached_meshes: int = 16) -> None:
        self.metrics = LineRendererMetrics()
        self._max_cached_meshes = max(2, int(max_cached_meshes))
        self._available = False
        self._disabled_reason = ""
        self._functions: QOpenGLFunctions_2_0 | None = None
        self._gl = None
        self._program: QOpenGLShaderProgram | None = None
        self._locations: dict[str, int] = {}
        self._quad_buffer: QOpenGLBuffer | None = None
        self._vbo_cache: OrderedDict[tuple[object, ...], tuple[QOpenGLBuffer, int]] = OrderedDict()
        self._gl_vao_id = 0

    @property
    def available(self) -> bool:
        return self._available

    @property
    def disabled_reason(self) -> str:
        return self._disabled_reason

    @property
    def vbo_cache_keys(self) -> tuple[tuple[object, ...], ...]:
        return tuple(self._vbo_cache.keys())

    def initialize(self, functions: QOpenGLFunctions_2_0 | None) -> bool:
        if functions is None:
            self._available = False
            self._disabled_reason = "OpenGL functions unavailable"
            return False
        if self._available and self._program is not None:
            return True
        self._functions = functions
        try:
            self._gl = None
            self._program = self._compile_program(self._VERTEX_SHADER, self._FRAGMENT_SHADER)
            self._locations = self._resolve_locations(self._program)
            self._quad_buffer = self._create_quad_buffer()
            self._gl = self._import_opengl()
            if not self._probe_instancing():
                raise RuntimeError("required OpenGL instancing or VAO functions are unavailable")
            self._ensure_vao_bound()
            self._release_vao_binding()
            self._available = True
            self._disabled_reason = ""
            _LOGGER.info("SkyViewLineRenderer backend=instanced vao=%s", self._gl_vao_id)
            return True
        except Exception as exc:
            reason = f"shader/resource init failed: {exc}"
            self.release()
            self._available = False
            self._disabled_reason = reason
            _LOGGER.warning("SkyViewLineRenderer initialize failed: %s", reason)
            return False

    def clear_cache(self) -> None:
        for buffer, _count in self._vbo_cache.values():
            try:
                buffer.destroy()
            except Exception:
                pass
        self._vbo_cache.clear()

    def release(self) -> None:
        self._available = False
        self.clear_cache()
        if self._gl_vao_id and self._gl is not None:
            try:
                self._gl.glDeleteVertexArrays(1, [int(self._gl_vao_id)])
            except Exception:
                pass
            self._gl_vao_id = 0
        if self._program is not None:
            try:
                self._program.release()
            except Exception:
                pass
            try:
                self._program.removeAllShaders()
            except Exception:
                pass
        self._program = None
        if self._quad_buffer is not None:
            try:
                self._quad_buffer.destroy()
            except Exception:
                pass
        self._quad_buffer = None
        self._functions = None
        self._gl = None
        self._locations = {}

    def draw_batches(self, batches: Sequence[SkyViewLineDrawBatch]) -> bool:
        metrics = LineRendererMetrics(
            available=self._available,
            backend="instanced" if self._available else "cpu",
            batch_count=len(batches),
        )
        self.metrics = metrics
        if not batches:
            metrics.vbo_cache_size = len(self._vbo_cache)
            return True
        if not self._available or self._functions is None or self._program is None or self._quad_buffer is None:
            metrics.backend = "cpu"
            metrics.fallback_reason = self._disabled_reason or "renderer unavailable"
            self.metrics = metrics
            return False

        functions = self._functions
        gl = self._gl
        if gl is None:
            try:
                self._gl = self._import_opengl()
                gl = self._gl
            except Exception as exc:
                metrics.backend = "cpu"
                metrics.fallback_reason = f"PyOpenGL unavailable for draw: {exc}"
                self.metrics = metrics
                return False
        assert gl is not None

        previous_program = get_gl_integerv(gl, _GL_CURRENT_PROGRAM, 1)[0]
        previous_array_buffer = get_gl_integerv(gl, _GL_ARRAY_BUFFER_BINDING, 1)[0]
        blend_enabled = bool(functions.glIsEnabled(_GL_BLEND))
        depth_enabled = bool(functions.glIsEnabled(_GL_DEPTH_TEST))
        cull_enabled = bool(functions.glIsEnabled(_GL_CULL_FACE))
        scissor_enabled = bool(functions.glIsEnabled(_GL_SCISSOR_TEST))
        srgb_enabled = bool(functions.glIsEnabled(_GL_FRAMEBUFFER_SRGB))
        depth_mask = self._get_boolean(gl, _GL_DEPTH_WRITEMASK)
        blend_src = get_gl_integerv(gl, _GL_BLEND_SRC, 1)[0]
        blend_dst = get_gl_integerv(gl, _GL_BLEND_DST, 1)[0]
        blend_equation = get_gl_integerv(gl, _GL_BLEND_EQUATION, 1)[0]

        try:
            if srgb_enabled:
                gl.glDisable(_GL_FRAMEBUFFER_SRGB)
            functions.glDisable(_GL_DEPTH_TEST)
            functions.glDepthMask(_GL_FALSE)
            functions.glDisable(_GL_CULL_FACE)
            functions.glDisable(_GL_SCISSOR_TEST)
            functions.glEnable(_GL_BLEND)
            set_alpha_preserving_blend(functions, gl)
            functions.glBlendEquation(_GL_FUNC_ADD)

            resolved_batches: list[tuple[SkyViewLineDrawBatch, QOpenGLBuffer | None, int]] = []
            upload_start = perf_counter()
            for batch in batches:
                buffer, count, hit = self._resolve_mesh_vbo(batch.mesh_key, batch.segments_provider)
                if hit:
                    metrics.vbo_cache_hits += 1
                else:
                    metrics.vbo_cache_misses += 1
                if count > 0 and buffer is not None:
                    resolved_batches.append((batch, buffer, count))
                    metrics.segment_count += count
            metrics.upload_seconds = perf_counter() - upload_start
            metrics.vbo_cache_size = len(self._vbo_cache)

            if not resolved_batches:
                self.metrics = metrics
                return True

            draw_start = perf_counter()
            locations = self._locations
            corner_loc = locations["a_corner"]
            p0_loc = locations["a_p0"]
            p1_loc = locations["a_p1"]

            self._ensure_vao_bound()
            try:
                self._program.bind()
                self._quad_buffer.bind()
                self._program.enableAttributeArray(corner_loc)
                self._program.setAttributeBuffer(corner_loc, _GL_FLOAT, 0, 2, 8)
                gl.glVertexAttribDivisor(int(corner_loc), 0)
                self._quad_buffer.release()

                self._program.enableAttributeArray(p0_loc)
                self._program.enableAttributeArray(p1_loc)
                gl.glVertexAttribDivisor(int(p0_loc), 1)
                gl.glVertexAttribDivisor(int(p1_loc), 1)

                for batch, vbo, count in resolved_batches:
                    assert vbo is not None
                    self._bind_batch_uniforms(functions, locations, batch.camera, batch.style)
                    vbo.bind()
                    self._program.setAttributeBuffer(p0_loc, _GL_FLOAT, 0, 3, _SEGMENT_INSTANCE_STRIDE)
                    self._program.setAttributeBuffer(p1_loc, _GL_FLOAT, 12, 3, _SEGMENT_INSTANCE_STRIDE)
                    gl.glDrawArraysInstanced(_GL_TRIANGLES, 0, 6, int(count))
                    vbo.release()

                self._program.disableAttributeArray(p0_loc)
                self._program.disableAttributeArray(p1_loc)
                self._program.disableAttributeArray(corner_loc)
                gl.glVertexAttribDivisor(int(p0_loc), 0)
                gl.glVertexAttribDivisor(int(p1_loc), 0)
                gl.glVertexAttribDivisor(int(corner_loc), 0)
                self._program.release()
            finally:
                self._release_vao_binding()

            metrics.draw_seconds = perf_counter() - draw_start
            self.metrics = metrics
            return True
        except Exception as exc:
            metrics.backend = "cpu"
            metrics.fallback_reason = f"draw failed: {exc}"
            self.metrics = metrics
            _LOGGER.warning("SkyViewLineRenderer draw failed: %s", exc)
            return False
        finally:
            try:
                gl.glBindBuffer(_GL_ARRAY_BUFFER, int(previous_array_buffer) if previous_array_buffer else 0)
                gl.glUseProgram(int(previous_program) if previous_program else 0)
                if blend_enabled:
                    functions.glEnable(_GL_BLEND)
                else:
                    functions.glDisable(_GL_BLEND)
                functions.glBlendFunc(
                    int(blend_src) if blend_src else _GL_SRC_ALPHA,
                    int(blend_dst) if blend_dst else _GL_ONE_MINUS_SRC_ALPHA,
                )
                if blend_equation:
                    functions.glBlendEquation(int(blend_equation))
                if depth_enabled:
                    functions.glEnable(_GL_DEPTH_TEST)
                else:
                    functions.glDisable(_GL_DEPTH_TEST)
                functions.glDepthMask(bool(depth_mask))
                if cull_enabled:
                    functions.glEnable(_GL_CULL_FACE)
                else:
                    functions.glDisable(_GL_CULL_FACE)
                if scissor_enabled:
                    functions.glEnable(_GL_SCISSOR_TEST)
                else:
                    functions.glDisable(_GL_SCISSOR_TEST)
                if srgb_enabled:
                    gl.glEnable(_GL_FRAMEBUFFER_SRGB)
            except Exception:
                pass

    def _resolve_mesh_vbo(
        self,
        mesh_key: tuple[object, ...],
        segments_provider: Callable[[], np.ndarray],
    ) -> tuple[QOpenGLBuffer | None, int, bool]:
        cached = self._vbo_cache.get(mesh_key)
        if cached is not None:
            self._vbo_cache.move_to_end(mesh_key)
            return cached[0], cached[1], True

        packed, count = _normalize_segment_array(segments_provider())
        if count <= 0:
            return None, 0, False

        buffer = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
        if not buffer.create():
            raise RuntimeError("Failed to create spherical line segment VBO")
        buffer.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
        buffer.bind()
        payload = packed.tobytes()
        buffer.allocate(len(payload))
        buffer.write(0, payload, len(payload))
        buffer.release()

        self._vbo_cache[mesh_key] = (buffer, count)
        self._vbo_cache.move_to_end(mesh_key)
        while len(self._vbo_cache) > self._max_cached_meshes:
            _evicted_key, (evicted_buf, _evicted_count) = self._vbo_cache.popitem(last=False)
            try:
                evicted_buf.destroy()
            except Exception:
                pass
        return buffer, count, False

    @staticmethod
    def _bind_batch_uniforms(
        functions: QOpenGLFunctions_2_0,
        locations: dict[str, int],
        camera: SkyViewLineCameraUniforms,
        style: SkyViewLineLayerStyle,
    ) -> None:
        rect = camera.viewport_rect
        functions.glUniform3f(locations["u_cam_forward"], *camera.cam_forward)
        functions.glUniform3f(locations["u_cam_right"], *camera.cam_right)
        functions.glUniform3f(locations["u_cam_up"], *camera.cam_up)
        functions.glUniform4f(
            locations["u_viewport_rect"],
            float(rect.x()),
            float(rect.y()),
            float(rect.width()),
            float(rect.height()),
        )
        functions.glUniform2f(
            locations["u_half_fov_rad"],
            float(camera.half_horizontal_fov_rad),
            float(camera.half_vertical_fov_rad),
        )
        functions.glUniform1f(locations["u_device_pixel_ratio"], max(1.0, float(camera.device_pixel_ratio)))
        color = style.color
        functions.glUniform4f(
            locations["u_color"],
            max(0.0, min(1.0, float(color.redF()))),
            max(0.0, min(1.0, float(color.greenF()))),
            max(0.0, min(1.0, float(color.blueF()))),
            max(0.0, min(1.0, float(color.alphaF()))),
        )
        functions.glUniform1f(locations["u_line_width_px"], max(0.05, float(style.width_px)))
        functions.glUniform1f(locations["u_round_caps"], 1.0 if style.round_caps else 0.0)
        functions.glUniform1f(locations["u_min_front_dot"], float(style.min_front_dot))
        functions.glUniform1f(locations["u_max_segment_px"], float(style.max_segment_px))

    @staticmethod
    def _import_opengl():
        configure_pyopengl()
        from OpenGL import GL

        return GL

    @staticmethod
    def _compile_program(vertex_source: str, fragment_source: str) -> QOpenGLShaderProgram:
        program = QOpenGLShaderProgram()
        if not program.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, vertex_source):
            raise RuntimeError(f"line vertex shader failed: {program.log().strip()}")
        if not program.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, fragment_source):
            raise RuntimeError(f"line fragment shader failed: {program.log().strip()}")
        if not program.link():
            raise RuntimeError(f"line program link failed: {program.log().strip()}")
        return program

    @staticmethod
    def _resolve_locations(program: QOpenGLShaderProgram) -> dict[str, int]:
        names = {
            "a_corner": program.attributeLocation("a_corner"),
            "a_p0": program.attributeLocation("a_p0"),
            "a_p1": program.attributeLocation("a_p1"),
            "u_cam_forward": program.uniformLocation("u_cam_forward"),
            "u_cam_right": program.uniformLocation("u_cam_right"),
            "u_cam_up": program.uniformLocation("u_cam_up"),
            "u_viewport_rect": program.uniformLocation("u_viewport_rect"),
            "u_half_fov_rad": program.uniformLocation("u_half_fov_rad"),
            "u_device_pixel_ratio": program.uniformLocation("u_device_pixel_ratio"),
            "u_color": program.uniformLocation("u_color"),
            "u_line_width_px": program.uniformLocation("u_line_width_px"),
            "u_round_caps": program.uniformLocation("u_round_caps"),
            "u_min_front_dot": program.uniformLocation("u_min_front_dot"),
            "u_max_segment_px": program.uniformLocation("u_max_segment_px"),
        }
        missing = [name for name, loc in names.items() if loc < 0]
        if missing:
            raise RuntimeError("Line shader missing locations: " + ", ".join(missing))
        return {name: int(loc) for name, loc in names.items()}

    @staticmethod
    def _create_quad_buffer() -> QOpenGLBuffer:
        corners = (
            (0.0, -1.0),
            (1.0, -1.0),
            (0.0, 1.0),
            (0.0, 1.0),
            (1.0, -1.0),
            (1.0, 1.0),
        )
        data = np.array(corners, dtype=np.float32)
        buffer = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
        if not buffer.create():
            raise RuntimeError("Failed to create line unit quad buffer")
        buffer.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
        buffer.bind()
        payload = data.tobytes()
        buffer.allocate(len(payload))
        buffer.write(0, payload, len(payload))
        buffer.release()
        return buffer

    def _probe_instancing(self) -> bool:
        try:
            gl = self._gl
            if gl is None:
                self._gl = self._import_opengl()
                gl = self._gl
            return all(
                callable(getattr(gl, name, None))
                for name in (
                    "glDrawArraysInstanced",
                    "glVertexAttribDivisor",
                    "glGenVertexArrays",
                    "glBindVertexArray",
                    "glDeleteVertexArrays",
                )
            )
        except Exception as exc:
            _LOGGER.warning("SkyViewLineRenderer instancing probe failed: %s", exc)
            return False

    def _ensure_vao_bound(self) -> None:
        gl = self._gl
        if gl is None:
            raise RuntimeError("OpenGL bindings unavailable while creating line VAO")
        if self._gl_vao_id:
            if gl_debug_errors_enabled():
                self._consume_gl_errors()
                gl.glBindVertexArray(int(self._gl_vao_id))
                bind_errors = self._consume_gl_errors()
                if bind_errors:
                    raise RuntimeError(
                        "OpenGL error(s) binding line VAO: " + ", ".join(f"0x{error:04x}" for error in bind_errors)
                    )
            else:
                gl.glBindVertexArray(int(self._gl_vao_id))
            return
        self._consume_gl_errors()
        generated = gl.glGenVertexArrays(1)
        vao_id = int(generated[0] if isinstance(generated, (list, tuple)) else generated)
        if vao_id <= 0:
            raise RuntimeError(f"glGenVertexArrays returned invalid id {vao_id}")
        gl.glBindVertexArray(vao_id)
        creation_errors = self._consume_gl_errors()
        if creation_errors:
            try:
                gl.glDeleteVertexArrays(1, [vao_id])
            except Exception:
                pass
            raise RuntimeError(
                "OpenGL error(s) creating line VAO: " + ", ".join(f"0x{error:04x}" for error in creation_errors)
            )
        self._gl_vao_id = vao_id

    def _release_vao_binding(self) -> None:
        if self._gl_vao_id and self._gl is not None:
            self._gl.glBindVertexArray(0)

    def _consume_gl_errors(self, *, limit: int = 16) -> tuple[int, ...]:
        functions = self._functions
        if functions is None:
            return ()
        errors: list[int] = []
        for _ in range(limit):
            try:
                error = int(functions.glGetError())
            except Exception:
                break
            if error == 0:
                break
            errors.append(error)
        return tuple(errors)

    @staticmethod
    def _get_boolean(gl, enum_value) -> bool:
        try:
            value = gl.glGetBooleanv(enum_value)
            if isinstance(value, (list, tuple)):
                return bool(value[0])
            return bool(value)
        except Exception:
            return True
