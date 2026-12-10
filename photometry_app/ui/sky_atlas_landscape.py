"""Project the Spruce Basin panorama onto the atlas's local azimuth/altitude sphere."""
import math
import logging
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

import numpy as np
from PIL import Image
from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage, QPaintEngine, QPainter
from PySide6.QtOpenGL import QOpenGLShader, QOpenGLShaderProgram, QOpenGLTexture


# Latitude bounds of the sky-masked equirectangular terrain. Keep these
# shared by the GPU, software projection, and object selection.
_TOP = 12.0
_BOTTOM = -32.0


@dataclass(frozen=True)
class _Texture:
    pixels: Image.Image
    width: int
    padding: int
    alpha: np.ndarray


@lru_cache(maxsize=1)
def _panorama():
    try:
        asset = resources.files("photometry_app").joinpath("data/horizon_meadow.webp")
        with asset.open("rb") as stream, Image.open(stream) as source:
            texture = source.convert("RGBa")  # Premultiplied for filtering the transparent treetops.
    except OSError:
        return None
    # The padded ends cover a 4° mesh cell crossing north anywhere within the
    # terrain's altitude range. Keep just the needed strip of adjacent texture.
    width, height = texture.size
    padding = math.ceil(width / 32)
    wrapped = Image.new("RGBa", (width + padding * 2, height))
    wrapped.paste(texture.crop((width - padding, 0, width, height)), (0, 0))
    wrapped.paste(texture, (padding, 0))
    wrapped.paste(texture.crop((0, 0, padding, height)), (padding + width, 0))
    alpha = np.ascontiguousarray(np.asarray(wrapped, dtype=np.uint8)[:, :, 3])
    return _Texture(wrapped, width, padding, alpha)


def terrain_covers(direction):
    east, north, up = direction
    if up <= 0:
        return True
    if up >= math.sin(math.radians(_TOP)):
        return False
    texture = _panorama()
    if texture is None:
        return False
    azimuth = math.atan2(east, north) % math.tau
    altitude = math.degrees(math.asin(up))
    x = texture.padding + texture.width * azimuth / math.tau - 0.5
    y = max(0.0, texture.pixels.height * (_TOP - altitude) / (_TOP - _BOTTOM) - 0.5)
    ix, iy = math.floor(x), math.floor(y)
    fx, fy = x - ix, y - iy
    alpha = texture.alpha
    upper = (1.0 - fx) * int(alpha[iy, ix]) + fx * int(alpha[iy, ix + 1])
    lower = (1.0 - fx) * int(alpha[iy + 1, ix]) + fx * int(alpha[iy + 1, ix + 1])
    return (1.0 - fy) * upper + fy * lower >= 128


class HorizonLandscape:
    def __init__(self):
        self._key = self._image = None
        self._destination = QRectF()
        self._program = self._gpu_texture = None
        self._locations = {}
        self._gl_disabled = False

    def draw(self, painter, scene, functions=None):
        rect = scene.viewport_rect
        radius = math.hypot(scene.field_width_deg, scene.field_height_deg) / 2
        altitude = math.degrees(math.asin(max(-1.0, min(1.0, scene.camera_forward[2]))))
        if altitude - radius > _TOP or altitude + radius < _BOTTOM or rect.isEmpty():
            return
        if (functions is not None and not self._gl_disabled
                and painter.paintEngine().type() == QPaintEngine.Type.OpenGL2):
            painter.beginNativePainting()
            try:
                self._draw_gl(functions, scene)
                return
            except Exception:
                logging.getLogger(__name__).warning("Using software horizon projection", exc_info=True)
                self.release_gl()
                self._gl_disabled = True
            finally:
                painter.endNativePainting()
        # Raster paint devices and unsupported GL contexts use the same quality
        # throughout a gesture and can reuse the projection when the camera stops.
        scale = min(scene.device_pixel_ratio, 1920 / max(rect.width(), rect.height()))
        width, height = max(1, round(rect.width() * scale)), max(1, round(rect.height() * scale))
        key = (width, height, scene.field_width_deg, scene.field_height_deg,
               scene.camera_forward, scene.camera_right, scene.camera_up,
               getattr(scene, "terrain_gain", (1., 1., 1.)), getattr(scene, "terrain_skylight", None),
               scene.ground_base_color.rgba())
        if key != self._key:
            self._image, self._destination = self._project(scene, width, height)
            self._key = key
        if self._image is not None:
            box = self._destination
            target = QRectF(rect.left() + box.x() * rect.width(), rect.top() + box.y() * rect.height(),
                            box.width() * rect.width(), box.height() * rect.height())
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(target, self._image)
            painter.restore()

    def release_gl(self):
        if self._gpu_texture is not None:
            self._gpu_texture.destroy()
        self._program = self._gpu_texture = None
        self._locations.clear()
        self._gl_disabled = False

    def _initialize_gl(self):
        panorama = _panorama()
        if panorama is None:
            raise RuntimeError("Missing horizon panorama")
        # Pack four longitude strips vertically so the 8K panorama fits
        # a 4096px texture limit. One neighboring column per edge keeps linear
        # filtering continuous, including across north.
        width, height = panorama.width // 4, panorama.pixels.height
        packed = Image.new("RGBa", (width + 2, height * 4))
        for i in range(4):
            left = panorama.padding + i * width
            strip = panorama.pixels.crop((left - 1, 0, left + width + 1, height))
            packed.paste(strip, (0, i * height))
        # Upload the premultiplied bytes verbatim and use premultiplied blending.
        image = QImage(packed.tobytes(), *packed.size, packed.width * 4, QImage.Format.Format_RGBA8888)
        program = QOpenGLShaderProgram()
        for stage, source in ((QOpenGLShader.ShaderTypeBit.Vertex, _VERTEX_SHADER),
                              (QOpenGLShader.ShaderTypeBit.Fragment, _FRAGMENT_SHADER)):
            if not program.addShaderFromSourceCode(stage, source):
                raise RuntimeError(program.log())
        if not program.link():
            raise RuntimeError(program.log())
        texture = QOpenGLTexture(image, QOpenGLTexture.MipMapGeneration.DontGenerateMipMaps)
        if not texture.isStorageAllocated():
            raise RuntimeError("Horizon texture allocation failed")
        texture.setWrapMode(QOpenGLTexture.WrapMode.ClampToEdge)
        texture.setMinMagFilters(QOpenGLTexture.Filter.Linear, QOpenGLTexture.Filter.Linear)
        self._gpu_texture, self._program = texture, program
        self._locations = {name: program.uniformLocation(name) for name in
                           ("terrain", "forwardDir", "rightDir", "upDir", "halfFov",
                            "stripSize", "altRange", "baseColor", "detail", "terrainGain",
                            "sunHeading", "sunward", "opposite", "saturation", "haze")}

    def _draw_gl(self, gl, scene):
        # The atlas already uses a compatibility context for its native passes.
        gl.glPushAttrib(0x00002000 | 0x00004000 | 0x00040000)  # ENABLE, COLOR_BUFFER, TEXTURE
        try:
            gl.glActiveTexture(0x84C0)  # GL_TEXTURE0
            if self._program is None:
                self._initialize_gl()
            p = self._program
            if not p.bind():
                raise RuntimeError(p.log())
            self._gpu_texture.bind()
            gl.glDisable(0x0B71)  # GL_DEPTH_TEST
            gl.glDisable(0x0B90)  # GL_STENCIL_TEST
            gl.glDisable(0x0B44)  # GL_CULL_FACE
            gl.glEnable(0x0BE2)  # GL_BLEND
            gl.glBlendFunc(1, 0x0303)  # ONE, ONE_MINUS_SRC_ALPHA
            uniforms = self._locations
            gl.glUniform1i(uniforms["terrain"], 0)
            gl.glUniform3f(uniforms["forwardDir"], *scene.camera_forward)
            gl.glUniform3f(uniforms["rightDir"], *scene.camera_right)
            gl.glUniform3f(uniforms["upDir"], *scene.camera_up)
            gl.glUniform2f(uniforms["halfFov"], math.radians(scene.field_width_deg / 2),
                           math.radians(scene.field_height_deg / 2))
            gl.glUniform2f(uniforms["stripSize"], self._gpu_texture.width() - 2, self._gpu_texture.height() // 4)
            gl.glUniform2f(uniforms["altRange"], _BOTTOM, _TOP)
            gl.glUniform3f(uniforms["baseColor"], *scene.ground_base_color.getRgbF()[:3])
            gl.glUniform3f(uniforms["terrainGain"], *getattr(scene, "terrain_gain", (1., 1., 1.)))
            sky = getattr(scene, "terrain_skylight", None)
            gl.glUniform2f(uniforms["sunHeading"], *(sky.heading if sky else (0., 0.)))
            gl.glUniform3f(uniforms["sunward"], *(sky.sunward if sky else (0.,)*3))
            gl.glUniform3f(uniforms["opposite"], *(sky.opposite if sky else (0.,)*3))
            gl.glUniform1f(uniforms["saturation"], sky.saturation if sky else 1.)
            gl.glUniform1f(uniforms["haze"], sky.haze if sky else 0.)
            gl.glUniform1f(uniforms["detail"], _detail_amount(scene.field_width_deg))
            gl.glBegin(0x0004)  # GL_TRIANGLES
            gl.glVertex2f(-1, -1)
            gl.glVertex2f(3, -1)
            gl.glVertex2f(-1, 3)
            gl.glEnd()
        finally:
            if self._program is not None:
                self._program.release()
            gl.glPopAttrib()

    @staticmethod
    def _project(scene, width, height):
        texture = _panorama()
        if texture is None:
            return None, QRectF()
        # Inverse-project only mesh corners. Pillow interpolates texture coordinates
        # inside each visible cell in native code.
        columns = min(width, max(1, math.ceil(scene.field_width_deg / 4)))
        rows = min(height, max(1, math.ceil(scene.field_height_deg / 4)))
        xs = np.linspace(0, width, columns + 1).round().astype(int)
        ys = np.linspace(0, height, rows + 1).round().astype(int)
        x = np.radians(scene.field_width_deg) * (xs[None, :] / width - 0.5)
        y = np.radians(scene.field_height_deg) * (0.5 - ys[:, None] / height)
        distance = np.hypot(x, y)
        tangent = np.sinc(distance / np.pi)
        ray = (np.cos(distance)[:, :, None] * scene.camera_forward
               + (x * tangent)[:, :, None] * scene.camera_right
               + (y * tangent)[:, :, None] * scene.camera_up)
        az = np.arctan2(ray[:, :, 0], ray[:, :, 1]) / math.tau
        alt = np.degrees(np.arcsin(np.clip(ray[:, :, 2], -1, 1)))

        def corners(grid):
            return np.stack((grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]), axis=-1)

        cell_alt = corners(alt)
        visible = (cell_alt.min(axis=-1) <= _TOP + 4) & (cell_alt.max(axis=-1) >= _BOTTOM - 4)
        row_ids, col_ids = np.nonzero(visible)
        if not row_ids.size:
            return None, QRectF()
        az = corners(az)[visible]
        origin = az[:, :1]
        u = texture.padding + (origin % 1 + ((az - origin + 0.5) % 1 - 0.5)) * texture.width
        v = (_TOP - cell_alt[visible]) / (_TOP - _BOTTOM) * texture.pixels.height
        quads = np.stack((u, v), axis=-1).reshape(-1, 8).tolist()
        left, right = xs[col_ids.min()], xs[col_ids.max() + 1]
        top, bottom = ys[row_ids.min()], ys[row_ids.max() + 1]
        boxes = np.column_stack((xs[col_ids] - left, ys[row_ids] - top,
                                 xs[col_ids + 1] - left, ys[row_ids + 1] - top)).tolist()
        size = int(right - left), int(bottom - top)
        projected = texture.pixels.transform(size, Image.Transform.MESH, list(zip(boxes, quads)),
                                             resample=Image.Resampling.BILINEAR)
        gain = getattr(scene, "terrain_gain", (1., 1., 1.))
        sky = getattr(scene, "terrain_skylight", None)
        detail = _detail_amount(scene.field_width_deg)
        if sky or gain != (1., 1., 1.) or detail < 1.:
            pixels = np.array(projected)
            alpha = pixels[:,:,3:4]
            albedo = pixels[:,:,:3].astype(np.float32) / np.maximum(alpha, 1)
            if sky:
                # Angular fields are smooth. Interpolate the existing projection
                # mesh instead of doing spherical trig per software pixel.
                def interpolate(values):
                    nodes = Image.fromarray(values.astype(np.float32))
                    box = (.5+col_ids.min(), .5+row_ids.min(), 1.5+col_ids.max(), 1.5+row_ids.max())
                    return np.asarray(nodes.resize(size, Image.Resampling.BILINEAR, box=box))[...,None]

                band = np.clip((interpolate(alt)+5)/6, 0, 1)
                # The source panorama has baked-in blue airlight on distant
                # slopes. Estimate its contribution only in the horizon band.
                dist = band*band*(3-2*band) * (.4+.6*np.clip((albedo[:,:,2:3]-albedo[:,:,0:1])*8, 0, 1))
                gray = albedo @ np.array([.2126,.7152,.0722], dtype=np.float32)
                cast = np.clip(.25+2*(sky.sunward[0]-sky.sunward[2]), .2, .85)
                albedo = gray[...,None] + (albedo-gray[...,None])*sky.saturation*(1-float(cast)*dist)
            gain = np.asarray(gain, dtype=np.float32)
            lit = albedo*gain/(1+(gain-1)*albedo)
            if detail < 1.:
                base = np.array(scene.ground_base_color.getRgbF()[:3], dtype=np.float32)
                lit = base + (lit-base)*detail
            if sky and sky.haze:
                alignment = (ray[:,:,:2] @ sky.heading) / np.maximum(np.linalg.norm(ray[:,:,:2], axis=2), 1e-8)
                toward = np.clip(.5+.5*interpolate(alignment), 0, 1)**2
                away = np.asarray(sky.opposite, dtype=np.float32)
                air = away + toward*(np.asarray(sky.sunward, dtype=np.float32)-away)
                lit += (air-lit)*sky.haze*dist
            pixels[:,:,:3] = np.rint(np.clip(lit,0,1)*alpha)
            projected = Image.frombytes("RGBa", size, pixels.tobytes())
        image = QImage(projected.tobytes(), *size, size[0] * 4, QImage.Format.Format_RGBA8888_Premultiplied).copy()
        return image, QRectF(left / width, top / height, size[0] / width, size[1] / height)


def _detail_amount(field_width_deg):
    t = min(1.0, max(0.0, (field_width_deg - 1.0) / 6.0))
    return t * t * (3.0 - 2.0 * t)


_VERTEX_SHADER = """#version 120
varying vec2 screen;
void main() {
    screen = gl_Vertex.xy;
    gl_Position = vec4(screen, 0.0, 1.0);
}
"""

_FRAGMENT_SHADER = """#version 120
varying vec2 screen;
uniform vec3 forwardDir, rightDir, upDir, baseColor, terrainGain, sunward, opposite;
uniform vec2 halfFov, stripSize, altRange, sunHeading;
uniform float detail, saturation, haze;
uniform sampler2D terrain;
void main() {
    vec2 angle = screen * halfFov;
    float d = length(angle);
    vec3 ray = cos(d) * forwardDir + (d < 0.000001 ? 1.0 : sin(d) / d)
               * (angle.x * rightDir + angle.y * upDir);
    float alt = degrees(asin(clamp(ray.z, -1.0, 1.0)));
    if (alt < altRange.x || alt > altRange.y) discard;
    // Wrap the integer strip index. Just west of north, fract() on the
    // normalized longitude can round up to 1.0 and select a fifth strip.
    float longitude = atan(ray.x, ray.y) * (4.0 / 6.28318530718);
    float strip = mod(floor(longitude), 4.0);
    float u = (1.0 + fract(longitude) * stripSize.x) / (stripSize.x + 2.0);
    float v = (altRange.y - alt) / (altRange.y - altRange.x);
    v = clamp(v, 0.5 / stripSize.y, 1.0 - 0.5 / stripSize.y);
    vec4 color = texture2D(terrain, vec2(u, (strip + v) * 0.25));
    vec3 albedo = color.rgb / max(color.a, 0.00001);
    float dist = smoothstep(-5.0, 1.0, alt) * (0.4 + 0.6*clamp((albedo.b-albedo.r)*8.0, 0.0, 1.0));
    if (saturation < 1.0 || haze > 0.0) {
        float gray = dot(albedo, vec3(.2126, .7152, .0722));
        float cast = clamp(.25+2.0*(sunward.r-sunward.b), .2, .85);
        albedo = mix(vec3(gray), albedo, saturation*(1.0-cast*dist));
    }
    vec3 lit = albedo * terrainGain / (1.0 + (terrainGain - 1.0) * albedo);
    lit = mix(baseColor, lit, detail);
    float toward = clamp(.5 + .5*dot(ray.xy, sunHeading)/max(length(ray.xy), .00001), 0.0, 1.0);
    vec3 air = mix(opposite, sunward, toward*toward);
    gl_FragColor = vec4(mix(lit, air, haze*dist) * color.a, color.a);
}
"""
