"""Library surfaces (Roche, pulsating, spotted, eruptive) with the detached stars' realism."""
from __future__ import annotations

import ctypes
import math

import numpy as np

from photometry_app.ui.binary_light_gl import BODY, PHOTOSPHERE

VERTEX = """#version 330 core
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in vec4 properties;
uniform float extent, aspect;
out vec3 n, at;
out vec4 prop;
void main(){
    gl_Position=vec4(position.x/(extent*aspect),position.y/extent,-position.z/(4.*extent),1.);
    n=normal;prop=properties;at=position;
}
"""

FRAGMENT = "#version 330 core\n" + PHOTOSPHERE + BODY + """
in vec3 n,at;
in vec4 prop;  // temperature, limb darkening, brightness relative to the primary, component
layout(location=0) out vec4 outputColor;
layout(location=1) out vec4 stellarLight;
uniform float clock,detail,activity,pixel,diskOuter;
uniform vec3 center0,center1,tint0,tint1;
uniform float radius0,radius1,mass0,mass1,gain0,gain1,level0,level1;
uniform int customTint;
void main(){
    vec3 normal=normalize(n);
    if(normal.z<=0.)discard;
    bool second=prop.w>.5;
    vec3 from=at-(second?center1:center0);
    float radius=second?radius1:radius0,mass=second?mass1:mass0;
    // Whole-star brightness is compressed in gain; surface contrast stays stronger.
    float gain=clamp((second?gain1:gain0)*pow(max(prop.z,1e-9)/(second?level1:level0),.6),.004,6.);
    vec3 tint=customTint==1?(second?tint1:tint0):vec3(-1.),light;
    if(diskOuter>0.&&!second&&length(from)>radius*1.02){
        // Accretion disk: Keplerian shear winds the turbulence into trailing streaks.
        vec3 q=body(from)/diskOuter;float r=length(q.xz);
        float angle=atan(q.z,q.x)+2.6*log(r)-clock*.25/pow(max(r,.05),1.5);
        float streak=turb(vec3(r*30.,cos(angle)*2.,sin(angle)*2.))+.5*turb(vec3(r*85.,cos(angle)*5.,sin(angle)*5.));
        vec3 hue=blackbody(prop.x);hue/=max(hue.r,max(hue.g,hue.b));
        light=(tint.r>=0.?tint:hue)*gain*mix(1.,.35+.9*streak,detail)*smoothstep(1.,.93,r);
    }else{
        light=photosphere(normal,normalize(body(from)),pixel/radius,
            Photosphere(prop.x,prop.y,mass,radius,second?5.:1.,clock,activity,detail,gain,tint));
    }
    outputColor=vec4(light,1.);stellarLight=vec4(light,1.);
}
"""


def view_orientation(vector, spin, inclination, node):
    """Rotating-frame vector to observer view; matches orient() in variable.cpp."""
    x, y, z = vector
    u, v = x*math.cos(spin)-y*math.sin(spin), x*math.sin(spin)+y*math.cos(spin)
    y, z = v*math.cos(inclination)-z*math.sin(inclination), v*math.sin(inclination)+z*math.cos(inclination)
    return u*math.cos(node)-y*math.sin(node), u*math.sin(node)+y*math.cos(node), z


def mesh_spin(model):
    """Rotation phase of a Library surface; matches frame() and dynamicMesh() in variable.cpp."""
    if model.family in (1, 2):
        return 2*math.pi*(model.cycles % 1)+math.radians(model.get("omega"))
    if model.family == 13:
        return 2*math.pi*(model.cycles % 1)
    if model.family == 14:
        separation, total = model.get("separation")*6.957e8, (model.get("mass_a")+model.get("mass_b"))*1.98847e30
        orbital_days = 2*math.pi*math.sqrt(separation**3/(6.67430e-11*total))/86400
        return 2*math.pi*(model.cycles*model.period/orbital_days % 1)+math.pi/2
    return 0.


class StellarSurface:
    def __init__(self):
        from OpenGL import GL
        from OpenGL.GL.shaders import compileProgram, compileShader
        self.program = compileProgram(compileShader(VERTEX, GL.GL_VERTEX_SHADER), compileShader(FRAGMENT, GL.GL_FRAGMENT_SHADER), validate=False)
        self.vao = GL.glGenVertexArrays(1)
        self.buffer = GL.glGenBuffers(1)
        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buffer)
        for location, size, offset in ((0, 3, 0), (1, 3, 12), (2, 4, 24)):
            GL.glEnableVertexAttribArray(location)
            GL.glVertexAttribPointer(location, size, GL.GL_FLOAT, False, 40, ctypes.c_void_p(offset))
        GL.glBindVertexArray(0)
        self.key = self.mesh = None

    def stars(self, model, visual):
        """Centre, size and display brightness of each component of the current surface."""
        key = (model.family, model.values.tobytes(), model.extras.tobytes(), model.cycles)
        if key != self.key:
            self.mesh, self.key, self.uploaded = model.mesh(model.cycles), key, False
        mesh, result = self.mesh, []
        inclination, node, spin = math.radians(model.get("inclination")), math.radians(model.get("node")), mesh_spin(model)
        share = model.get("mass_b")/(model.get("mass_a")+model.get("mass_b"))
        for index in range(2 if model.binary else 1):
            center = (0., 0., 0.)
            if model.binary:
                center = view_orientation(((index-share)*model.get("separation"), 0, 0), spin, inclination, node)
            rows = mesh[mesh[:, 9] == index]
            if model.family == 14:
                radius = model.get("radius_"+"ab"[index])
                if index == 0:  # The white dwarf is the reference; the disk shares its component.
                    rows = rows[np.linalg.norm(rows[:, :3]-center, axis=1) < radius*1.01]
            else:
                radius = float(np.linalg.norm(rows[:, :3]-center, axis=1).mean())
            # Medians: a flare or spot must not re-scale the rest of the star.
            level = max(1e-9, float(np.median(rows[:, 8])))
            gain = min(3., (visual(model.get("temperature_a"))*level)**.2)
            result.append(dict(center=center, radius=radius, level=level, gain=gain, mass=model.get("mass_"+"ab"[index]),
                               temp=float(np.median(rows[:, 6])), limb=model.get("limb_"+"ab"[index])))
        return result

    def draw(self, model, stars, uniforms, tints, textures):
        """Draw the mesh prepared by stars() with the scene pass's scalar uniforms."""
        from OpenGL import GL
        GL.glUseProgram(self.program)
        GL.glBindVertexArray(self.vao)
        if not self.uploaded:
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.buffer)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, self.mesh.nbytes, self.mesh, GL.GL_DYNAMIC_DRAW)
            self.uploaded = True
        textures.bind(self.program)
        location = lambda name: GL.glGetUniformLocation(self.program, name)
        for name, value in {**uniforms, "diskOuter": model.get("disk_radius") if model.family == 14 else 0.}.items():
            GL.glUniform1f(location(name), value)
        for index, star in enumerate(stars):
            GL.glUniform3f(location(f"center{index}"), *star["center"])
            for name in ("radius", "mass", "gain", "level"):
                GL.glUniform1f(location(f"{name}{index}"), star[name])
        for index, tint in enumerate(tints or ()):
            GL.glUniform3f(location(f"tint{index}"), *tint)
        GL.glUniform1i(location("customTint"), int(bool(tints)))
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LESS)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, len(self.mesh))
        GL.glDisable(GL.GL_DEPTH_TEST)

    def close(self):
        from OpenGL import GL
        GL.glDeleteBuffers(1, [self.buffer])
        GL.glDeleteVertexArrays(1, [self.vao])
        GL.glDeleteProgram(self.program)
