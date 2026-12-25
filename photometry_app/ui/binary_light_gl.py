"""Realistic stellar scene for Binary Light Lab: photosphere, corona, sky and camera.

Everything here is display only; no pixel is ever integrated to calculate a flux.

A star is drawn from local temperature. Granules, spots and faculae are temperature
differences, and their colour and brightness both follow the Planck law. Granulation comes
from tileable frames of a 3-D convection simulation (data/stellar_convection.jpg) instead of
a noise function. The corona is artistic: a real one is far too faint to see beside its star.
The sky is a crop of NASA SVS Deep Star Maps 2020 (https://svs.gsfc.nasa.gov/4851/).
"""
from __future__ import annotations

from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
CONVECTION_SIZE, CONVECTION_FRAMES = 384, 18
# Texture units kept clear of the ones the camera passes rebind.
CONVECTION_UNIT, SKY_UNIT = 6, 7

VERTEX = """#version 330 core
out vec2 uv;
void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);uv=p;gl_Position=vec4(p*2.-1.,0.,1.);}
"""

PHOTOSPHERE = r"""
// Realistic photosphere for Binary Light Lab (GLSL 330 core and GLSL ES 300).
// Every feature is a local TEMPERATURE. Colour and brightness both follow from it,
// so spots go dark red and granules go hot white instead of looking painted on.

// Blackbody chromaticity in linear sRGB at unit luminance, 2000-40000 K, even in 1/T.
const vec3 BLACKBODY[16]=vec3[16](
    vec3(2.4743,0.6608,0.0189),
    vec3(2.3372,0.6985,0.0488),
    vec3(2.1996,0.7357,0.0855),
    vec3(2.0618,0.7722,0.1303),
    vec3(1.9244,0.8075,0.1848),
    vec3(1.7878,0.8414,0.2511),
    vec3(1.6528,0.8734,0.3315),
    vec3(1.5199,0.9031,0.4286),
    vec3(1.3902,0.9299,0.5455),
    vec3(1.2648,0.9530,0.6855),
    vec3(1.1450,0.9718,0.8522),
    vec3(1.0328,0.9854,1.0479),
    vec3(0.9303,0.9932,1.2731),
    vec3(0.8400,0.9947,1.5234),
    vec3(0.7642,0.9906,1.7871),
    vec3(0.7038,0.9827,2.0440));
vec3 blackbody(float T){
    float x=clamp((1./2000.-1./T)/(1./2000.-1./40000.),0.,1.)*15.;
    int i=int(min(floor(x),14.));
    return mix(BLACKBODY[i],BLACKBODY[i+1],x-float(i));
}
// Planck surface brightness at 550 nm relative to the Sun.
float visual(float T){return (exp(26160./5772.)-1.)/(exp(26160./T)-1.);}

vec3 hash3(vec3 p){
    p=fract(p*vec3(.1031,.1030,.0973));p+=dot(p,p.yxz+33.33);
    return fract((p.xxy+p.yxx)*p.zyx);
}
float vnoise(vec3 p){
    vec3 i=floor(p),f=fract(p);f=f*f*f*(f*(f*6.-15.)+10.);
    #define H(o) hash3(i+o).x
    return mix(mix(mix(H(vec3(0,0,0)),H(vec3(1,0,0)),f.x),mix(H(vec3(0,1,0)),H(vec3(1,1,0)),f.x),f.y),
               mix(mix(H(vec3(0,0,1)),H(vec3(1,0,1)),f.x),mix(H(vec3(0,1,1)),H(vec3(1,1,1)),f.x),f.y),f.z);
}
float turb(vec3 p){return .55*vnoise(p)+.29*vnoise(p*2.13+5.)+.16*vnoise(p*4.31+11.);}

// Baked frames of a 3-D convection simulation (tileable, looping). R is the emergent
// temperature, zero mean and unit deviation after decoding. Mipmaps average real contrast
// away with distance, so unresolved granules melt into a smooth disk instead of sand.
uniform sampler2DArray convection;
const float FRAMES=18.,TEXELS=384.;
float layer(vec2 p,float lod,float t){
    float f=mod(t,FRAMES),i=floor(f);
    return mix(textureLod(convection,vec3(p,i),lod).r,textureLod(convection,vec3(p,mod(i+1.,FRAMES)),lod).r,f-i);
}
// Stochastic hexagonal tiling: three randomly shifted and turned copies, so no repeat shows.
float untiled(vec2 p,float lod,float t){
    vec2 q=mat2(1.,0.,-.57735,1.1547)*p*1.6,b=floor(q),f=fract(q);
    float side=step(1.,f.x+f.y);
    vec3 w=side<.5?vec3(1.-f.x-f.y,f.x,f.y):vec3(f.x+f.y-1.,1.-f.y,1.-f.x);
    vec2 v[3]=vec2[3](b+side,b+vec2(1.,0.),b+vec2(0.,1.));
    w=pow(w,vec3(5.));w/=w.x+w.y+w.z;
    float sum=0.;
    for(int i=0;i<3;++i){
        if(w[i]<.01)continue;
        vec3 h=hash3(vec3(v[i],4.));float a=6.2832*h.z;
        sum+=w[i]*(layer(mat2(cos(a),-sin(a),sin(a),cos(a))*p+h.xy,lod,t+h.x*18.)-.5);
    }
    return sum/sqrt(dot(w,w));
}
// Equal-angle cube faces keep the cells undistorted; q is a unit vector, F tiles per radius.
float granules(vec3 q,float F,float foot,float t){
    float lod=log2(max(F*foot*TEXELS,1.));
    vec3 k=pow(abs(q),vec3(24.));k/=k.x+k.y+k.z;float g=0.;
    if(k.x>.02)g+=k.x*untiled(atan(q.yz/q.x)*F+sign(q.x)*3.1,lod,t);
    if(k.y>.02)g+=k.y*untiled(atan(q.zx/q.y)*F+sign(q.y)*5.3+20.,lod,t);
    if(k.z>.02)g+=k.z*untiled(atan(q.xy/q.z)*F+sign(q.z)*7.7+40.,lod,t);
    return g*6.;
}

// gain: display brightness of the whole star. tint: custom colour, or a negative red for none.
struct Photosphere{float T,limb,mass,radius,seed,time,activity,granulation,gain;vec3 tint;};

// n: normal toward the observer. q: the same point in the star's rotating frame.
// pixel: size of one screen pixel in stellar radii.
vec3 photosphere(vec3 n,vec3 q,float pixel,Photosphere s){
    float mu=clamp(n.z,0.,1.),foot=pixel/max(mu,.2);
    // Envelopes hotter than about 7500 K are radiative: no solar-type granules or spots.
    float convective=1.-smoothstep(6700.,8300.,s.T);
    vec3 k=q+s.seed*17.3;
    // Cells scale with pressure scale height, T R^2/M, relative to the radius. Real solar
    // granules are ~1/1400 of the disk; enlarged here, but relative sizes are kept.
    float F=clamp(3.4*pow(s.T/5772.*s.radius/s.mass,-.6),.26,6.);
    float g=granules(q,F,foot,s.time*2.+s.seed);
    g+=.3*granules(q.yzx,F*.23,foot,s.time*.4+s.seed);
    float broad=turb(k*4.+s.time*.02)-.5;
    // Active regions: a few spot pairs in two latitude belts.
    float umbra=0.,penumbra=0.,plage=0.,magnetic=s.activity*convective;
    float cool=1.-smoothstep(3300.,5200.,s.T);
    if(magnetic>0.){
        for(int i=0;i<8;++i){
            vec3 h=hash3(vec3(float(i)*3.7+1.,s.seed*5.1+2.,9.));
            if(h.z>.3+.7*magnetic)continue;
            float lon=6.2832*h.x,lat=(i%2==0?1.:-1.)*mix(.1,.5+.4*cool,h.y);
            float size=mix(.022,.10,pow(h.z/(.3+.7*magnetic),4.))*(1.+.9*cool);
            vec3 centre=vec3(cos(lat)*sin(lon),sin(lat),cos(lat)*cos(lon));
            if(distance(q,centre)>size*9.)continue;
            float near=distance(q,centre);
            plage=max(plage,exp(-near*near/(size*size*12.)));
            vec3 east=vec3(cos(lon),0.,-sin(lon)),north=cross(centre,east);
            int members=2+int(h.x*41.)%5;
            for(int j=0;j<members;++j){
                vec3 w=hash3(vec3(float(i)+.5,float(j)+4.,s.seed+7.));
                float r=size*(j==0?1.:mix(.12,.6,w.z*w.z));
                float along=j==0?0.:(j==1?-3.4-w.x:-4.2*w.x+.4)*size;
                vec3 c=normalize(centre+east*along+north*((w.y-.5)*(j==0?0.:1.7)*size-along*.12));
                vec3 v=q-c;float d=length(v);
                if(d>r*2.)continue;
                // Ragged outline, then fine filaments running radially through the penumbra.
                vec3 e=v/r;float aaR=foot/r;
                float ragged=turb(e*1.5+w*20.)-.5,rays=turb(normalize(v+1e-6)*7.+w*31.+d/r*.8)-.5;
                float hair=vnoise(normalize(v+1e-6)*34.+w*9.+d/r*1.1)-.5;rays=mix(rays,.45*rays+hair,smoothstep(.10,.03,aaR));
                float x=d/r*(1.+.9*ragged)+rays*(.10+.30*smoothstep(.55,.9,d/r)),aa=.03+foot/r;
                float full=smoothstep(.012,.03,r);  // small pores have no penumbra
                umbra=max(umbra,1.-smoothstep(mix(.75,.42,full)-aa,mix(.85,.52,full)+aa,x));
                penumbra=max(penumbra,(1.-smoothstep(.90-aa,1.02+aa,x))*(1.+.9*rays));
            }
        }
    }
    float quiet=1.-clamp(penumbra,0.,1.)*.75;
    float dT=.021*min(s.T/5772.,1.)*g*quiet*convective*s.granulation
            +(.022*convective+.004)*broad*s.granulation;
    // Faculae: magnetic network that shows only toward the limb.
    dT+=.020*plage*pow(1.-mu,1.3)*smoothstep(.35,.75,turb(k*26.))*magnetic*2.;
    float T=s.T*(1.+dT);
    T*=1.-.082*clamp(penumbra,0.,1.3);
    T=mix(T,s.T*mix(.63,.80,cool),umbra);
    // Limb darkening is stronger in blue than in red, so the edge warms as it dims.
    vec3 u=clamp(s.limb*vec3(.86,1.,1.17),0.,1.);
    vec3 limb=1.-u*(1.-mu);
    // Photographic grade, display only. Brightness between stars is compressed to fit a
    // screen; contrast and colour within a star are deepened, as through a solar filter.
    vec3 hue=blackbody(T);hue=pow(hue/max(hue.r,max(hue.g,hue.b)),vec3(1.35,mix(mix(2.1,1.45,smoothstep(3600.,5800.,s.T)),.95,smoothstep(6000.,8500.,s.T)),2.1));
    if(s.tint.r>=0.)hue=s.tint;
    return hue*pow(limb,mix(vec3(1.7,2.,2.3),vec3(2.1,1.95,1.6),smoothstep(6000.,8500.,s.T)))*s.gain*pow(visual(T)/visual(s.T),1.4);
}

// Camera-like curve on the peak channel: keeps hue, then lets only true highlights go white.
vec3 develop(vec3 c,float exposure){
    c*=exposure*1.3;
    float m=max(c.r,max(c.g,c.b));if(m<1e-6)return vec3(0.);
    float t=pow(1.-exp(-m*(.75+.3*m)),1.3);
    // Highlights shift red to orange to yellow to white, as film and sensors do.
    vec3 film=pow(1.-exp(-c*(.75+.3*m)),vec3(1.3));
    vec3 o=mix(c/m*t,film,.35+.5*smoothstep(.6,3.,m));
    o=mix(o,vec3(t),.35*smoothstep(1.6,5.,m));
    return mix(o*12.92,1.055*pow(o,vec3(1./2.4))-.055,step(.0031308,o));
}
"""

# Turns an observer-view vector into the star's rotating frame; y is the spin axis.
BODY = """
uniform float spin,incl,node;
vec3 body(vec3 v){
    float cn=cos(node),sn=sin(node);v.xy=vec2(v.x*cn+v.y*sn,v.y*cn-v.x*sn);
    vec3 e=vec3(0.,cos(incl),sin(incl)),axis=vec3(0.,-sin(incl),cos(incl));
    float a=v.x,b=dot(v,e),c=cos(spin),s=sin(spin);
    return vec3(a*c+b*s,dot(v,axis),b*c-a*s);
}
"""

SCENE_FRAGMENT = "#version 330 core\n" + PHOTOSPHERE + BODY + """
in vec2 uv;
layout(location=0) out vec4 outputColor;
layout(location=1) out vec4 stellarLight;
uniform vec2 viewport;
uniform vec3 center0,center1,tint0,tint1;
uniform float radius0,radius1,temp0,temp1,limb0,limb1,mass0,mass1,gain0,gain1;
uniform float extent,clock,sky,detail,activity,corona,milky;
uniform int customTint,disks;  // disks: 0 when a mesh pass draws the surfaces instead
uniform sampler2D skyMap;
// Field stars: many faint, few bright, blackbody colours, a round point-spread function.
vec3 field(vec2 px){
    vec3 sum=vec3(0.);float scale=viewport.y/1000.;
    for(int l=0;l<3;++l){
        float size=(l==0?26.:l==1?64.:190.)*scale;
        vec2 g=floor(px/size);vec3 h=hash3(vec3(g,float(l)*7.+3.)),k=hash3(vec3(g,float(l)*7.+31.));
        vec2 d=px-(g+.15+.7*h.xy)*size;
        float peak=(l==0?.06:l==1?.2:.8)*pow(max(k.x,.04),2.5)*step(k.z,.72);
        float w=max(.75,.8*scale)*(l==2?1.25:1.);
        sum+=blackbody(mix(3300.,12000.,k.y*k.y))*peak*exp(-dot(d,d)/(2.*w*w));
    }
    return sum;
}
// Artistic corona: streamers of drifting noise, brightest at the limb.
vec3 coronaLight(vec2 p,vec3 c,Photosphere s){
    if(s.radius<=0.)return vec3(0.);
    vec2 a=(p-c.xy)/s.radius;float r=length(a);if(r>7.||r<1e-4)return vec3(0.);
    vec2 d=a/r;float h=max(r-1.,0.),t=clock*.35;
    vec3 k=vec3(d*2.6,s.seed*3.);
    float bend=(turb(vec3(d*2.,h*.5-t*.2+s.seed))-.5)*1.1*h/(1.+h);
    float q=cos(bend),w=sin(bend);k.xy=mat2(q,-w,w,q)*k.xy;
    float broad=turb(vec3(k.xy,k.z+h*.35-t*.25));
    float fine=turb(vec3(k.xy*4.6,k.z+h*.9-t*.6));
    float hair=turb(vec3(k.xy*15.,k.z+h*1.6-t));
    float ray=smoothstep(.28,.78,broad)*(.45+.75*fine)*(.6+.8*hair);
    float reach=1./(.35+.9*broad);
    float glowing=.42*exp(-h*7.)*(.5+fine)+.75*ray*exp(-h*2.1*reach)+.05/pow(max(r,1.),3.);
    vec3 hue=blackbody(max(s.T*1.12,3600.));hue/=max(hue.r,max(hue.g,hue.b));
    if(s.tint.r>=0.)hue=s.tint;
    return hue*glowing*min(s.gain,2.5)*smoothstep(7.,3.,r);
}
vec4 disk(vec2 p,vec3 c,Photosphere s,float px){
    vec2 a=(p-c.xy)/s.radius;float r=length(a),foot=px/s.radius;
    float cover=clamp((1.-r)/foot+.5,0.,1.);
    if(cover<=0.)return vec4(0.);
    a*=min(1.,.9995/max(r,1e-6));
    vec3 n=vec3(a,sqrt(max(0.,1.-dot(a,a))));
    return vec4(photosphere(n,body(n),foot,s),cover);
}
void main(){
    vec2 p=(uv*2.-1.)*vec2(viewport.x/viewport.y,1.)*extent;float px=2.*extent/viewport.y;
    vec3 ta=customTint==1?tint0:vec3(-1.),tb=customTint==1?tint1:vec3(-1.);
    Photosphere sa=Photosphere(temp0,limb0,mass0,radius0,1.,clock,activity,detail,gain0,ta);
    Photosphere sb=Photosphere(temp1,limb1,mass1,radius1,5.,clock,activity,detail,gain1,tb);
    vec4 a=vec4(0.),b=vec4(0.);
    if(disks==1){a=disk(p,center0,sa,px);b=disk(p,center1,sb,px);}
    bool first=center0.z>center1.z;
    vec4 back=first?b:a,front=first?a:b;
    vec3 light=back.rgb*back.a*(1.-front.a)+front.rgb*front.a;
    float open=(1.-back.a)*(1.-front.a);
    vec3 halo=corona>0.?(coronaLight(p,center0,sa)+coronaLight(p,center1,sb))*corona*.42:vec3(0.);
    vec2 m=(uv-.5)*vec2(viewport.x/viewport.y,1.);m=mat2(.94,-.34,.34,.94)*m;
    vec3 band=pow(texture(skyMap,vec2(.5)+vec2(m.x,-m.y)*.56).rgb,vec3(2.2))*.2*milky;
    outputColor=vec4(light+(halo+sky*field(uv*viewport)+band)*open,1.);
    // Only visible photosphere seeds the glare, so an eclipsed star leaves no halo behind.
    stellarLight=vec4(light,1.);
}
"""

DOWN_FRAGMENT = """#version 330 core
in vec2 uv;out vec4 outputColor;uniform sampler2D source;uniform vec2 texel;
void main(){
    vec3 s=texture(source,uv).rgb*4.;
    for(int i=0;i<4;++i){
        vec2 d=vec2(i%2==0?-1.:1.,i<2?-1.:1.);
        s+=texture(source,uv+d*texel).rgb*2.;
        s+=texture(source,uv+(i<2?vec2(d.x*2.,0.):vec2(0.,d.x*2.))*texel).rgb;
    }
    outputColor=vec4(s/16.,1.);
}
"""

UP_FRAGMENT = """#version 330 core
in vec2 uv;out vec4 outputColor;uniform sampler2D source,wide;uniform vec2 texel;
void main(){
    vec3 s=vec3(0.);
    for(int y=-1;y<=1;++y)for(int x=-1;x<=1;++x)
        s+=texture(wide,uv+vec2(x,y)*texel).rgb*float((2-abs(x))*(2-abs(y)));
    outputColor=vec4(texture(source,uv).rgb+s/16.,1.);
}
"""

COMPOSITE_FRAGMENT = "#version 330 core\n" + PHOTOSPHERE + """
in vec2 uv;out vec4 outputColor;uniform sampler2D scene,glare;uniform float glow,exposure;
void main(){
    vec3 light=texture(scene,uv).rgb;
    if(glow>0.)light+=texture(glare,uv).rgb*glow*.055;
    light=develop(light,exposure);
    // Half-level dither removes banding in the dark halo.
    outputColor=vec4(light+(hash3(vec3(gl_FragCoord.xy,1.)).x-.5)/255.,1.);
}
"""


def adaptive_exposure(fill):
    """Eye-like response: distant stars dazzle; closing in stops down to show the surface.

    fill is the largest star's reference radius over half the view height. Reference, not
    current, radii keep pulsating stars from changing the exposure.
    """
    x = min(1., max(0., (fill-.12)/.55))
    return 1.7-.75*x*x*(3-2*x)


def _pixels(name, image_format):
    from PySide6.QtGui import QImage
    image = QImage(str(DATA / name))
    if image.isNull():
        raise RuntimeError(f"Stellar surface data is missing or unreadable: {name}")
    image = image.convertToFormat(image_format)
    return image.width(), image.height(), image.bytesPerLine(), bytes(image.constBits())


class StellarTextures:
    """The convection frames and sky shared by the disk and mesh passes."""

    def __init__(self):
        from OpenGL import GL
        from PySide6.QtGui import QImage
        width, height, stride, data = _pixels("stellar_convection.jpg", QImage.Format.Format_Grayscale8)
        size, frames = CONVECTION_SIZE, CONVECTION_FRAMES
        if (width, height, stride) != (size, size*frames, size):
            raise RuntimeError("The stellar convection texture has an unexpected size.")
        sky_width, sky_height, sky_stride, sky = _pixels("stellar_sky.jpg", QImage.Format.Format_RGBA8888)
        if sky_stride != sky_width*4:
            raise RuntimeError("The stellar sky texture has an unexpected layout.")
        self.convection, self.sky = (int(name) for name in GL.glGenTextures(2))
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        GL.glActiveTexture(GL.GL_TEXTURE0+CONVECTION_UNIT)
        GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, self.convection)
        GL.glTexImage3D(GL.GL_TEXTURE_2D_ARRAY, 0, GL.GL_R8, size, size, frames, 0, GL.GL_RED, GL.GL_UNSIGNED_BYTE, data)
        GL.glActiveTexture(GL.GL_TEXTURE0+SKY_UNIT)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.sky)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, sky_width, sky_height, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, sky)
        for unit, target, wrap in ((CONVECTION_UNIT, GL.GL_TEXTURE_2D_ARRAY, GL.GL_REPEAT), (SKY_UNIT, GL.GL_TEXTURE_2D, GL.GL_MIRRORED_REPEAT)):
            GL.glActiveTexture(GL.GL_TEXTURE0+unit)
            GL.glGenerateMipmap(target)
            GL.glTexParameteri(target, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR)
            GL.glTexParameteri(target, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
            for axis in (GL.GL_TEXTURE_WRAP_S, GL.GL_TEXTURE_WRAP_T):
                GL.glTexParameteri(target, axis, wrap)
            GL.glBindTexture(target, 0)
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 4)
        GL.glActiveTexture(GL.GL_TEXTURE0)

    def bind(self, program):
        from OpenGL import GL
        GL.glActiveTexture(GL.GL_TEXTURE0+CONVECTION_UNIT)
        GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, self.convection)
        GL.glActiveTexture(GL.GL_TEXTURE0+SKY_UNIT)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.sky)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        # An absent uniform has location -1, which OpenGL ignores.
        GL.glUniform1i(GL.glGetUniformLocation(program, "convection"), CONVECTION_UNIT)
        GL.glUniform1i(GL.glGetUniformLocation(program, "skyMap"), SKY_UNIT)

    def release(self):
        from OpenGL import GL
        GL.glActiveTexture(GL.GL_TEXTURE0+CONVECTION_UNIT)
        GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, 0)
        GL.glActiveTexture(GL.GL_TEXTURE0+SKY_UNIT)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glActiveTexture(GL.GL_TEXTURE0)

    def close(self):
        from OpenGL import GL
        GL.glDeleteTextures(2, [self.convection, self.sky])


class StellarCamera:
    """Floating-point scene, a wide-winged glare pyramid, and the exposure transfer."""

    LEVELS = 8

    def __init__(self):
        from OpenGL import GL
        from OpenGL.GL.shaders import compileProgram, compileShader
        self.programs = {}
        self.targets = []
        self.multisample = None
        self.size = None
        try:
            for name, fragment in (("down", DOWN_FRAGMENT), ("up", UP_FRAGMENT), ("composite", COMPOSITE_FRAGMENT)):
                # The composite only borrows helpers from the photosphere source, so a driver
                # may validate it before its unused convection sampler has a texture.
                self.programs[name] = compileProgram(compileShader(VERTEX, GL.GL_VERTEX_SHADER),
                                                     compileShader(fragment, GL.GL_FRAGMENT_SHADER), validate=False)
        except Exception:
            self.close()
            raise

    def _release_targets(self):
        from OpenGL import GL
        for framebuffer, textures, _, _ in self.targets:
            GL.glDeleteFramebuffers(1, [framebuffer])
            GL.glDeleteTextures(len(textures), textures)
        self.targets.clear()
        if self.multisample:
            framebuffer, buffers = self.multisample
            GL.glDeleteFramebuffers(1, [framebuffer])
            GL.glDeleteRenderbuffers(len(buffers), buffers)
            self.multisample = None
        self.size = None

    def close(self):
        from OpenGL import GL
        self._release_targets()
        for program in self.programs.values():
            GL.glDeleteProgram(program)
        self.programs = {}

    def _target(self, width, height, count=1):
        from OpenGL import GL
        framebuffer = int(GL.glGenFramebuffers(1))
        textures = []
        # Register resources immediately so even an allocation failure is cleaned up.
        self.targets.append((framebuffer, textures, width, height))
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, framebuffer)
        for index in range(count):
            texture = int(GL.glGenTextures(1))
            textures.append(texture)
            GL.glBindTexture(GL.GL_TEXTURE_2D, texture)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA16F, width, height, 0, GL.GL_RGBA, GL.GL_FLOAT, None)
            for axis in (GL.GL_TEXTURE_WRAP_S, GL.GL_TEXTURE_WRAP_T):
                GL.glTexParameteri(GL.GL_TEXTURE_2D, axis, GL.GL_CLAMP_TO_EDGE)
            for parameter in (GL.GL_TEXTURE_MIN_FILTER, GL.GL_TEXTURE_MAG_FILTER):
                GL.glTexParameteri(GL.GL_TEXTURE_2D, parameter, GL.GL_LINEAR)
            GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0+index, GL.GL_TEXTURE_2D, texture, 0)
        GL.glDrawBuffers(count, [GL.GL_COLOR_ATTACHMENT0+index for index in range(count)])
        self._check()

    @staticmethod
    def _check():
        from OpenGL import GL
        if GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("Could not create the stellar HDR framebuffer.")

    def _multisampled(self, width, height):
        """Depth-tested, 4x antialiased target for mesh surfaces; disks antialias analytically."""
        from OpenGL import GL
        framebuffer = int(GL.glGenFramebuffers(1))
        buffers = [int(name) for name in GL.glGenRenderbuffers(3)]
        self.multisample = framebuffer, buffers
        samples = min(4, int(GL.glGetIntegerv(GL.GL_MAX_SAMPLES)))
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, framebuffer)
        for buffer, storage, attachment in zip(buffers, (GL.GL_RGBA16F, GL.GL_RGBA16F, GL.GL_DEPTH_COMPONENT24),
                                               (GL.GL_COLOR_ATTACHMENT0, GL.GL_COLOR_ATTACHMENT1, GL.GL_DEPTH_ATTACHMENT)):
            GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, buffer)
            GL.glRenderbufferStorageMultisample(GL.GL_RENDERBUFFER, samples, storage, width, height)
            GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, attachment, GL.GL_RENDERBUFFER, buffer)
        GL.glDrawBuffers(2, [GL.GL_COLOR_ATTACHMENT0, GL.GL_COLOR_ATTACHMENT1])
        self._check()

    def begin(self, width, height, mesh=False):
        from OpenGL import GL
        GL.glActiveTexture(GL.GL_TEXTURE0)
        try:
            if self.size != (width, height):
                self._release_targets()
                self._target(width, height, 2)
                w, h = width//2, height//2
                sizes = []
                while len(sizes) < self.LEVELS and (not sizes or min(w, h) >= 4):
                    sizes.append((max(1, w), max(1, h)))
                    w, h = w//2, h//2
                for w, h in sizes+sizes[:-1]:
                    self._target(w, h)
                self.levels = len(sizes)
                self.size = (width, height)
            if mesh and not self.multisample:
                self._multisampled(width, height)
        except Exception:
            self._release_targets()
            raise
        self.mesh = mesh
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.multisample[0] if mesh else self.targets[0][0])
        GL.glViewport(0, 0, width, height)
        if mesh:
            GL.glDepthMask(True)
            GL.glClear(GL.GL_DEPTH_BUFFER_BIT)

    def _pass(self, program, target, textures, texel=None):
        from OpenGL import GL
        framebuffer, _, width, height = target
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, framebuffer)
        GL.glViewport(0, 0, width, height)
        GL.glUseProgram(program)
        for unit, (name, texture) in enumerate(textures.items()):
            GL.glActiveTexture(GL.GL_TEXTURE0+unit)
            GL.glBindTexture(GL.GL_TEXTURE_2D, texture)
            GL.glUniform1i(GL.glGetUniformLocation(program, name), unit)
        if texel:
            GL.glUniform2f(GL.glGetUniformLocation(program, "texel"), 1/texel[2], 1/texel[3])

    def finish(self, framebuffer, glow, exposure):
        from OpenGL import GL
        width, height = self.size
        scene = self.targets[0]
        if self.mesh:
            GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, self.multisample[0])
            GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, scene[0])
            for index in range(2):
                GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT0+index)
                GL.glDrawBuffers(2, [GL.GL_COLOR_ATTACHMENT0+k if k == index else GL.GL_NONE for k in range(2)])
                GL.glBlitFramebuffer(0, 0, width, height, 0, 0, width, height, GL.GL_COLOR_BUFFER_BIT, GL.GL_NEAREST)
            GL.glDrawBuffers(2, [GL.GL_COLOR_ATTACHMENT0, GL.GL_COLOR_ATTACHMENT1])
        glare = scene
        if glow > 0:
            down, up = self.targets[1:1+self.levels], self.targets[1+self.levels:]
            source, texture = scene, scene[1][1]
            for target in down:
                self._pass(self.programs["down"], target, {"source": texture}, source)
                GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)
                source, texture = target, target[1][0]
            glare = down[-1]
            for level in range(self.levels-2, -1, -1):
                self._pass(self.programs["up"], up[level], {"source": down[level][1][0], "wide": glare[1][0]}, glare)
                GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)
                glare = up[level]
        program = self.programs["composite"]
        self._pass(program, (framebuffer, None, width, height), {"scene": scene[1][0], "glare": glare[1][0]})
        GL.glUniform1i(GL.glGetUniformLocation(program, "convection"), CONVECTION_UNIT)
        GL.glUniform1f(GL.glGetUniformLocation(program, "glow"), glow)
        GL.glUniform1f(GL.glGetUniformLocation(program, "exposure"), exposure)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)
        for unit in (1, 0):
            GL.glActiveTexture(GL.GL_TEXTURE0+unit)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
