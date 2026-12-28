#pragma once
#include <string>

// CAst: the Artistic version of Cluster Flow: a cosmological volume's dark matter, particle by
// particle, or the gas's density, temperature and compression in violet colors, both with a
// soft glow. It draws nothing the simulation did not form. art_renderer.hpp owns the passes.
namespace cluster_art {
inline const std::string vertex = R"GLSL(#version 330 core
out vec2 uv;
void main() {
    vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
    uv=p;gl_Position=vec4(p*2.-1.,0.,1.);
}
)GLSL";

inline const std::string gasFragment = R"GLSL(#version 330 core
in vec2 uv;
out vec4 outputColor;
uniform sampler3D field;
uniform vec3 eye,forward,right,up;
uniform vec2 viewport;
uniform float gridSize,backgroundDensity,boxScale,gain,fadeStart,sliceWidth,slicePosition;
uniform int samples;
// Tricubic B-spline from eight linear lookups: no visible grid cells.
vec4 smoothField(vec3 p) {
    vec3 x=p*gridSize-.5,i=floor(x),f=x-i,g=1.-f;
    vec3 w0=g*g*g/6.,w1=2./3.-.5*f*f*(2.-f),w2=2./3.-.5*g*g*(2.-g),w3=f*f*f/6.;
    vec3 g0=w0+w1,g1=w2+w3,a=(i-.5+w1/g0)/gridSize,b=(i+1.5+w3/g1)/gridSize;
    vec4 low=g0.y*(g0.x*texture(field,a)+g1.x*texture(field,vec3(b.x,a.yz)))
            +g1.y*(g0.x*texture(field,vec3(a.x,b.y,a.z))+g1.x*texture(field,vec3(b.xy,a.z)));
    vec4 high=g0.y*(g0.x*texture(field,vec3(a.xy,b.z))+g1.x*texture(field,vec3(b.x,a.y,b.z)))
             +g1.y*(g0.x*texture(field,vec3(a.x,b.yz))+g1.x*texture(field,b));
    return g0.z*low+g1.z*high;
}
void main() {
    vec2 screen=(uv*2.-1.)*vec2(viewport.x/viewport.y,1.);
    vec3 ray=normalize(forward+right*screen.x*.40+up*screen.y*.40);
    ray=mix(ray,vec3(1e-6),vec3(lessThan(abs(ray),vec3(1e-6))));
    vec3 t0=(vec3(-1.)-eye)/ray,t1=(vec3(1.)-eye)/ray,nearV=min(t0,t1),farV=max(t0,t1);
    float enter=max(max(max(nearV.x,nearV.y),nearV.z),0.),leave=min(min(farV.x,farV.y),farV.z);
    vec3 light=vec3(0.);float transmission=1.;
    if(leave>enter) {
        float ds=(leave-enter)/float(samples);
        float t=enter+ds*fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));
        for(int i=0;i<512;++i,t+=ds) {
            if(i>=samples || transmission<.02) break;
            vec3 p=eye+ray*t;
            if(abs(p.z-slicePosition)>sliceWidth) continue;
            if(texture(field,p*.5+.5).r<backgroundDensity*.9) continue;
            // No visible cube: thin out toward its faces.
            vec3 faces=1.-smoothstep(vec3(fadeStart),vec3(1.),abs(p));
            float edge=faces.x*faces.y*faces.z;
            if(edge<=0.) continue;
            vec4 f=smoothField(p*.5+.5);
            float rho=max(0.,f.r-backgroundDensity);
            float heat=clamp(log(1.+f.b*900.)/2.4,0.,1.),dense=clamp(log(1.+rho*9.)/2.4,0.,1.);
            // Blue filaments, violet halos, magenta cores; gas heated by outbursts glows ember.
            vec3 color=mix(vec3(.05,.16,.60),vec3(.34,.16,.86),smoothstep(.05,.55,dense));
            color=mix(color,vec3(.86,.22,.72),smoothstep(.35,.95,max(dense*.85,heat)));
            color=mix(color,vec3(1.,.42,.20),smoothstep(.55,1.,heat)*.75);
            color+=vec3(.05,.175,.275)*clamp(f.a*.35,0.,1.);
            float alpha=1.-exp(-pow(rho,.86)*edge*ds*boxScale*2.2);
            light+=transmission*alpha*color*gain;
            transmission*=1.-.55*alpha;
        }
    }
    outputColor=vec4(light,1.);
}
)GLSL";

// Dark matter is drawn into six pictures side by side, each half the size of the one before:
// a particle spreads over the space it represents, and wide soft ones go to the small pictures.
inline const std::string webLevels = R"GLSL(#version 330 core
uniform vec2 viewport,atlas;
const int levels=6;
const float gutter=16.;
vec4 region(int level) { // Corner and size in pixels.
    if(level==0) return vec4(0.,0.,viewport);
    float y=0.;
    for(int i=1;i<level;++i) y+=ceil(viewport.y/exp2(float(i)))+gutter;
    return vec4(viewport.x+gutter,y,ceil(viewport/exp2(float(level))));
}
)GLSL";
inline const std::string matterRamp = R"GLSL(
// From blue where matter is sparse to gold where it is packed.
vec3 ramp(float t) {
    t=clamp(t,0.,1.)*4.;
    vec3 a=vec3(.04,.09,.34),b=vec3(.20,.16,.70),c=vec3(.62,.22,.72),d=vec3(1.,.50,.30),e=vec3(1.,.86,.60);
    if(t<1.) return mix(a,b,t);
    if(t<2.) return mix(b,c,t-1.);
    if(t<3.) return mix(c,d,t-2.);
    return mix(d,e,t-3.);
}
)GLSL";
inline const std::string webVertex = webLevels+matterRamp+R"GLSL(
layout(location=0) in vec4 before; // Position in the cube and coded density, at four moments.
layout(location=1) in vec4 here;
layout(location=2) in vec4 next;
layout(location=3) in vec4 after;
uniform vec3 eye,forward,right,up,focus;
uniform vec3 gaps; // Time between the moments.
uniform float blend,spacing,particleLight,depthShown,densityLow,densityRange;
flat out vec3 color;
flat out float spread;
vec3 beside(vec3 p,vec3 home) {return p-round(p-home);} // The nearest copy in the repeating cube.
void main() {
    vec3 p1=here.xyz,p0=beside(before.xyz,p1),p2=beside(next.xyz,p1),p3=beside(after.xyz,p2);
    float h=max(gaps.y,1e-6),t=blend;
    vec3 v1=gaps.x>1e-6?(p2-p0)/(gaps.x+h):(p2-p1)/h,v2=gaps.z>1e-6?(p3-p1)/(h+gaps.z):(p2-p1)/h;
    float t2=t*t,t3=t2*t;
    vec3 p=(2.*t3-3.*t2+1.)*p1+(t3-2.*t2+t)*h*v1+(3.*t2-2.*t3)*p2+(t3-t2)*h*v2;
    p=fract(p)*2.-1.;
    float density=exp2(mix(here.w,next.w,t)*densityRange+densityLow);
    vec3 offset=p-eye;
    float depth=dot(offset,forward),scale=viewport.y/(.80*max(depth,.03));
    float size=max(.75,.56*spacing/pow(max(density,.05),1./3.)*scale);
    int level=clamp(int(floor(log2(size/.75))),0,levels-1);
    float shrink=exp2(float(level));
    // Thin out toward the cube's faces, outside the slab on show, and close to the camera.
    vec3 faces=smoothstep(vec3(0.),vec3(.14),1.-abs(p));
    float light=faces.x*faces.y*faces.z*smoothstep(.04,.30,depth);
    if(depthShown<.999) light*=1.-smoothstep(depthShown*.85,depthShown*1.05,abs(dot(p-focus,forward)));
    light*=particleLight*(.35+pow(density,.12))*scale*scale;
    vec4 place=region(level);
    vec2 at=(.5+.5*vec2(dot(offset,right)*viewport.y/viewport.x,dot(offset,up))/(.40*max(depth,.03)))*place.zw;
    spread=min(size/shrink,1.6);
    color=light*ramp(log2(density+.3)*.30103/2.6+.2)/(6.2831853*size*size);
    gl_PointSize=ceil(6.*spread)+1.;
    gl_Position=vec4((place.xy+at)/atlas*2.-1.,0.,1.);
    if(light<=0. || depth<.04 || any(lessThan(at,vec2(-3.))) || any(greaterThan(at,place.zw+3.))) gl_Position=vec4(2.,2.,2.,1.);
}
)GLSL";
inline const std::string webFragment = R"GLSL(#version 330 core
flat in vec3 color;
flat in float spread;
out vec4 outputColor;
void main() {
    vec2 d=(gl_PointCoord-.5)*(ceil(6.*spread)+1.);
    outputColor=vec4(color*exp(-dot(d,d)/(2.*spread*spread)),0.);
}
)GLSL";
inline const std::string webJoinFragment = webLevels+R"GLSL(
in vec2 uv;
out vec4 outputColor;
uniform sampler2D source;
// Smooth enlargement: a cubic B-spline from four lookups.
vec3 enlarged(vec4 place) {
    vec2 x=clamp(uv*place.zw,vec2(1.5),place.zw-1.5)-.5,i=floor(x),f=x-i,g=1.-f;
    vec2 w0=g*g*g/6.,w1=2./3.-.5*f*f*(2.-f),w2=2./3.-.5*g*g*(2.-g),w3=f*f*f/6.;
    vec2 s0=w0+w1,s1=w2+w3,a=(place.xy+i-.5+w1/s0)/atlas,b=(place.xy+i+1.5+w3/s1)/atlas;
    return s0.y*(s0.x*texture(source,a).rgb+s1.x*texture(source,vec2(b.x,a.y)).rgb)
          +s1.y*(s0.x*texture(source,vec2(a.x,b.y)).rgb+s1.x*texture(source,b).rgb);
}
void main() {
    vec3 light=texelFetch(source,ivec2(gl_FragCoord.xy),0).rgb;
    for(int i=1;i<levels;++i) light+=enlarged(region(i));
    outputColor=vec4(light,1.);
}
)GLSL";

// The paths of gas tracers. One instance is one tracer between two recorded moments; its curve
// passes through the recorded places. Light is shared out by time, so matter that lingers glows
// and fast matter leaves a fine streak.
inline const std::string streamVertex = "#version 330 core\n"+matterRamp+R"GLSL(
layout(location=0) in vec4 before; // Place in the cube and coded density.
layout(location=1) in vec4 here;
layout(location=2) in vec4 next;
layout(location=3) in vec4 after;
layout(location=4) in vec4 endA; // The same tracer around the time on show: its trail's color.
layout(location=5) in vec4 endB;
uniform vec3 eye,forward,right,up,focus;
uniform vec3 gaps;
uniform vec2 viewport,shown,age; // Part of the interval on show; age at its ends, 0 oldest to 1 now.
uniform float parts,endBlend,streamLight,depthShown,sliceWidth,slicePosition,densityLow,densityRange,width;
flat out vec3 color;
flat out float extent;
out vec2 place;
vec3 beside(vec3 p,vec3 home) {return p-round(p-home);}
vec3 p1,p2,v1,v2;
vec3 curve(float t) {
    float t2=t*t,t3=t2*t,h=gaps.y;
    return (2.*t3-3.*t2+1.)*p1+(t3-2.*t2+t)*h*v1+(3.*t2-2.*t3)*p2+(t3-t2)*h*v2;
}
void main() {
    p1=here.xyz;p2=beside(next.xyz,p1);
    vec3 p0=beside(before.xyz,p1),p3=beside(after.xyz,p2);
    float h=gaps.y;
    v1=gaps.x>1e-6?(p2-p0)/(gaps.x+h):(p2-p1)/h;v2=gaps.z>1e-6?(p3-p1)/(h+gaps.z):(p2-p1)/h;
    float part=float(gl_VertexID/6),from=mix(shown.x,shown.y,part/parts),to=mix(shown.x,shown.y,(part+1.)/parts),middle=.5*(from+to);
    vec3 m=curve(middle),turn=floor(m); // Which copy of the repeating cube it is in.
    vec3 a=(curve(from)-turn)*2.-1.,b=(curve(to)-turn)*2.-1.;m=(m-turn)*2.-1.;
    float depth=dot(m-eye,forward),nearest=min(dot(a-eye,forward),dot(b-eye,forward));
    vec3 faces=smoothstep(vec3(0.),vec3(.14),1.-abs(m));
    float light=faces.x*faces.y*faces.z*smoothstep(.04,.30,depth);
    if(depthShown<.999) light*=1.-smoothstep(depthShown*.85,depthShown*1.05,abs(dot(m-focus,forward)));
    if(abs(m.z-slicePosition)>sliceWidth) light=0.;
    float recent=clamp(mix(age.x,age.y,middle),0.,1.),scale=viewport.y/(.80*max(depth,.03));
    light*=streamLight*(.04+.96*pow(recent,2.2))*(to-from)*h*scale*scale;
    gl_Position=vec4(2.,2.,2.,1.);
    if(light<=0. || nearest<.03) return;
    vec2 A=vec2(dot(a-eye,right),dot(a-eye,up))*viewport.y/(.80*dot(a-eye,forward)),B=vec2(dot(b-eye,right),dot(b-eye,up))*viewport.y/(.80*dot(b-eye,forward));
    vec2 along=B-A;float len=length(along);
    along=len>1e-4?along/len:vec2(1.,0.);
    if(len<.3) {vec2 c=.5*(A+B);A=c-.15*along;B=c+.15*along;len=.3;}
    const vec2 corners[6]=vec2[6](vec2(0,-1),vec2(1,-1),vec2(0,1),vec2(0,1),vec2(1,-1),vec2(1,1));
    vec2 corner=corners[gl_VertexID%6];
    place=vec2(mix(-3.*width,len+3.*width,corner.x),corner.y*3.*width);extent=len;
    vec2 pixel=A+along*place.x+vec2(-along.y,along.x)*place.y;
    float density=exp2(mix(endA.w,endB.w,endBlend)*densityRange+densityLow);
    color=light/len/(2.5066*width)*ramp(log2(.08*density+.03)*.30103/2.4+.62);
    gl_Position=vec4(pixel*2./viewport,0.,1.);
}
)GLSL";
inline const std::string streamFragment = R"GLSL(#version 330 core
flat in vec3 color;
flat in float extent;
in vec2 place;
uniform float width;
out vec4 outputColor;
// Soft ends that add up to an even line where the next piece begins.
float edge(float x) {return .5+.5*tanh(clamp(.85*x/width,-8.,8.));}
void main() {
    float across=exp(-place.y*place.y/(2.*width*width));
    outputColor=vec4(color*across*(edge(place.x)-edge(place.x-extent)),0.);
}
)GLSL";

inline const std::string copyFragment = R"GLSL(#version 330 core
in vec2 uv;
out vec4 outputColor;
uniform sampler2D source;
void main() {outputColor=vec4(texture(source,uv).rgb,1.);}
)GLSL";

inline const std::string blurFragment = R"GLSL(#version 330 core
in vec2 uv;
out vec4 outputColor;
uniform sampler2D source;
uniform vec2 texel;
void main() {
    vec3 sum=vec3(0.);
    for(int y=-1;y<=1;++y) for(int x=-1;x<=1;++x)
        sum+=texture(source,uv+vec2(x,y)*texel).rgb*(x==0?2.:1.)*(y==0?2.:1.);
    outputColor=vec4(sum/16.,1.);
}
)GLSL";

inline const std::string postFragment = R"GLSL(#version 330 core
in vec2 uv;
out vec4 outputColor;
uniform sampler2D scene,glowNear,glowMiddle,glowWide;
uniform float exposure,glow;
// Four offset lookups hide the coarse texels of the wide glow.
vec3 soft(sampler2D source) {
    vec2 step_=.75/vec2(textureSize(source,0));
    return .25*(texture(source,uv+step_).rgb+texture(source,uv-step_).rgb
        +texture(source,uv+vec2(step_.x,-step_.y)).rgb+texture(source,uv+vec2(-step_.x,step_.y)).rgb);
}
void main() {
    vec3 color=texture(scene,uv).rgb+glow*(.10*soft(glowNear)+.10*soft(glowMiddle)+.09*soft(glowWide));
    vec2 q=uv-.5;
    color=(color*exposure+vec3(.0006,.0008,.0018))*(1.-.72*dot(q,q));
    // The shoulder works on luminance, so dense cores keep their color instead of clipping to white.
    color/=1.+.62*dot(color,vec3(.2126,.7152,.0722));
    color/=max(1.,max(color.r,max(color.g,color.b)));
    color=mix(12.92*color,1.055*pow(max(color,vec3(0.)),vec3(1./2.4))-.055,step(vec3(.0031308),color));
    color+=(fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))))-.5)/255.;
    outputColor=vec4(color,1.);
}
)GLSL";
}
