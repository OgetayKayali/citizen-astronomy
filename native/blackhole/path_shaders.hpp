#pragma once
#include "shaders.hpp"
#include <string>

// CAst: the fast renderer. Light paths depend on the camera and the hole, not on the
// gas, so they are traced once and kept until the camera moves:
//   coarse pass  paths of every second pixel in each direction, over the whole view
//   tile pass    the view in 16-pixel tiles, each in an atlas that stores only as many
//                gas crossings as the tile needs. Smooth areas are interpolated from
//                the coarse paths; edges are traced. Once the camera rests, and in
//                saved pictures and movies, every pixel is traced.
//   sky pass     the lensed sky and stars, seen along those paths
//   shade pass   every frame: gas light along the stored paths, over the sky
// The photon ring needs several rays per pixel. Its few tiles get the same passes in
// an atlas of their own, one block per tile and sample, averaged over the scene last.
// Paths are traced for camera azimuth 0. The hole is symmetric about its axis, so
// turning around it only turns the stored azimuths and sky directions.
namespace blackhole_view {
inline constexpr int pathSegments=3;
inline const std::string pathHeader = "#version 330 core\n#extension GL_ARB_shading_language_packing : require\n";

// A stretch is one passage of a ray through the gas layer, as a parabola from its
// middle: (r, azimuth in turns, cos(polar angle), delay) at m+s*(d1+s*d2), s in [-1,1].
// d2.w holds half its length in Mino time instead. 24 bytes.
inline const std::string pathPacking = R"GLSL(
uniform float pathRadius,pathDelay; // Largest storable values.
struct Stretch { vec4 m,d1,d2; };
void packStretch(Stretch s,out uvec4 a,out uvec2 b) {
    vec2 place=vec2(clamp(s.m.x/pathRadius,2e-5,1.0),fract(s.m.y));
    a=uvec4(packUnorm2x16(place),
        (packHalf2x16(vec2(s.m.z,0))&0xffffu)|(uint(clamp(s.m.w/pathDelay,0.0,1.0)*65535.0+.5)<<16),
        packHalf2x16(s.d1.xy),packHalf2x16(s.d1.zw));
    b=uvec2(packHalf2x16(s.d2.xy),packHalf2x16(vec2(s.d2.z,s.d2.w*1024.0)));
}
Stretch unpackStretch(uvec4 a,uvec2 b) {
    Stretch s;
    s.m=vec4(unpackUnorm2x16(a.x)*vec2(pathRadius,1),unpackHalf2x16(a.y).x,float(a.y>>16)/65535.0*pathDelay);
    s.d1=vec4(unpackHalf2x16(a.z),unpackHalf2x16(a.w));
    s.d2=vec4(unpackHalf2x16(b.x),unpackHalf2x16(b.y));s.d2.w/=1024.0;
    return s;
}
vec2 octahedral(vec3 d) {
    d/=abs(d.x)+abs(d.y)+abs(d.z);
    return d.z>=0.0?d.xy:(1.0-abs(d.yx))*vec2(d.x>=0.0?1.0:-1.0,d.y>=0.0?1.0:-1.0);
}
vec3 fromOctahedral(vec2 p) {
    vec3 d=vec3(p,1.0-abs(p.x)-abs(p.y));
    if(d.z<0.0) d.xy=(1.0-abs(d.yx))*vec2(d.x>=0.0?1.0:-1.0,d.y>=0.0?1.0:-1.0);
    return normalize(d);
}
)GLSL";
// Where a texel of an atlas lies on the screen.
inline const std::string atlasCode = R"GLSL(
uniform sampler2D tileList;
uniform int firstTile;
const int tileSize=16,atlasTiles=128;
vec2 listedTile(int index) {index+=firstTile;return texelFetch(tileList,ivec2(index%1024,index/1024),0).xy;}
)GLSL";

inline const std::string pathCode = pathPacking + R"GLSL(
layout(location=0) out vec4 rayOut; // octahedral sky direction (x=8: no sky), stretches
layout(location=1) out uvec4 a0;
layout(location=2) out uvec2 b0;
layout(location=3) out uvec4 a1;
layout(location=4) out uvec2 b1;
layout(location=5) out uvec4 a2;
layout(location=6) out uvec2 b2;
uniform float slab;
Stretch stretches[3];
int segments=0;
// Negative inside the gas layer.
float slabGap(KerrState s) {
    float r=1.0/s.radial.x;
    return max(abs(s.n.z)-slab*diskHeightTaper(r),max(r/outerRadius-1.0,1.0-r/innerRadius));
}
float findEdge(KerrState s,float l,float q,float h,float from,float to) {
    float lo=0.0,hi=h,t=h*from/(from-to);
    for(int i=0;i<4;++i) {
        float gap=slabGap(kerrStep(s,l,q,t));
        if(gap*from>0.0) {lo=t;from=gap;} else {hi=t;to=gap;}
        t=mix(lo,hi,clamp(from/(from-to),.05,.95));
    }
    return t;
}
vec4 place(KerrState s) {return vec4(1.0/s.radial.x,atan(s.n.y,s.n.x)/(2.0*PI),s.n.z,s.delay);}
void keep(KerrState entry,float l,float q,float len) {
    if(segments>=3) return;
    KerrState center=kerrStep(entry,l,q,len*.5);
    vec4 m=place(center),a=place(entry),b=place(kerrStep(center,l,q,len*.5));
    a.y-=round(a.y-m.y);b.y-=round(b.y-m.y);
    stretches[segments].m=m;stretches[segments].d1=.5*(b-a);
    stretches[segments].d2=vec4((.5*(a+b)-m).xyz,.5*len);
    ++segments;
}
void write(vec2 direction,bool escaped) {
    rayOut=vec4(escaped?direction:vec2(8,0),float(segments),1);
    a0=a1=a2=uvec4(0u);b0=b1=b2=uvec2(0u);
    if(segments>0) packStretch(stretches[0],a0,b0);
    if(segments>1) packStretch(stretches[1],a1,b1);
    if(segments>2) packStretch(stretches[2],a2,b2);
}
void tracePath(vec2 pixel) {
    observerEnergy=cameraLapse;
    KerrState state;float l,q;
    vec2 direction=vec2(0);bool escaped=false;
    if(kerrLaunch(pixel,state,l,q)) {
        float horizon=1.0+sqrt(1.0-spin*spin),capture=1.0/(horizon+.005);
        float gap=slabGap(state),travelled=0.0,turned=0.0;
        bool inside=gap<0.0;KerrState entry=state;
        for(int i=0;i<3072;++i) {
            float u=state.radial.x,du=state.radial.y,rate=length(state.angular);
            float h=stepSize/max(1.0,rate);
            h=min(h,.08*max(u,1e-5)/max(abs(du),1e-9));
            if(du>0.0) h=min(h,.25*(1.0/horizon-u)/du);
            if(artistic!=0 && u*outerRadius>.7 && u*innerRadius<1.4) {
                // Never step across the whole of the thin painted layer.
                float rise=abs(state.angular.x*state.n.y-state.angular.y*state.n.x);
                h=min(h,max(.6*abs(state.n.z),.8*slab)/max(rise,1e-6));
            }
            KerrState next=kerrStep(state,l,q,h);
            float nextGap=slabGap(next);
            if(!inside && nextGap<0.0) {
                float t=findEdge(state,l,q,h,gap,nextGap);
                entry=kerrStep(state,l,q,t);travelled=h-t;turned=rate*travelled;inside=true;
            } else if(inside && artistic!=0) {
                // Split at the limit itself, not at the next step: how many stretches a ray
                // needs must not depend on the step size, or tiles would lack room for some.
                bool leaves=nextGap>=0.0;
                float stop=leaves?findEdge(state,l,q,h,gap,nextGap):h,grow=float(1+segments),most=.37*grow;
                KerrState last=next;if(leaves) last=kerrStep(state,l,q,stop);
                float bend=log(last.radial.x/entry.radial.x),before=log(state.radial.x/entry.radial.x);
                travelled+=stop;turned+=rate*stop;
                float over=max((turned-.35*grow)/max(rate,1e-6),(abs(bend)-most)/max(abs(bend-before),1e-6)*stop);
                if(over>0.0) {
                    over=min(over,stop);keep(entry,l,q,travelled-over);
                    entry=kerrStep(state,l,q,stop-over);travelled=over;turned=rate*over;
                }
                if(leaves) {keep(entry,l,q,travelled);inside=false;}
            } else if(inside && nextGap>=0.0) {
                keep(entry,l,q,travelled+findEdge(state,l,q,h,gap,nextGap));inside=false;
            } else if(inside) {
                travelled+=h;turned+=rate*h;
                // Keep each stretch short enough for a parabola to follow it, but let the
                // later ones run longer: rays along the layer would use up all three.
                float grow=float(1+segments);
                if(turned>.35*grow || abs(next.radial.x/entry.radial.x-1.0)>.45*grow) {
                    keep(entry,l,q,travelled);entry=next;travelled=turned=0.0;
                }
            }
            state=next;gap=nextGap;
            if(state.radial.x>=capture) break;
            if(state.radial.x<1e-4 && state.radial.y<0.0) {
                direction=octahedral(normalize(state.n+cross(state.angular,state.n)*state.radial.x).yzx);
                escaped=true;break;
            }
            if(any(isnan(state.radial)) || any(isinf(state.radial))) break;
        }
    }
    write(direction,escaped);
}
)GLSL";
inline const std::string coarseFragment = pathHeader + "vec4 color;\n" + traceCode + pathCode + R"GLSL(
uniform float coarseStep;
void main() {tracePath((gl_FragCoord.xy-1.5)*coarseStep+.5);} // One row spare on each side.
)GLSL";

// Per tile: the most stretches among its coarse paths and those just outside.
inline const std::string tileFragment = "#version 330 core\nout vec4 color;\n" R"GLSL(
uniform sampler2D coarseRays;
uniform int coarseSpacing;
void main() {
    ivec2 first=ivec2(gl_FragCoord.xy)*16/coarseSpacing,limit=textureSize(coarseRays,0)-1;
    int n=15/coarseSpacing+4;float most=0.0;
    for(int y=0;y<n;++y) for(int x=0;x<n;++x) most=max(most,texelFetch(coarseRays,min(first+ivec2(x,y),limit),0).z);
    color=vec4(most);
}
)GLSL";

inline const std::string ringPathCode = ringCode + atlasCode + R"GLSL(
// Is this pixel on the ring, and which rays sample it.
float ringOffset=0.0; // Pixels from the critical curve, outward or inward.
bool ringPixel(vec2 pixel,out vec2 across,out float count) {
    float margin,slope;
    if(!marginSlope(pixel,margin,across)) return false;
    slope=length(across);across/=max(slope,1e-12);
    ringOffset=margin/max(slope,1e-12);float offset=abs(ringOffset);
    count=max(ceil(ringSamples/max(offset,1.0)),ringLeast);
    return slope>0.0 && offset<ringReach;
}
bool ringSample(ivec2 cell,out vec2 pixel) {
    ivec2 block=cell/tileSize;
    int index=block.y*atlasTiles+block.x,sampleIndex=index%int(ringSamples);
    vec2 across;float count;
    vec2 tile=listedTile(index/int(ringSamples));
    pixel=tile*float(tileSize)+vec2(cell%tileSize)+.5;
    if(tile.x<0.0 || !ringPixel(pixel,across,count) || float(sampleIndex)>=count) return false;
    float n=(float(sampleIndex)+.5)/count-.5,t=fract(float(sampleIndex)*.618034+.5)-.5;
    pixel+=n*across+t*vec2(-across.y,across.x);ringOffset+=n;
    return true;
}
)GLSL";
// One pixel per tile: does the ring cross it?
inline const std::string ringTileFragment = "#version 330 core\nin vec2 uv;\nout vec4 color;\n" + ringCode + R"GLSL(
bool crossed(vec2 pixel) {
    float margin;vec2 slope;
    if(!marginSlope(pixel,margin,slope)) return false;
    return abs(margin)<2.0*length(slope)*(ringReach+8.0);
}
void main() {
    vec2 base=floor(gl_FragCoord.xy);bool visible=false;
    for(int i=0;i<9;++i) visible=visible || crossed((base+.5*vec2(i%3,i/3))*16.0);
    color=vec4(visible?1:0);
}
)GLSL";
inline const std::string ringPathFragment = pathHeader + "vec4 color;\n" + ringPathCode + pathCode + R"GLSL(
void main() {
    vec2 pixel;
    if(ringSample(ivec2(gl_FragCoord.xy),pixel)) tracePath(pixel); else write(vec2(0),false);
}
)GLSL";

inline const std::string tilePathFragment = pathHeader + "vec4 color;\n" + ringPathCode + pathCode + R"GLSL(
uniform float tolerance;
uniform int coarseSpacing,skipRing; // coarseSpacing 0: trace every pixel.
uniform sampler2D coarseRays;
uniform usampler2D coarseA0,coarseB0,coarseA1,coarseB1,coarseA2,coarseB2;
Stretch coarseStretch(int k,ivec2 p) {
    if(k==0) return unpackStretch(texelFetch(coarseA0,p,0),texelFetch(coarseB0,p,0).xy);
    if(k==1) return unpackStretch(texelFetch(coarseA1,p,0),texelFetch(coarseB1,p,0).xy);
    return unpackStretch(texelFetch(coarseA2,p,0),texelFetch(coarseB2,p,0).xy);
}
vec4 cubic(float f) { // Catmull-Rom
    return vec4(((2.0-f)*f-1.0)*f,(3.0*f-5.0)*f*f+2.0,((4.0-3.0*f)*f+1.0)*f,(f-1.0)*f*f)*.5;
}
// Path of this pixel from the coarse ones around it: a cubic where all sixteen are
// alike. False across an edge, or where the cubic and the straight blend disagree by
// enough to show; those pixels are traced.
bool interpolatePath(vec2 pixel) {
    vec2 at=(pixel-.5)/float(coarseSpacing)+1.0,f=fract(at+1e-3)-1e-3;
    ivec2 base=ivec2(floor(at+1e-3));
    f=max(f,0.0);
    if(f.x<.01 && f.y<.01) { // A coarse path itself.
        vec4 ray=texelFetch(coarseRays,base,0);
        rayOut=ray;
        a0=texelFetch(coarseA0,base,0);b0=texelFetch(coarseB0,base,0).xy;
        a1=texelFetch(coarseA1,base,0);b1=texelFetch(coarseB1,base,0).xy;
        a2=texelFetch(coarseA2,base,0);b2=texelFetch(coarseB2,base,0).xy;
        return true;
    }
    vec4 cx=cubic(f.x),cy=cubic(f.y),lx=vec4(0,1.0-f.x,f.x,0),ly=vec4(0,1.0-f.y,f.y,0);
    vec4 first=texelFetch(coarseRays,base,0);
    bool escaped=first.x<4.0,alike=true;
    vec3 curved=vec3(0),straight=vec3(0),low=vec3(9),high=vec3(-9);
    for(int j=0;j<4;++j) for(int i=0;i<4;++i) {
        float c=cx[i]*cy[j],l=lx[i]*ly[j];
        if(c==0.0) continue;
        vec4 ray=texelFetch(coarseRays,base+ivec2(i-1,j-1),0);
        if((ray.x<4.0)!=escaped) return false;
        if(ray.z!=first.z) {if(l>0.0) return false;alike=false;}
        if(escaped) {
            vec3 d=fromOctahedral(ray.xy);
            curved+=c*d;straight+=l*d;
            if(l>0.0) {low=min(low,d);high=max(high,d);}
        }
    }
    vec2 direction=vec2(0);
    if(escaped) {
        if(length(curved-straight)>tolerance*length(high-low)) return false;
        direction=octahedral(curved);
    }
    segments=int(first.z);
    float slack=.5*distanceRg*2.0*tan(fov*.5)/resolution.y;
    for(int k=0;k<segments;++k) {
        Stretch start=coarseStretch(k,base),bent,flat_;
        bent.m=bent.d1=bent.d2=flat_.m=flat_.d1=flat_.d2=vec4(0);
        vec2 least=vec2(9e9),most=vec2(-9e9);
        for(int j=0;j<4;++j) for(int i=0;i<4;++i) {
            float c=cx[i]*cy[j],l=lx[i]*ly[j];
            if(c==0.0 || (!alike && l==0.0)) continue;
            Stretch s=coarseStretch(k,base+ivec2(i-1,j-1));
            s.m.y-=round(s.m.y-start.m.y);
            vec2 turn=vec2(s.m.x,s.m.y-start.m.y);
            if(abs(turn.x/start.m.x-1.0)>.15 || abs(turn.y)>.04) {if(l>0.0) return false;alike=false;continue;}
            bent.m+=c*s.m;bent.d1+=c*s.d1;bent.d2+=c*s.d2;
            flat_.m+=l*s.m;flat_.d1+=l*s.d1;flat_.d2+=l*s.d2;
            if(l>0.0) {least=min(least,turn);most=max(most,turn);}
        }
        if(alike) {
            vec2 gap=abs(bent.m.xy-flat_.m.xy),spread=most-least;
            float scale=2.0*PI*start.m.x;
            if(gap.x+gap.y*scale>tolerance*(spread.x+spread.y*scale)+slack) return false;
        }
        stretches[k]=alike?bent:flat_;
    }
    write(direction,escaped);
    return true;
}
void main() {
    ivec2 cell=ivec2(gl_FragCoord.xy),block=cell/tileSize;
    vec2 tile=listedTile(block.y*atlasTiles+block.x),pixel=tile*float(tileSize)+vec2(cell%tileSize)+.5;
    if(tile.x<0.0) {write(vec2(0),false);return;}
    if(coarseSpacing>0 && interpolatePath(pixel)) return;
    segments=0;
    vec2 across;float count;
    if(skipRing!=0 && ringPixel(pixel,across,count)) {write(vec2(0),false);return;} // Drawn by the ring passes.
    tracePath(pixel);
}
)GLSL";

// Quads over the listed tiles of the scene.
inline const std::string tileVertex = "#version 330 core\n" + atlasCode + R"GLSL(
uniform vec2 resolution;
flat out int tileIndex;
void main() {
    int corner=gl_VertexID%6;tileIndex=gl_VertexID/6;
    vec2 p=(listedTile(tileIndex)+vec2(corner==1||corner==2||corner==4,corner==2||corner==4||corner==5))*float(tileSize);
    gl_Position=vec4(p/resolution*2.0-1.0,0,1);
}
)GLSL";
// Draws each ring tile over the scene as the average of its samples.
inline const std::string ringResolveFragment = "#version 330 core\nvec2 uv;\nout vec4 color;\n" + ringPathCode + R"GLSL(
uniform sampler2D atlas;
flat in int tileIndex;
void main() {
    vec2 across;float count;
    if(!ringPixel(gl_FragCoord.xy,across,count)) discard;
    vec4 sum=vec4(0);ivec2 cell=ivec2(gl_FragCoord.xy)%tileSize;
    for(int i=0;i<int(count);++i) {
        int block=tileIndex*int(ringSamples)+i;
        vec4 light=texelFetch(atlas,ivec2(block%atlasTiles,block/atlasTiles)*tileSize+cell,0);
        // Averaged nearly as displayed: one very bright sample would leave a jagged edge.
        if(artistic!=0) light.rgb/=1.0+max(light.r,max(light.g,light.b));
        sum+=light;
    }
    color=sum/count;
    if(artistic!=0) color.rgb/=max(1.0-max(color.r,max(color.g,color.b)),.02);
}
)GLSL";

// The scene shader's sky and star functions, without its main().
inline const std::string pathSkyFragment = "#version 330 core\nvec2 uv;\nout vec4 color;\n"
    + rayFragment.substr(fragmentHeader.size(),rayFragment.rfind("void main() {")-fragmentHeader.size()) + R"GLSL(
uniform sampler2D rays;
uniform float cameraYaw;
uniform int drawStars; // Not in the ring atlas, whose neighbors are other rays.
)GLSL" + atlasCode + R"GLSL(
void main() {
    ivec2 cell=ivec2(gl_FragCoord.xy),block=cell/tileSize;
    vec2 p=texelFetch(rays,cell,0).xy;
    vec3 result=vec3(0);skyWeight=skyHit=0.0;skyDirection=vec3(0);skyPanorama=vec2(0);
    if(p.x<4.0) {
        vec3 d=vec3(p,1.0-abs(p.x)-abs(p.y));
        if(d.z<0.0) d.xy=(1.0-abs(d.yx))*vec2(d.x>=0.0?1.0:-1.0,d.y>=0.0?1.0:-1.0);
        d=normalize(d);
        float c=cos(cameraYaw),s=sin(cameraYaw);
        deferPanorama=drawStars!=0; // In the view atlas, that is.
        result=sky(vec3(c*d.x+s*d.z,d.y,c*d.z-s*d.x));
    }
    if(milkyWayEnabled!=0 && drawStars!=0) {
        vec2 dx=dFdx(skyPanorama),dy=dFdy(skyPanorama);
        bool whole=fwidth(skyHit)==0.0;
        if(skyHit>0.0) result=whole?panoramaGrad(skyPanorama,dx,dy)
            :panoramaLod(skyPanorama,log2(skyWidth*fov/(2.0*PI*resolution.y))+1.5);
    }
    if(starsEnabled!=0 && drawStars!=0) {
        // Tiles start on even pixels, so these are the differences the screen has.
        vec3 dx=dFdx(skyDirection),dy=dFdy(skyDirection);
        float edge=fwidth(skyWeight);
        uv=(listedTile(block.y*atlasTiles+block.x)*float(tileSize)+vec2(cell%tileSize)+.5)/resolution;
        vec2 screen=(2.0*uv-1.0)*vec2(resolution.x/resolution.y,1);
        float slope=tan(fov*.5),pixel=2.0*slope/resolution.y;
        float unlensedArea=pixel*pixel*pow(1.0+slope*slope*dot(screen,screen),-1.5);
        if(skyWeight>0.0 && edge<.5) result+=starOverlay(skyDirection,dx,dy,skyPanorama,unlensedArea);
    }
    color=vec4(result,1);
}
)GLSL";

inline const std::string pathShadeCode = pathPacking + R"GLSL(
uniform sampler2D rays,skyCache;
uniform usampler2D pathA0,pathB0,pathA1,pathB1,pathA2,pathB2;
uniform float cameraYaw;
uniform float stepSpan;
uniform int gasSteps,glintsEnabled,storedStretches;
// Light of one glint along a straight stretch of ray: a five-point integral of its
// Gaussian against the gas absorption, taken where the ray passes closest.
// place: offset from the glint per axis (radius, along the orbit, height).
float glintLight(vec3 offset,vec3 rate,float width,float halfStep,float z,float height,float tauRate,float before) {
    float speed2=dot(rate,rate),closest=-dot(offset,rate)/speed2;
    if(abs(closest)>halfStep) return 0.0;
    vec3 miss=offset+rate*closest;
    float d2=dot(miss,miss)/(width*width);
    if(d2>=6.25) return 0.0;
    float stretch=width/sqrt(speed2),sum=0.0,z0=z-rate.z*halfStep;
    float first=tauRate*exp(-.5*(z0*z0-z*z)/(height*height));
    for(int k=-2;k<=2;++k) {
        float x=float(k)*.95,at=closest+x*stretch,zk=z+rate.z*at,r2=d2+x*x;
        float local=tauRate*exp(-.5*(zk*zk-z*z)/(height*height));
        // Gas between the start of this piece and the sample; negative before it, where
        // the glint is seen through less gas than the piece itself.
        float seen=min(1.0,before*exp(-.5*(first+local)*(at+halfStep)+.5*local*.95*stretch));
        sum+=seen*(1.0-exp(-local*.95*stretch))*exp(-.5*r2)*(1.0-smoothstep(4.0,6.25,r2));
    }
    return sum;
}
// The same flaring glints as fineParticles, found per orbiting cell.
// rates: change per unit of path parameter of (r, azimuth turns, height, delay).
float glintsAlong(float r,float phi,float emissionTime,float z,vec4 rates,float halfStep,float height,float tauRate,float before) {
    float result=0.0,pixel=glintPixel(),base=glintBase();
    for(int layer=0;layer<2;++layer) {
        float radialScale=layer==0?5.0:7.0,cell=1.0/radialScale;
        float row=floor(r*radialScale),seed=float(layer)*71.0,orbitRadius=(row+.5)*cell;
        float omega=1.0/(pow(orbitRadius,1.5)+spin),columns=floor(2.0*PI*orbitRadius/cell);
        float q=fract(phi-emissionTime*omega/(2.0*PI)+hash(vec3(row,seed,3)))*columns;
        vec2 id=vec2(row,floor(q));
        float life=mix(2.5,22.0,pow(hash(vec3(id,seed+51.0)),2.5))*particleLifetime;
        float duty=mix(.35,.65,hash(vec3(id,seed+71.0)));
        float cycle=emissionTime*duty/life+hash(vec3(id,seed+61.0)),flashIndex=floor(cycle),s=fract(cycle)/duty;
        if(s>=1.0) continue;
        float key=seed+flashIndex*13.17;
        if(hash(vec3(id,key))>=.3*particleStrength) continue;
        float size=glintSize(hash(vec3(id,key+5.0)));
        vec2 center=.25+.5*vec2(hash(vec3(id,key+11.0)),hash(vec3(id,key+21.0)));
        vec2 scale=vec2(cell,2.0*PI*r/columns);
        float centerHeight=(hash(vec3(id,key+41.0))-.5)*4.0*diskThickness*orbitRadius*diskHeightTaper(orbitRadius);
        vec3 offset=vec3((vec2(fract(r*radialScale),fract(q))-center)*scale,z-centerHeight);
        vec3 rate=vec3(rates.x,2.0*PI*r*(rates.y+rates.w*omega/(2.0*PI)),rates.z);
        float width=min(max(base*size,pixel*.55),cell*.16);
        float seen=glintLight(offset,rate,width,halfStep,z,height,tauRate,before);
        if(seen<=0.0) continue;
        float peak=mix(.12,.3,hash(vec3(id,key+31.0))),rise=smoothstep(0.0,peak,s);
        float flash=s<peak?rise*rise:exp(-3.5*(s-peak)/(1.0-peak))*(1.0-smoothstep(.8,1.0,s));
        flash*=mix(.6,1.4,hash(vec3(id,key+15.0)));
        result+=seen*flash*.8*size*(1.0-smoothstep(.6,1.4,pixel/cell));
    }
    return result*particleBrightness*18.0;
}
// Glint color as fluidLight has it, per unit of fineParticles.
vec3 glintTint(vec4 gas,vec2 p,float emissionTime,float g,float r) {
    float radiated=max(gas.y,0.0),emission=radiated;
    if(detailContrast>1.0) {
        float t=clamp(emissionTime,historyOldest,historyNewest)/4.0,lo=floor(t),hi=min(lo+1.0,historyNewest/4.0);
        float meanFlux=mix(texture(radialProfile,vec2(p.y,(mod(lo,129.0)+.5)/129.0)).r,
            texture(radialProfile,vec2(p.y,(mod(hi,129.0)+.5)/129.0)).r,fract(t));
        emission=max(meanFlux,1e-6)*pow(radiated/max(meanFlux,1e-6),detailContrast);
    }
    vec3 tint=cinematicGrade!=0?cinematicTint(r,pow(emission,.85)*cinematicGain(r),g)
        :cinematicShift(mix(vec3(1,.19,.035),vec3(1,.8,.48),clamp(pow(max(radiated,.00001),.25),0.0,1.0)),g);
    return glintColor(tint)*.65*pow(emission,.65)*cinematicBeaming(g);
}
// Where the parabola a+b*s+c*s*s first and last lies within +-bound, in [-1,1].
vec2 within(float a,float b,float c,float bound) {
    if(abs(b)<=2.0*abs(c)) return vec2(-1,1); // Turns back inside the stretch.
    float side=sign(b),lo=(-side*bound-a)/b,hi=(side*bound-a)/b;
    for(int i=0;i<3;++i) {
        lo-=(a+lo*(b+c*lo)+side*bound)/(b+2.0*c*lo);
        hi-=(a+hi*(b+c*hi)-side*bound)/(b+2.0*c*hi);
        lo=clamp(lo,-1.0,1.0);hi=clamp(hi,-1.0,1.0);
    }
    return vec2(lo,hi);
}
void shadeStretch(uvec4 packedA,uvec2 packedB,float l,inout vec3 light,inout float transmission) {
    Stretch stretch=unpackStretch(packedA,packedB);
    vec4 m=stretch.m,d1=stretch.d1,d2=stretch.d2;
    float halfLength=d2.w;d2.w=0.0;
    m.y+=cameraYaw/(2.0*PI);
    // The layer thins outward, so its height at the innermost point bounds it.
    float nearest=min(m.x,min(m.x-d1.x+d2.x,m.x+d1.x+d2.x));
    vec2 range=within(m.z,d1.z,d2.z,(artistic!=0?artDepth:6.4)*diskThickness*diskHeightTaper(nearest));
    // Rays along the layer cross far more of the fine streaks than steep ones.
    vec2 span=(range.y-range.x)*vec2(d1.x/m.x,2.0*PI*d1.y);
    int steps=gasDetail>0.0?int(clamp(length(span)/stepSpan,float(gasSteps),float(gasSteps)*4.0)):gasSteps;
    // The painted fibers are fine across the orbit and long along it.
    if(artistic!=0) steps=int(clamp(max(abs(span.x)/(.6*stepSpan),max(abs(span.y)/(1.2*stepSpan),(range.y-range.x)*abs(d1.z)/(.45*diskThickness))),float(gasSteps),float(gasSteps)*10.0));
    float ds=(range.y-range.x)/float(steps);
    if(ds<=0.0) return;
    float glintReach=2.5*min(max(glintBase()*glintSize(1.0),glintPixel()*.55),.032);
    for(int i=0;i<steps;++i) {
        float s=range.x+(float(i)+.5)*ds;
        vec4 at=m+s*(d1+s*d2),rate=d1+2.0*s*d2;
        float r=at.x;
        if(r<flowInner || r>flowOuter) continue;
        if(artistic!=0) {
            vec3 painted;float amount=artGas(r,at.y,at.z,at.w,ds*vec3(rate.x/r,rate.yz),painted);
            if(amount<=1e-9) continue;
            vec2 lit=ignited(r,at.y,at.w,1.0);
            transferSlab(painted*lit.y/max(lit.x,1e-3),diskOpacity*amount*lit.x*ds*halfLength*(r*r+spin*spin*at.z*at.z),light,transmission);
            if(transmission<.001) return;
            continue;
        }
        vec3 n=vec3(0,at.z,0);
        float emissionTime=timeRg-(delays!=0?at.w:0.0);
        vec2 p=vec2(at.y,(r-flowInner)/(flowOuter-flowInner));
        vec4 gas=flowSample(p,emissionTime);
        // From here on as volumeSample.
        float referenceRadius=flowInner+.5*(flowOuter-flowInner)/flowRadialCells;
        float referenceOmega=1.0/(pow(referenceRadius,1.5)+spin),omega=1.0/(pow(r,1.5)+spin);
        float thermalRatio=max(gas.y,0.0)/max(gas.x,1e-6)
            *referenceRadius*referenceRadius*pow(referenceOmega,3.0)/(r*r*pow(omega,3.0));
        float baseHeight=diskThickness*r*clamp(sqrt(thermalRatio),.65,1.6);
        float height=baseHeight*diskHeightTaper(r),z=r*at.z/height;
        if(abs(z)>=4.0) continue;
        // Hardly any gas is left beyond three scale heights.
        float streaks=abs(z)<3.2 && gas.x>1e-4?fineGas(r,at.y,at.z/diskThickness,emissionTime,ds*vec2(rate.x/r,2.0*PI*rate.y)):1.0;
        gas.xy*=streaks*ignited(r,at.y,at.w,streaks);
        float envelope=outerEnvelope(r,flowInner,flowOuter);
        float taper=smoothstep(flowInner,flowInner+max(.25,.3*height),r)*envelope;
        float density=max(gas.x,0.0)*exp(-.5*z*z)/(sqrt(2.0*PI)*baseHeight)*(1.0-smoothstep(3.0,4.0,abs(z)))*taper;
        if(density<=1e-12) continue;
        float pr=rate.x/(halfLength*(r*r-2.0*r+spin*spin)),frequency=fluidFrequency(gas,n,r,l,pr);
        if(frequency<=0.0) continue;
        float tau=diskOpacity*density*frequency*ds*halfLength*(r*r+spin*spin*at.z*at.z);
        float g=physical!=0?1.0/(observerEnergy*frequency):dopplerFactor(l,pr,gas.w,gas.z);
        float before=transmission;
        transferSlab(fluidLight(gas,p,emissionTime,g,1.0,envelope,r*at.z),tau,light,transmission);
        vec4 rates=vec4(rate.x,rate.y,rate.x*at.z+r*rate.z,delays!=0?rate.w:0.0);
        // Centers lie within two scale heights and light within 2.5 widths of them.
        float reach=2.0*diskThickness*(r+.1)*diskHeightTaper(r-.1)+glintReach;
        if(glintsEnabled!=0 && abs(r*at.z)-.5*ds*abs(rates.z)<reach) {
            // Walk the glint cells inside this step.
            float across=length(vec2(rate.x,2.0*PI*r*rate.y))*ds;
            int walks=int(clamp(ceil(across/.05),1.0,12.0));
            float piece=ds/float(walks),tauRate=tau/ds,sum=0.0;
            for(int k=0;k<walks;++k) {
                float t=(float(k)+.5)*piece-.5*ds,zk=r*at.z+rates.z*t;
                if(abs(zk)-.5*piece*abs(rates.z)>reach) continue;
                float localRate=tauRate*exp(-.5*(zk*zk/(height*height)-z*z));
                sum+=glintsAlong(r+rates.x*t,at.y+rates.y*t,emissionTime-rates.w*t,zk,rates,.5*piece,height,localRate,
                    before*exp(-tauRate*(t-.5*piece+.5*ds)));
            }
            if(sum>0.0) light+=glintTint(gas,p,emissionTime,g,r)*sum*envelope;
        }
        if(transmission<.001) return;
    }
}
// Distance to the neighboring pixels' rays in log radius and turns, from their stored
// places; 0 beside a ray that has none. Derivatives: call in uniform control flow.
vec2 landing(uint stored) {
    vec2 at=unpackUnorm2x16(stored)*vec2(pathRadius,1),dx=dFdx(at),dy=dFdy(at);
    float hit=stored!=0u?1.0:0.0;
    if(fwidth(hit)>0.0 || hit==0.0) return vec2(0);
    dx.y-=round(dx.y);dy.y-=round(dy.y);
    vec2 span=vec2(length(vec2(dx.x,dy.x))/at.x,length(vec2(dx.y,dy.y)));
    // Farther apart than lensing puts them: another image of the disk.
    return span.x>16.0*glintPixel()/at.x || span.y>.05?vec2(-1):span;
}
vec4 shadePath(ivec2 cell,vec2 pixel,bool screenNeighbors) {
    // Momentum and energy follow from the pixel; storing them is not worth it.
    KerrState state;float l,q;
    observerEnergy=cameraLapse;kerrLaunch(pixel,state,l,q);
    vec2 ray=texelFetch(rays,cell,0).xy;
    vec3 light=vec3(0);float transmission=1.0;
    vec2 span0=vec2(0),span1=vec2(0),span2=vec2(0);
    if(artistic!=0 && screenNeighbors) {
        // Lensing squeezes the far side of the disk: see how far apart neighboring rays land.
        if(storedStretches>0) span0=landing(texelFetch(pathA0,cell,0).x);
        if(storedStretches>1) span1=landing(texelFetch(pathA1,cell,0).x);
        if(storedStretches>2) span2=landing(texelFetch(pathA2,cell,0).x);
    }
    if(storedStretches>0 && fluidEnabled!=0) {
        uvec4 a=texelFetch(pathA0,cell,0);
        if(a.x!=0u) {
            artPixel=screenNeighbors?span0:vec2(-2);
            shadeStretch(a,texelFetch(pathB0,cell,0).xy,l,light,transmission);
            if(storedStretches>1 && transmission>=.001) {
                a=texelFetch(pathA1,cell,0);artPixel=screenNeighbors?span1:vec2(-2);
                if(a.x!=0u) {
                    shadeStretch(a,texelFetch(pathB1,cell,0).xy,l,light,transmission);
                    if(storedStretches>2 && transmission>=.001) {
                        a=texelFetch(pathA2,cell,0);artPixel=screenNeighbors?span2:vec2(-2);
                        if(a.x!=0u) shadeStretch(a,texelFetch(pathB2,cell,0).xy,l,light,transmission);
                    }
                }
            }
        }
    }
    skyReached=0.0;
    if(ray.x<4.0) {
        // As compositeDiskSky, with the sky already drawn.
        if(blendDiskIntoSky()) {
            float coverage=smoothstep(0.0,.25,max(light.r,max(light.g,light.b)));
            transmission=mix(transmission,1.0-(1.0-transmission)*coverage,spaceBlend);
        }
        skyReached=transmission;
        light+=transmission*roundTrip*texelFetch(skyCache,cell,0).rgb;
    }
    return vec4(light,shadowMask(light));
}
)GLSL";
inline const std::string tileShadeFragment = pathHeader + "vec2 uv;\nout vec4 color;\n" + traceCode + atlasCode + pathShadeCode + R"GLSL(
flat in int tileIndex;
void main() {
    ivec2 pixel=ivec2(gl_FragCoord.xy);
    color=shadePath(ivec2(tileIndex%atlasTiles,tileIndex/atlasTiles)*tileSize+pixel%tileSize,gl_FragCoord.xy,true);
}
)GLSL";
inline const std::string ringShadeFragment = pathHeader + "vec2 uv;\nout vec4 color;\n" + ringPathCode + pathShadeCode + R"GLSL(
void main() {
    vec2 pixel;ivec2 cell=ivec2(gl_FragCoord.xy);
    bool sampled=ringSample(cell,pixel);
    color=vec4(0);
    roundTrip=artistic!=0?smoothstep(.09,.27,abs(ringOffset)/ringReach):1.0;
    if(sampled) color=shadePath(cell,pixel,false);
}
)GLSL";
}
