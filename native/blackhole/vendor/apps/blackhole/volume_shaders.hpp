#pragma once
namespace blackhole_view {
inline constexpr char volumeCode[] = R"GLSL(
bool volumeActive() {
    return volumeModel!=0 && fluidModel!=0 && diskEnabled!=0 && diagnostic==0;
}
bool blendDiskIntoSky() {
    return volumeActive() && physical==0 && fluidView==0 && backgroundMode==0 && spaceBlend>0.0;
}
bool needsSkyContinuation(vec3 light) {
    // Above the coverage threshold the gas is fully opaque in either mode.
    return blendDiskIntoSky() && max(light.r,max(light.g,light.b))<.25;
}
vec3 compositeDiskSky(vec3 light,float transmission,vec3 direction) {
    if(blendDiskIntoSky()) {
        // Artistic coverage from the integrated emitted light, not the cold
        // column density. Dark lanes/outskirts reveal the properly lensed sky;
        // bright gas stays opaque. Emission and gas-to-gas occlusion are retained.
        float glow=max(light.r,max(light.g,light.b));
        float coverage=smoothstep(0.0,.25,glow);
        float softTransmission=1.0-(1.0-transmission)*coverage;
        transmission=mix(transmission,softTransmission,spaceBlend);
    }
    vec3 background=sky(direction)*roundTrip;
    skyWeight*=transmission;skyReached=transmission;
    return light+transmission*background;
}
// CAst: streaks finer than the fluid grid, multiplied into its density and emission.
// A tiling noise is laid out in (log radius, azimuth) and orbits at each radius's own
// speed, so the disk's shear draws it into trailing filaments. Before it winds up too
// tightly, a fresh pattern fades in over the old one. Decorative, not simulated.
// step: change of (log radius, azimuth in radians) between samples of the caller;
// height: in units of the layer's, tilts the pattern so it is not a stack of walls.
uniform sampler2D gasNoise;
uniform float gasDetail;
const float gasRepeat=3.0,gasScale=2.0,gasLife=44.0; // Tiles per turn and per e-fold of radius; time in rg/c.
float fineGas(float r,float turns,float height,float emissionTime,vec2 step) {
    if(gasDetail<=0.0) return 1.0;
    float logRadius=log(r),omega=1.0/(pow(r,1.5)+spin),footprint=glintPixel()/r,sum=0.0,power=0.0,lost=0.0;
    if(length(step)<footprint) step=vec2(footprint,0);
    vec2 other=footprint*normalize(vec2(-step.y,step.x));
    for(int k=0;k<2;++k) {
        float phase=emissionTime/gasLife+.5*float(k),life=floor(phase),age=(phase-life)*gasLife;
        float weight=1.0-abs(2.0*(phase-life)-1.0),wound=1.5*omega*age,key=life+.5*float(k);
        if(weight<.03) continue;
        vec2 p=vec2(gasRepeat*(turns-omega*age/(2.0*PI))+.031*height,gasScale*logRadius+.023*height)
            +vec2(fract(key*.7548777),fract(key*.5698403));
        vec2 gx=vec2(gasRepeat/(2.0*PI)*(step.y+wound*step.x),gasScale*step.x);
        vec2 gy=vec2(gasRepeat/(2.0*PI)*(other.y+wound*other.x),gasScale*other.x);
        // Noise and its square: together they give what the filter averaged away.
        vec2 noise=textureGrad(gasNoise,p,gx,gy).rg;
        sum+=weight*(noise.r-.5);power+=weight*weight;
        lost+=weight*weight*max(noise.g-noise.r*noise.r,0.0);
    }
    // Emission follows about the 1.7th power of this; its average stays the same.
    float strength=3.2*gasDetail;
    return exp(strength*sum/sqrt(power)+.85*strength*strength*(lost/power-.0196));
}
// CAst: the entrance lights the gas from the inner edge outward. Returns factors for
// density and emission: nothing ahead of the front, a flare behind it that settles.
// The front reaches the far side and the lensed images later, as its light does;
// streaks, the caller's fineGas, catch before the gas between them.
uniform float ignition; // How far the front has come, in rg; 0: the disk burns steadily.
vec2 ignited(float r,float turns,float delay,float streaks) {
    if(ignition<=0.0) return vec2(1);
    float reach=8.0+1.6*(r-flowInner)+(delays!=0?.5*(delay-distanceRg):0.0)
        +1.8*cos(2.0*PI*turns-2.0*log(r))-1.6*log(max(streaks,.05));
    float since=ignition-reach,lit=smoothstep(0.0,3.0,since);
    return lit*vec2(1,1.0+1.6*exp(-max(since,0.0)/5.0));
}
// CAst: the painted disk of the Artistic version at one place. n.y: height over radius.
// rate: change of (log radius, azimuth in turns, n.y) between samples of the caller.
// Returns density, and the light in source.
uniform sampler2D artDisk;
uniform float artInner,artHeat,artFiberStrength;
uniform vec2 artRange; // Log of the innermost radius, and the span to the outermost.
const float artLean=.004,artDepth=3.4; // Nothing is farther from the plane, in units of the thickness.
float normalSum(float z) {return 1.0/(1.0+exp(-1.5976*z-.07056*z*z*z));}
vec2 artPixel=vec2(0); // What the pixel spans, lensed: log radius and turns. 0: not known; -1: too much to
// tell; -2: on the photon ring, too much only for light that went around the hole.
// Share of a layer's column per unit of height, averaged over a step dz however thin the layer.
float layer(float h,float dz,float center,float sigma) {
    dz=max(dz/sigma,.05);h=(h-center)/sigma;
    return (normalSum(h+.5*dz)-normalSum(h-.5*dz))/(dz*sigma);
}
// Ember, amber, gold, white-hot.
// film: toward the colors measured in frames of the film: golden brown, rose, warm white.
uniform float film;
vec3 artGlow(float heat) {
    vec3 seen=mix(vec3(1.0,.37,.085),vec3(1.0,.35,.14),smoothstep(0.0,.38,heat));
    seen=mix(seen,vec3(1.0,.41,.36),smoothstep(.30,.66,heat));
    seen=mix(seen,vec3(1.0,.64,.59),smoothstep(.58,.88,heat));
    seen=mix(seen,vec3(1.0,.89,.80),smoothstep(.82,1.12,heat));
    seen*=.02+4.2*heat*heat*heat;
    vec3 tint=mix(vec3(.50,.10,.022),vec3(1.0,.36,.105),smoothstep(0.0,.34,heat));
    tint=mix(tint,vec3(1.0,.59,.275),smoothstep(.26,.66,heat));
    tint=mix(tint,vec3(1.0,.85,.69),smoothstep(.60,1.10,heat));
    return mix(tint*(.02+3.4*heat*heat*heat),seen,film);
}
// Seen steeply or from close by, the layers get thinner and gain a finer level of fibers
// than the painting holds. 0 at the opening view, which is meant to look soft.
uniform float artSharp,artStrandContrast; // The second grows close by.
const float artLife=90.0; // As life in art_shaders.hpp.
// Strands finer than the painting, orbiting and winding with it; mean 0, deviation 1.
float artStrands(float logRadius,float turns,vec2 across,vec2 pixel,float seed) {
    float omega=1.0/(exp(1.5*logRadius)+spin),sum=0.0,power=0.0;
    const vec2 scale=vec2(4.0,15.0);
    for(int k=0;k<2;++k) {
        float phase=timeRg/artLife+.5*float(k)+seed,born=floor(phase),age=(phase-born)*artLife;
        float weight=1.0-abs(2.0*(phase-born)-1.0),wound=1.5*omega*age/(2.0*PI),key=born+.5*float(k)+seed*7.0;
        if(weight<.03) continue;
        vec2 p=scale*vec2(turns-omega*age/(2.0*PI),logRadius)+vec2(fract(key*.7548777),fract(key*.5698403));
        sum+=weight*(textureGrad(gasNoise,p,scale*vec2(across.x+wound*across.y,across.y),scale*vec2(pixel.y,0)).r-.5);
        power+=weight*weight;
    }
    return sum/sqrt(max(power,1e-4))/.14;
}
float artGasSharp(float logRadius,float turns,float h,vec3 rate,vec2 pixel,bool squeezed,float out_,out vec3 source) {
    float dz=abs(rate.z)/diskThickness,sum=0.0;vec3 light=vec3(0);
    // Images squeezed too much have no room for single fibers.
    if(squeezed) pixel*=16.0;
    // Drift of the ray per unit of height, in log radius and turns.
    vec2 slope=abs(rate.z)>1e-9?rate.xy/rate.z*diskThickness:vec2(0);
    for(int i=0;i<3;++i) {
        float center=i==0?0.0:i==1?1.45:-1.45,sigma=i==0?mix(.40,.13,artSharp):mix(.55,.24,artSharp);
        float share=layer(h,dz,center,sigma);
        if(share<1e-4) continue;
        // A ray that crosses the layer steeply sees one place of it, not a smear.
        float steep=slope==vec2(0)?0.0:artSharp*(1.0-smoothstep(.012,.06,abs(slope.x)*sigma));
        // Elsewhere it is met where the step comes nearest to it.
        float near=clamp(center,h-.5*dz,h+.5*dz)-h;
        vec2 place=vec2(logRadius,turns)+slope*mix(near,center-h,steep),across=rate.yx*(1.0-steep);
        across.y=(across.y<0.0?-1.0:1.0)*length(vec2(across.y,pixel.x));
        vec4 gas=textureGrad(artDisk,vec2(place.y,(place.x-artRange.x)/artRange.y),across/vec2(1,artRange.y),vec2(pixel.y,0));
        float column=i==0?gas.x:i==1?gas.z:gas.w;
        if(column<1e-5) continue;
        float strand=squeezed?0.0:artSharp*artStrandContrast*min(artFiberStrength,2.0)*artStrands(place.x,place.y,across,pixel,.11+.27*float(i));
        float amount=share*column*max(.12,1.0+.32*(1.0-.7*film)*strand);
        float heat=i==0?gas.y/max(gas.x,1e-6)+.055*(1.0-.35*film)*artStrandContrast*strand:.34+.42*smoothstep(.02,.7,column)-.26*out_+.04*strand;
        light+=amount*artGlow(max(heat,.03)*artHeat);sum+=amount;
    }
    source=light/max(sum,1e-6);
    return sum;
}
float artGas(float r,float turns,float height,float delay,vec3 rate,out vec3 source) {
    source=vec3(0);
    float kept=delay>distanceRg+10.0?roundTrip*(1.0+film):1.0;
    if(kept<=0.0) return 0.0;
    float v=(log(r)-artRange.x)/artRange.y;
    if(v<=0.0 || v>=1.0) return 0.0;
    // Light that left earlier shows the fibers where they were then.
    if(delays!=0) turns+=(delay-distanceRg)/(pow(r,1.5)+spin)/(2.0*PI);
    float h=height/diskThickness;
    vec2 pixel=max(artPixel,glintPixel()/r*vec2(1,.5/PI));
    if(artSharp>0.0) {
        float amount=artGasSharp(log(r),turns,h,rate,pixel,artPixel.x<-1.5?delay>distanceRg+10.0:artPixel.x<0.0,clamp(v*1.25-.25,0.0,1.0),source);
        return amount<1e-5?0.0:kept*amount/(diskThickness*r);
    }
    vec2 across=vec2(rate.y,(rate.x+artLean*rate.z/diskThickness)/artRange.y);
    across.y=(across.y<0.0?-1.0:1.0)*length(vec2(across.y,pixel.x/artRange.y));
    // Leaning fibers: neighbors in height come from neighboring radii.
    vec4 gas=textureGrad(artDisk,vec2(turns,v+artLean*h/artRange.y),across,vec2(pixel.y,0));
    float dz=abs(rate.z)/diskThickness,out_=clamp(v*1.25-.25,0.0,1.0);
    float body=gas.x*layer(h,dz,0.0,.40),wisps=gas.z*layer(h,dz,1.45,.55)+gas.w*layer(h,dz,-1.45,.55),sum=body+wisps;
    if(sum<1e-5) return 0.0;
    source=(body*artGlow(gas.y/max(gas.x,1e-6)*artHeat)+wisps*artGlow((.34+.42*smoothstep(.02,.7,max(gas.z,gas.w))-.26*out_)*artHeat))/sum;
    return kept*sum/(diskThickness*r);
}
void transferSlab(vec3 source,float tau,inout vec3 light,inout float transmission) {
    float absorbed=tau<.001?tau*(1.0-.5*tau):1.0-exp(-tau);
    light+=transmission*absorbed*source;
    transmission*=1.0-absorbed;
}
bool volumeNear(float r,float vertical) {
    return diskOpacity>0.0 && r>=innerRadius*.85 && r<=outerRadius*1.15
        && abs(vertical)<=6.4*diskThickness+.12;
}
// Resolve the vertical profile and radial/azimuthal gas cells before entering
// the layer. Rates are with respect to each solver's integration parameter.
float volumeStep(float r,float vertical,float dr,float angularRate,float verticalRate,float h) {
    if(!volumeNear(r,vertical)) return h;
    float quality=min(1.0,stepSize/.02);
    float speed=sqrt(dr*dr+r*r*angularRate*angularRate);
    // Only motion across the layer requires thickness-sized steps. Using total
    // ray speed here exhausted the ray budget along very thin edge-on disks.
    float minHeight=.65*diskThickness*r*diskHeightTaper(r);
    float verticalSpeed=abs(dr*vertical)+r*abs(verticalRate);
    float clearance=max(0.0,abs(r*vertical)-6.4*diskThickness*r*diskHeightTaper(r));
    h=min(h,quality*max(.25*minHeight,.4*clearance)/max(verticalSpeed,1e-8));
    if(r>=innerRadius && r<=outerRadius && clearance<=0.0
        && particlesEnabled!=0 && particleStrength>0.0 && particleBrightness>0.0 && physical==0 && fluidView==0) {
        // CAst: glint light lies within glintBand of the midplane, so a ray
        // outside it may advance by its vertical distance to the band. Inside,
        // midpoint samples 1.4 Gaussian widths apart integrate each glint to
        // ~1e-4 relative error. Extra code in this loop costs GPU occupancy.
        float z=abs(r*vertical),cylinder=sqrt(max(r*r-z*z,.01));
        float gap=max(0.0,z-glintBand(cylinder));
        h=min(h,quality*(particleWidth(r)*1.4+gap)/max(speed,1e-8));
    }
    h=min(h,quality*.75*(outerRadius-innerRadius)/flowRadialCells/max(abs(dr),1e-8));
    h=min(h,quality*.75*PI/flowRadialCells/max(angularRate,1e-8));
    return h;
}
// Front-to-back grey absorption/emission. dlambda is positive affine length
// for a past-directed photon with E=-1; frequency*dlambda is fluid-frame length.
float volumeRise=0.0; // CAst: change of n.y over the step being sampled.
void volumeSample(vec3 n,float r,float l,float pr,float delay,float dlambda,
    inout vec3 light,inout float transmission) {
    if(fluidEnabled==0 || diskOpacity<=0.0 || r<flowInner || r>flowOuter
        || abs(n.y)>6.4*diskThickness) return;
    vec2 p=vec2(atan(n.x,n.z)/(2.0*PI),(r-flowInner)/(flowOuter-flowInner));
    if(artistic!=0) {
        vec3 painted;float amount=artGas(r,p.x,n.y,delay,vec3(pr*(1.0-2.0/r)*dlambda/r,-l*dlambda/(r*r*2.0*PI),volumeRise),painted);
        vec2 lit=ignited(r,p.x,delay,1.0);
        transferSlab(painted*lit.y/max(lit.x,1e-3),diskOpacity*amount*lit.x*dlambda,light,transmission);
        return;
    }
    float emissionTime=timeRg-(delays!=0?delay:0.0);
    vec4 gas=flowSample(p,emissionTime);
    float referenceRadius=flowInner+.5*(flowOuter-flowInner)/flowRadialCells;
    float referenceOmega=1.0/(pow(referenceRadius,1.5)+spin),omega=1.0/(pow(r,1.5)+spin);
    // Recover internal energy relative to the initial thermal profile from the
    // stored cooling-flux proxy. Hotter columns have a larger scale height.
    float thermalRatio=max(gas.y,0.0)/max(gas.x,1e-6)
        *referenceRadius*referenceRadius*pow(referenceOmega,3.0)/(r*r*pow(omega,3.0));
    float baseHeight=diskThickness*r*clamp(sqrt(thermalRatio),.65,1.6);
    float height=baseHeight*diskHeightTaper(r);
    float z=r*n.y/height;
    if(abs(z)>=4.0) return;
    float streaks=abs(z)<3.2?fineGas(r,p.x,n.y/diskThickness,emissionTime,vec2(0)):1.0;
    gas.xy*=streaks*ignited(r,p.x,delay,streaks);
    float envelope=outerEnvelope(r,flowInner,flowOuter);
    float taper=smoothstep(flowInner,flowInner+max(.25,.3*height),r)*envelope;
    // Tapering removes the rendered atmosphere rather than compressing the
    // same column into a smaller height (which creates a dark absorbing rim).
    float density=max(gas.x,0.0)*exp(-.5*z*z)/(sqrt(2.0*PI)*baseHeight)
        *(1.0-smoothstep(3.0,4.0,abs(z)))*taper;
    if(density<=1e-12) return;
    float frequency=fluidFrequency(gas,n,r,l,pr);
    if(frequency<=0.0) {light+=transmission*vec3(4,0,4);transmission=0.0;return;}
    float tau=diskOpacity*density*frequency*dlambda;
    // Stable for both small and large optical depths; no step-dependent alpha.
    float g=physical!=0?1.0/(observerEnergy*frequency):dopplerFactor(l,pr,gas.w,gas.z);
    // An optically thick column stays bright until its last cells if only
    // density is tapered. Fade its source as well for a soft emitting boundary.
    vec3 source=fluidLight(gas,p,emissionTime,g,1.0,envelope,r*n.y);
    transferSlab(source,tau,light,transmission);
}
)GLSL";
}
