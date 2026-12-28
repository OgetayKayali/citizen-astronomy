#pragma once
#include "shaders.hpp"
#include <string>

// CAst: the disk of the Artistic version, painted rather than simulated, after the one
// described for the film Interstellar (James, von Tunzelmann, Franklin & Thorne 2015,
// arXiv:1502.03808) and measured in its frames: no Doppler contrast, a solid body from
// 4.4 to about 15 rg, then torn golden tails.
// Its fibers are painted once per frame over (azimuth, log radius) here; artGas in
// volume_shaders.hpp gives them their height and light along each ray.
namespace blackhole_view {
inline const std::string artFragment = R"GLSL(#version 330 core
in vec2 uv;
out vec4 color; // Column density of the body, that times its heat; of the wisps above and below.
uniform sampler2D fiberNoise,tearNoise;
uniform float artInner,artOuter,artFibers,artWisps,artThinning,artSolid,artTail,artFall,spin,timeRg;
uniform vec2 texel; // Turns and log radius per texel.
const float PI=3.14159265359,life=90.0; // Life of a pattern in rg/c.
// Noise drawn out along the orbit: features about 1/(5 along) turns long and
// 1/(5 across) e-folds of radius wide, and finer. It orbits at each radius's own speed,
// so the shear combs it into trailing spirals; two patterns take turns before they
// wind up too tightly.
float strands(sampler2D noise,float turns,float logRadius,float omega,float along,float across,float seed) {
    float sum=0.0,power=0.0;
    for(int k=0;k<2;++k) {
        float phase=timeRg/life+.5*float(k)+seed,born=floor(phase),age=(phase-born)*life;
        float weight=1.0-abs(2.0*(phase-born)-1.0),wound=1.5*omega*age/(2.0*PI),key=born+.5*float(k)+seed*7.0;
        if(weight<.01) continue;
        vec2 p=vec2(along*(turns-omega*age/(2.0*PI)),across*logRadius)+vec2(fract(key*.7548777),fract(key*.5698403));
        sum+=weight*(textureGrad(noise,p,vec2(along*texel.x,0),vec2(along*wound,across)*texel.y).r-.5);
        power+=weight*weight;
    }
    return sum/sqrt(max(power,1e-4))/.14;
}
// Thin bright lines where the noise crosses zero.
float ridge(float n,float width) {n/=width;return 1.0/(1.0+n*n);}
void main() {
    float turns=uv.x,logRadius=mix(log(artInner*.93),log(artOuter),uv.y),r=exp(logRadius);
    float omega=1.0/(pow(r,1.5)+spin);
    float sway=strands(fiberNoise,turns,logRadius,omega,1.0,.8,.55),clump=.45*strands(tearNoise,turns,logRadius,omega,2.0,1.6,.23)+.65*strands(fiberNoise,turns,logRadius,omega,3.0,.7,.29);
    float bent=logRadius+.016*sway+.007*clump;
    // Outward the film's fibers lose their order: stirred, they tear into feathers.
    float loose=artThinning*smoothstep(1.7,3.6,r/artInner);
    bent+=loose*(.030*strands(tearNoise,turns,logRadius,omega,5.0,2.2,.77)+.009*strands(tearNoise,turns,logRadius,omega,11.0,6.0,.59));
    float broad=strands(fiberNoise,turns,bent,omega,1.0,1.5,.13);
    float fine=strands(fiberNoise,turns,bent+.004*broad,omega,2.0,3.1,.37);
    float hair=strands(fiberNoise,turns,bent-.004*broad,omega,3.0,5.3,.71);
    float silk=strands(fiberNoise,turns,bent+.002*fine,omega,4.0,9.0,.47);
    // Detail comes and goes along the orbit, as in combed cotton.
    float busy=clamp(.75+.45*clump,.2,1.6);
    // How far out, from the bright body to the last wisps.
    float out_=clamp((r-artInner*1.25)/max(artOuter-artInner*1.25,.1),0.0,1.0);
    // The edge of the gap frays into long strands, not flakes, and cools as it thins:
    // white-hot gas showing black through it would look grey.
    float inner=smoothstep(artInner*.970,artInner*1.065,r+artInner*(.0045*broad+.0040*fine+.0025*hair));
    // The body: beyond it only the densest fibers go on.
    float pattern=.40*broad+.50*fine+.40*hair+.20*clump;
    float cover=smoothstep(-1.6,1.0,artWisps*pattern*(.7+.9*out_)+2.0-4.9*out_)*(1.0-smoothstep(.55,.95,out_));
    // Solid to more than three times the inner radius, then torn and thin: seen steeply it
    // ends there, while a glancing view adds the rest up into long tails.
    float size=r/artInner,edge=smoothstep(artSolid*.84,artSolid*1.18,size+.10*fine+.07*hair+.16*clump);
    float solid=mix(1.0,artTail*exp(-max(0.0,size-artSolid)/1.05)*(1.0-smoothstep(.85,1.0,out_)),edge);
    // The outskirts are patches, not whole rings.
    solid*=mix(1.0,1.3*smoothstep(-1.2,1.3,strands(tearNoise,turns,logRadius,omega,1.0,.9,.41)+.35*clump),edge);
    cover=mix(cover,solid,artThinning);
    // The film's disk is solid inside, with streaks of color rather than gaps, and comes
    // apart into feathers instead of hoops.
    float plume=.62*strands(tearNoise,turns,bent,omega,3.0,4.0,.63)+.62*strands(tearNoise,turns,bent+.006*fine,omega,6.0,11.0,.07);
    cover*=mix(1.0,1.5*smoothstep(-1.5,1.6,plume*artWisps+.35*fine),artThinning*edge*mix(.55,1.0,smoothstep(0.0,.9,size-artSolid)));
    float contrast=artFibers*(mix(.40,.10,artThinning)+mix(.65,.25,artThinning)*out_);
    float body=inner*cover*exp(contrast*(.32*broad+.58*busy*fine+.55*busy*hair+.40*silk)-.44*contrast*contrast);
    float lines=ridge(fine,.22)+.8*ridge(hair,.25);
    float heat=.86+.30*exp(-(r-artInner)/(.13*artInner))+artFibers*(.045*broad+busy*(.055*fine+.06*hair+.05*silk+.13*(lines-.55)))-mix(1.0*smoothstep(-.02,.85,out_),-.10+artFall*smoothstep(1.4,3.9,size)-.07*busy*(fine+.8*hair)*artFibers,artThinning);
    heat=clamp(heat-.50*(1.0-smoothstep(.0,.9,inner)),.05,1.45);
    // Wisps floating above and below, each its own pattern: dust in front of the body,
    // torn edges beyond it.
    float reach=smoothstep(artInner*1.02,artInner*1.30,r)*(1.0-smoothstep(.60,.95,out_));
    vec2 veil;
    for(int side=0;side<2;++side) {
        float seed=side==0?.19:.83;
        float a=strands(fiberNoise,turns,bent,omega,2.0,2.1,seed),b=strands(fiberNoise,turns,bent+.01*a,omega,3.0,4.7,seed+.31);
        float c=strands(fiberNoise,turns,bent-.006*a,omega,5.0,3.0,seed+.07);
        float n=.55*a+.50*b+.40*c,strand=ridge(b,.35)+.6*ridge(a,.25);
        float cut=smoothstep(-.1,2.8,n)*(.30+1.1*strand),torn=1.1*smoothstep(-.3,1.8,plume*(side==0?1.0:-1.0)+.3*c);
        veil[side]=reach*(.04+out_*(1.7-out_))*mix(cut,.10*torn,artThinning);
    }
    color=vec4(body,body*heat,artWisps*veil); // Weighted, so averages over texels stay right.
}
)GLSL";
}
