#include "cosmic/dark_matter.hpp"
#include "cosmic/flow.hpp"
#include <algorithm>
#include <cmath>
namespace cosmic {
namespace {
// The cube wraps around, and so does the 16-bit code.
std::uint16_t placeCode(float x) {return static_cast<std::uint16_t>(static_cast<int>(std::floor((x+1)*32768.f))&65535);}
std::uint16_t densityCode(float overMean) {
    float code=(std::log2(std::max(overMean,1e-6f))-darkDensityLow)/darkDensityRange;
    return static_cast<std::uint16_t>(std::clamp(code,0.f,1.f)*65535+.5f);
}
}
void measureDensity(std::vector<DarkPoint>& points) {
    constexpr int n=128,cells=n*n*n;
    if(points.empty()) return;
    const int count=static_cast<int>(points.size());
    // Eight nearest cells of a position, with their weights.
    auto around=[](DarkPoint const& p,auto visit) {
        std::uint16_t const at[3]={p.x,p.y,p.z};int i[3],j[3];float f[3];
        for(int d=0;d<3;++d) {float v=at[d]*(float(n)/65536)-.5f;int b=static_cast<int>(std::floor(v));f[d]=v-b;i[d]=(b+n)%n;j[d]=(b+1)%n;}
        for(int c=0;c<8;++c) visit(((c&4?j[2]:i[2])*n+(c&2?j[1]:i[1]))*n+(c&1?j[0]:i[0]),(c&1?f[0]:1-f[0])*(c&2?f[1]:1-f[1])*(c&4?f[2]:1-f[2]));
    };
    std::vector<float> grid(cells,0.f),scratch(cells);
    #pragma omp parallel
    {
        std::vector<float> own(cells,0.f);
        #pragma omp for schedule(static) nowait
        for(int k=0;k<count;++k) around(points[k],[&](int i,float w){own[i]+=w;});
        #pragma omp critical
        for(int i=0;i<cells;++i) grid[i]+=own[i];
    }
    // Sparse particles need a wider average before their density means anything.
    const int passes=count<1000000?2:1;
    for(int pass=0;pass<passes;++pass) for(int axis=0;axis<3;++axis) {
        const int step=axis==0?1:axis==1?n:n*n;
        #pragma omp parallel for schedule(static)
        for(int i=0;i<cells;++i) {
            const int at=(i/step)%n;
            scratch[i]=.5f*grid[i]+.25f*(grid[at?i-step:i+step*(n-1)]+grid[at<n-1?i+step:i-step*(n-1)]);
        }
        grid.swap(scratch);
    }
    const float scale=float(cells)/count;
    #pragma omp parallel for schedule(static)
    for(int k=0;k<count;++k) {
        float rho=0;around(points[k],[&](int i,float w){rho+=grid[i]*w;});
        points[k].density=densityCode(rho*scale);
    }
}
DarkPoint pathPoint(float x,float y,float z,float gasDensity) {
    // Frames scale a cosmological volume's gas to a mean of 0.08.
    return {placeCode(x),placeCode(y),placeCode(z),densityCode(gasDensity/.08f)};
}
DarkPoints pathPoints(std::vector<Tracer> const& tracers,int limit) {
    const std::size_t count=std::min<std::size_t>(tracers.size(),std::max(limit,0));
    auto points=std::make_shared<std::vector<DarkPoint>>(count);
    for(std::size_t i=0;i<count;++i) {auto const& t=tracers[i*tracers.size()/count];(*points)[i]=pathPoint(t.position.x,t.position.y,t.position.z,t.density);}
    return points;
}
DarkPoints darkPoints(std::vector<DarkParticle> const& particles) {
    auto points=std::make_shared<std::vector<DarkPoint>>(particles.size());
    #pragma omp parallel for schedule(static)
    for(int i=0;i<static_cast<int>(particles.size());++i) {
        auto const& p=particles[i].position;(*points)[i]={placeCode(p.x),placeCode(p.y),placeCode(p.z),0};
    }
    measureDensity(*points);
    return points;
}
}
