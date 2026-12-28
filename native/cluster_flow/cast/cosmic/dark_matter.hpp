#pragma once
// CAst: dark matter as the web view draws it and recordings keep it.
#include "cosmic/cosmology.hpp"
#include <cstdint>
#include <memory>
#include <vector>
namespace cosmic {
// Position across the periodic cube, and log2 of the local density over the mean, coded by
// darkDensityCode. Particles keep their index from frame to frame.
struct DarkPoint { std::uint16_t x,y,z,density; };
static_assert(sizeof(DarkPoint)==8);
using DarkPoints=std::shared_ptr<std::vector<DarkPoint> const>;
inline constexpr float darkDensityLow=-6,darkDensityRange=20;
DarkPoints darkPoints(std::vector<DarkParticle> const& particles);
// Up to limit of the gas tracers, spread evenly over them, with the same coding. Tracers keep
// their index too, so the same places in two frames are one path.
struct Tracer;
DarkPoints pathPoints(std::vector<Tracer> const& tracers,int limit);
DarkPoint pathPoint(float x,float y,float z,float gasDensity);
// Fills in the density of points that have only positions.
void measureDensity(std::vector<DarkPoint>& points);
}
