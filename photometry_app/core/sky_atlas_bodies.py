"""Sky Atlas body identities. SkyAtlasObject holds an instantaneous position only."""
from dataclasses import dataclass
import math

from .sky_atlas import SkyAtlasObject
from .sky_atlas_comets import Comet


@dataclass(frozen=True, slots=True)
class Body:
    id: int
    name: str
    radius_km: float
    color: str
    polar_ratio: float = 1.
    pole_ra: float = 0.
    pole_dec: float = 90.
    spin_deg_day: float = 0.
    parent_id: int | None = None
    mpc_number: int | None = None
    absolute_magnitude: float | None = None
    slope: float = .15
    comet: Comet | None = None

    @property
    def kind(self):
        if self.comet:
            return "Comet"
        if self.parent_id:
            return "Natural Satellite"
        if self.mpc_number:
            return "Dwarf Planet" if self.mpc_number in (1, 134340, 136108, 136199, 136472) else "Asteroid"
        return "Planet"

    @property
    def aliases(self):
        if self.comet:
            return (self.comet.designation,)
        if self.mpc_number:
            number = str(self.mpc_number)
            return (f"({number}) {self.name}", f"{number} {self.name}", number)
        if self.parent_id is None:
            return ()
        parent = BODIES[self.parent_id].name
        number = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII")[self.id % 100 - 1]
        return (f"{parent} {number}", f"{parent} {self.name}", f"Moon of {parent}")

    def as_object(self, ra=math.nan, dec=math.nan, magnitude=None):
        # Search entries may be unresolved. Never use them as catalog pins.
        return SkyAtlasObject(self.name, self.kind,
                              ra, dec, magnitude, "Solar System", aliases=self.aliases, color=self.color,
                              comet=self.comet)


# Approximate axes and spin rates if the bundled NAIF text kernel is missing.
# Equatorial radii for planets, mean moon radii from ssd.jpl.nasa.gov/sats/phys_par/.
PLANETS = (
    Body(199, "Mercury", 2439.7, "#e5d6bc", 1., 281.01, 61.42, 6.1385),
    Body(299, "Venus", 6051.8, "#ffefd1", 1., 272.76, 67.16, -1.4814),
    Body(499, "Mars", 3396.2, "#ffa077", .9941, 317.68, 52.89, 350.892),
    Body(599, "Jupiter", 71492., "#ffe6c2", .93513, 268.057, 64.495, 870.536),
    Body(699, "Saturn", 60268., "#f7dd9b", .90204, 40.589, 83.537, 810.794),
    Body(799, "Uranus", 25559., "#b6e9ec", .97707, 257.311, -15.175, -501.16),
    Body(899, "Neptune", 24764., "#90b9f4", .98292, 299.36, 43.46, 541.14),
)
# The small-body kernel uses the PCK's 2,000,000 + MPC convention. PLU060
# supplies Pluto's actual center (999), distinct from the system barycenter.
# JPL Horizons equatorial axes, SBDB photometric H,G for numbered asteroids.
# Unresolved trans-Neptunian diameters are approximate NASA Science values.
MINOR_PLANETS = (
    Body(999, "Pluto", 1188.3, "#e3c6a7", 1., 132.993, -6.163, 56.3625225,
         mpc_number=134340, absolute_magnitude=-1.),
    Body(2000001, "Ceres", 482.1, "#c8c6c3", 445.94/482.1, 291.42763, 66.76033, 952.1532635,
         mpc_number=1, absolute_magnitude=3.34, slope=.12),
    Body(2000002, "Pallas", 275., "#babec3", mpc_number=2, absolute_magnitude=4.12, slope=.11),
    Body(2000003, "Juno", 123.298, "#cfc4b8", mpc_number=3, absolute_magnitude=5.19, slope=.32),
    Body(2000004, "Vesta", 284.62, "#ded6cb", 226.33/284.62, 309.031, 42.235, 1617.3329428,
         mpc_number=4, absolute_magnitude=3.25, slope=.32),
    Body(2000010, "Hygiea", 203.56, "#bcbabb", mpc_number=10, absolute_magnitude=5.65),
    Body(2136108, "Haumea", 870., "#efeeee", mpc_number=136108, absolute_magnitude=.14),
    Body(2136199, "Eris", 1200., "#eae9e5", mpc_number=136199, absolute_magnitude=-1.26),
    Body(2136472, "Makemake", 715., "#d8b59d", mpc_number=136472, absolute_magnitude=-.25),
)
MOONS = tuple(
    Body(code, name, radius, color, parent_id=code // 100 * 100 + 99)
    for code, name, radius, color in (
        (401, "Phobos", 11.08, "#b3a398"), (402, "Deimos", 6.2, "#c1ada0"),
        (501, "Io", 1821.49, "#f1cc77"), (502, "Europa", 1560.8, "#e2d1b6"),
        (503, "Ganymede", 2631.2, "#b7aca0"), (504, "Callisto", 2410.3, "#95877f"),
        (601, "Mimas", 198.2, "#dedcdc"), (602, "Enceladus", 252.1, "#eef7ff"),
        (603, "Tethys", 531.1, "#e6e0db"), (604, "Dione", 561.4, "#dad6cc"),
        (605, "Rhea", 763.5, "#d2c9ba"), (606, "Titan", 2574.76, "#edb15e"),
        (607, "Hyperion", 135., "#c0aa94"), (608, "Iapetus", 734.5, "#c3b49e"),
        (701, "Ariel", 578.9, "#e8e7e2"), (702, "Umbriel", 584.7, "#a1a2a5"),
        (703, "Titania", 788.9, "#dbd3c9"), (704, "Oberon", 761.4, "#bcb1aa"),
        (705, "Miranda", 235.8, "#cbc8bd"), (801, "Triton", 1353.4, "#e6cfc1"),
    )
) + (
    Body(901, "Charon", 606., "#c1b9b5", parent_id=999, absolute_magnitude=.9),
    Body(902, "Nix", 18., "#d1cfcf", parent_id=999),
    Body(903, "Hydra", 18.5, "#dedede", parent_id=999),
    Body(904, "Kerberos", 6., "#c2c1c0", parent_id=999),
    Body(905, "Styx", 5.2, "#c6c5c5", parent_id=999),
)
BODIES = {b.id: b for b in (*PLANETS, *MINOR_PLANETS, *MOONS)}
BY_NAME = {b.name.casefold(): b for b in BODIES.values()}


def comet_body(comet: Comet) -> Body:
    # A comet is a point source with an extended coma, not a resolved planet.
    return Body(comet.spkid, comet.name, 0., "#a0ebd8", comet=comet)


def atlas_body(obj: SkyAtlasObject | None) -> Body | None:
    if obj is not None and obj.catalog == "Solar System":
        if obj.comet:
            return comet_body(obj.comet)
        return BY_NAME.get(obj.name.casefold())
    return None


def search_bodies(query: str, comets=()):
    key = " ".join(query.casefold().split())
    if len(key) < 2 and not key.isdecimal():
        return ()
    results = []
    for body in BODIES.values():
        names = (body.name.casefold(), *(name.casefold() for name in body.aliases))
        if (key in names if key.isdecimal() else any(name.startswith(key) for name in names)):
            results.append((key not in names, body.parent_id is not None, body.id))
    ordinary = tuple(BODIES[code].as_object() for _, _, code in sorted(results))
    matches = tuple(comet_body(c).as_object() for c in comets if key in ("comet", "comets") or c.matches(key))
    return ordinary + matches
