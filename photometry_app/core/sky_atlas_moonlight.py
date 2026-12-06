"""Clear-sky lunar illumination for a night-adapted Sky Atlas view."""
from dataclasses import dataclass
import math

from photometry_app.core.sky_atlas_sun import night_luminance, solar_transmission


@dataclass(frozen=True, slots=True)
class Moonlight:
    ground: float = 0.
    sky: float = 0.
    glare: float = 0.
    magnitude_loss: float = 0.


def lunar_illumination(state, solar_luminance, bortle, atmosphere):
    if state is None or state.altitude_deg <= 0 or state.illuminated_fraction <= 0:
        return Moonlight()
    # Krisciunas & Schaefer (1991), Eq. 20, normalized to full Moon.
    # Taper the fit to zero at conjunction, outside its calibrated range.
    angle = state.phase_angle_deg
    phase = 10**(-.4*(.026*angle + 4e-9*angle**4))
    phase *= min(1., state.illuminated_fraction/.025)
    up = math.sin(math.radians(state.altitude_deg))
    beam = phase*(384400/state.distance_km)**2
    if atmosphere:
        beam *= solar_transmission(state.altitude_deg)[1]
    # Horizontal illuminance includes the cosine of the angle of incidence.
    # Compress for display and let twilight progressively dominate exposure.
    night = 1/(1+solar_luminance/.025)
    ground = min(1., (beam*up)**.5)*night
    scattered = beam*up**.4 if atmosphere else 0.
    sky = min(1., scattered**.55)*night
    glare = min(1., beam**.5)*min(1., up/.04)*night if atmosphere else 0.
    loss = 1.25*math.log10(1+.0038*scattered/(night_luminance(bortle)+solar_luminance))
    # Catalog selection caches use the limiting magnitude as part of their key.
    return Moonlight(ground, sky, glare, round(loss, 2))
