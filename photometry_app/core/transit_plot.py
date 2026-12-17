"""Presentation of a measured or predicted transit, from a saved fit record."""
from datetime import datetime, timedelta, timezone
from textwrap import wrap

import numpy as np
from astropy import units as u
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.time import Time
from astropy.utils import iers
from matplotlib import dates as mdates
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

from .plotting import resolve_light_curve_theme_colors


TRANSIT_PLOT_LAYOUT = 4


def _barycentric_to_utc(record, bjds):
    planet = record["planet"]
    if "target_radec_deg" in record:
        target = SkyCoord(*record["target_radec_deg"], unit=u.deg)
    elif planet.get("ra_j2000") and planet.get("dec_j2000"):
        target = SkyCoord(planet["ra_j2000"], planet["dec_j2000"], unit=(u.hourangle, u.deg))
    else:
        # Some older archive reports contain the orbit but no sky position.
        return None
    timings = record.get("timing") or []
    site = timings[0].get("site_deg_m") if timings else None
    location = (EarthLocation.from_geodetic(*site) if site else
                EarthLocation.from_geocentric(0, 0, 0, unit=u.m))
    bary = Time(bjds, format="jd", scale="tdb", location=location)
    with iers.conf.set_temp("auto_download", False), iers.conf.set_temp("auto_max_age", None):
        return (bary - bary.light_travel_time(target)).utc.datetime


def _mark_predicted_window(ax, record, x, utc_dates, color):
    planet = record["planet"]
    offsets = np.array([-.5, 0., .5]) * planet["duration_hours"] / 24
    contacts = offsets / planet["period_days"]
    phase = record["fit"]["phase"]
    first, last = phase[0], phase[-1]
    start, end = max(first, contacts[0]), min(last, contacts[2])
    if start >= end:
        return
    # Clip to the observed interval so a partial observation keeps its own scale.
    ax.axvspan(*np.interp([start, end], phase, x), color=color, alpha=.08, linewidth=0, zorder=0)
    # Only interpolate visible contacts; a contact outside the run must never snap to its edge.
    visible = [(np.interp(p, phase, x), label, p) for p, label in zip(contacts, ("Start", "Midpoint", "End"))
               if first <= p <= last]
    if not visible:
        ax.text(.5, 1.015, "Within predicted transit", ha="center", transform=ax.transAxes,
                color=color, fontsize=8)
        return
    xmin, xmax = ax.get_xlim()
    crowded = len(visible) > 1 and (visible[1][0]-visible[0][0]) / (xmax-xmin) < .17
    summary = []
    for position_x, label, p in visible:
        clock = ""
        if utc_dates is not None:
            utc = mdates.num2date(np.interp(p, phase, utc_dates), tz=timezone.utc) + timedelta(seconds=30)
            clock = utc.strftime("%H:%M UTC")
        ax.axvline(position_x, color=color, ls=":", lw=.9, alpha=.8, zorder=1)
        if not crowded:
            position = (position_x-xmin)/(xmax-xmin)
            align = "left" if position < .08 else "right" if position > .92 else "center"
            ax.text(position_x, 1.012, f"Predicted {label.lower()}\n{clock}".rstrip(), ha=align, va="bottom",
                    transform=ax.get_xaxis_transform(), color=color, fontsize=8, linespacing=1.13)
        else:
            summary.append(f"{label} {clock}".strip())
    if crowded:
        ax.text(0, 1.015, "Predicted window   " + "   ·   ".join(summary), transform=ax.transAxes, color=color, fontsize=8)


def _exposure_length(record):
    shortest, longest = min(record["exposures"]), max(record["exposures"])
    return f"{shortest:g} s" if shortest == longest else f"{shortest:g}–{longest:g} s"


def _observation_start(record):
    return datetime.fromisoformat(record["start_utc"][:19]).strftime("%d %b %Y at %H:%M UTC")


def transit_detail_groups(record):
    """Label/value pairs shared by the in-app details and the PDF."""
    fit = record["fit"]
    predicted = f"{fit['predicted_bjd']:.6f} BJD TDB"
    if fit["predicted_unc_min"] is not None:
        predicted += f"  (±{fit['predicted_unc_min']:.1f} min)"
    timing = [("Predicted midpoint", predicted)]
    model = [("Baseline", fit["baseline"].capitalize())]
    if fit["fitted"]:
        lo, hi = fit["mid_errors_days"]
        timing += [
            ("Measured midpoint", f"{fit['mid_bjd']:.6f} BJD TDB  (−{lo*1440:.1f} / +{hi*1440:.1f} min)"),
            ("Observed − predicted", f"{fit['oc_min']:+.1f} min"),
        ]
        lo, hi = fit["radius_errors"]
        model += [
            ("Light lost", f"{100*fit['depth']:.2f}%"),
            ("Planet / star radius", f"{fit['radius']:.4f}  (−{lo:.4f} / +{hi:.4f})"),
            ("Predicted radius ratio", f"{record['planet']['rp_over_rs']:.4f}"),
            ("Residual scatter", f"{fit['scatter_ppt']:.2f} ‰"),
        ]
        if fit["autocorrelation"] is not None:
            model.append(("Residual autocorrelation", f"{fit['autocorrelation']:.2f}"))
    if fit["message"] != "Transit measured.":
        model.append(("Fit assessment", fit["message"].removeprefix("Transit measured.").strip()))
    if record["broadband_approximation"]:
        model.append(("Filter model", "Broad optical response used for the clear filter"))
    if record["geocentric_timing"]:
        timing.append(("Timing reference", "Earth center used because the observing site is unknown"))
    observation = [
        ("Start", _observation_start(record)), ("Filter", record["filter"]),
        ("Observing span", f"{record['span_hours']:.2f} h"),
        ("Exposures", f"{len(record['exposures'])} × {_exposure_length(record)}"),
    ]
    for key, label in (("observer", "Observer"), ("site", "Observatory"),
                       ("telescope", "Telescope"), ("camera", "Camera")):
        if record.get(key):
            observation.append((label, record[key]))
    return [("Transit timing", timing), ("Fit details", model), ("Observation", observation)]


def transit_figure(record, theme, custom, x_axis="utc", *, figure=None):
    fit = record["fit"]
    phase = np.asarray(fit["phase"])
    if record.get("midpoints_utc"):
        utc_dates = mdates.date2num(np.asarray(record["midpoints_utc"], dtype="datetime64[us]"))
    else:
        times = _barycentric_to_utc(record, fit["predicted_bjd"] + phase * record["planet"]["period_days"])
        utc_dates = mdates.date2num(times) if times is not None else None
    if x_axis == "utc" and utc_dates is None:
        raise ValueError("Exposure times are unavailable for this report.")
    x = utc_dates if x_axis == "utc" else phase
    grid_x = np.interp(fit["grid_phase"], phase, x)
    colors = resolve_light_curve_theme_colors(theme, custom)
    bg, ink, rule = (colors[k] for k in ("background_color", "axis_color", "grid_color"))
    fig = figure if figure is not None else Figure(figsize=(9.4, 7.2))
    fig.clear()
    fig.set_facecolor(bg)
    left, right = .105, .974
    fig.text(left, .94, record["planet"]["name"], color=ink, size=20, weight="bold")
    schedule = _observation_start(record)
    crosses_midnight = False
    if utc_dates is not None:
        first, last = mdates.num2date(utc_dates[[0, -1]], tz=timezone.utc)
        crosses_midnight = first.date() != last.date()
        end_format = "%d %b %Y %H:%M" if crosses_midnight else "%H:%M"
        schedule = f"{first:%d %b %Y}   {first:%H:%M}–{last:{end_format}} UTC"
    fig.text(right, .947, schedule, color=ink, size=10, ha="right")
    session = f"{record['filter']} filter   ·   {len(record['exposures'])} × {_exposure_length(record)}   ·   {record['span_hours']:.2f} h"
    fig.text(right, .911, session, color=ink, size=9, ha="right")

    if fit["fitted"]:
        offset = fit["oc_min"]
        delta = f"{abs(offset):.1f} min {'later' if offset > 0 else 'earlier'}"
        metrics = (("Light lost", f"{100*fit['depth']:.2f}%"),
                   ("Midpoint vs. prediction", delta if round(offset, 1) else "On time"),
                   ("Residual scatter", f"{fit['scatter_ppt']/10:.2f}%"))
        note = "     ·     ".join(f"{label}  {value}" for label, value in metrics)
    else:
        note = fit["message"]
    fig.text(left, .024, note, size=9, color=ink)

    main, residual = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [4.8, 1]})
    fig.subplots_adjust(left=left, right=right, bottom=.133, top=.821, hspace=.10)
    for ax in (main, residual):
        ax.set_facecolor(bg)
        ax.tick_params(colors=ink, labelsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(rule)
        ax.yaxis.label.set_color(ink)
        ax.xaxis.label.set_color(ink)
        ax.grid(axis="y", color=rule, alpha=float(colors["grid_alpha"]))
        ax.set_axisbelow(True)
    residuals = fit["residuals"] if fit["fitted"] else np.asarray(fit["normalized"]) - fit["expected"]
    for ax, values in ((main, fit["normalized"]), (residual, residuals)):
        marks = ax.errorbar(x, values, yerr=fit["uncertainty"], fmt="o", ms=3,
                            color=colors["point_brush"], ecolor=colors["error_bar_color"],
                            elinewidth=.65, label="Measurements", zorder=2)
        for bar in marks.lines[2]:
            bar.set_alpha(.55)
    main.plot(grid_x, fit["expected_line"], "--", color=ink, label="Predicted")
    if fit["fitted"]:
        main.plot(grid_x, fit["fitted_line"], color=colors["fit_curve_color"],
                  lw=2, label="Measured fit")
    if np.ptp(x) == 0:
        half_span = max(60., max(record["exposures"])) / 86400
        if x_axis == "phase":
            half_span /= record["planet"]["period_days"]
        main.set_xlim(x[0] - half_span, x[0] + half_span)
    residual.axhline(0, color=colors["fit_curve_color"], lw=1)
    main.legend(loc="lower left", frameon=True, facecolor=bg, edgecolor="none", framealpha=.82,
                labelcolor=ink, fontsize=8, labelspacing=.3)
    _mark_predicted_window(main, record, x, utc_dates, colors["point_brush"])
    main.set_ylabel("Relative brightness")
    residual.set_ylabel("Residual flux" if fit["fitted"] else "Data − predicted")
    if x_axis == "utc":
        locator = mdates.AutoDateLocator(tz=timezone.utc, minticks=4, maxticks=8)
        clock_format = "%H:%M:%S" if np.ptp(x)*1440 < 5 else "%H:%M"
        if crosses_midnight:
            clock_format = "%d %b " + clock_format
        residual.xaxis.set_major_locator(locator)
        residual.xaxis.set_major_formatter(mdates.DateFormatter(clock_format, tz=timezone.utc))
        residual.set_xlabel("Exposure midpoint (UTC)")
    else:
        residual.set_xlabel("Orbital phase (zero at predicted midpoint)")
    fig.align_ylabels([main, residual])
    return fig


def save_transit_figures(record, directory, theme, custom):
    fig = transit_figure(record, theme, custom)
    fig.savefig(directory / "Transit.png", dpi=150)
    transit_figure(record, theme, custom, x_axis="phase").savefig(directory / "Transit-phase.png", dpi=150)
    with PdfPages(directory / "Transit.pdf") as pdf:
        pdf.savefig(fig)
        colors = resolve_light_curve_theme_colors(theme, custom)
        details = Figure(figsize=(8.3, 11.7), facecolor=colors["background_color"])
        ax = details.add_axes([.075, .045, .85, .91])
        ax.axis("off")
        text = dict(color=colors["axis_color"], va="top", parse_math=False)
        ax.text(0, 0, record["planet"]["name"], size=19, weight="bold", **text)
        row = 1.4
        for group, fields in transit_detail_groups(record):
            ax.text(0, row, group, size=13, weight="semibold", **text)
            row += 1.1
            for label, value in fields:
                lines = wrap(str(value), width=53)
                ax.text(0, row, label, size=10, **text)
                ax.text(.36, row, "\n".join(lines), size=10, **text)
                row += max(1, len(lines))*.72 + .16
            row += .5
        # Grow the page for long observer or instrument names rather than clipping them.
        details.set_figheight(max(9, row*.36))
        ax.set_ylim(row, 0)
        pdf.savefig(details)
