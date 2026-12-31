"""Native, sparse C2 track proposals. The ordinary survey vetter decides quality."""
from __future__ import annotations

import math
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree


def _peaks(image, limit=2200):
    """Use a bounded list of separated maxima with subpixel parabolic offsets."""
    z = np.where(np.isfinite(image), image, -np.inf)
    y, x = np.nonzero((z >= 2.4) & (z == maximum_filter(z, 5)))
    keep = (x > 0) & (y > 0) & (x < z.shape[1]-1) & (y < z.shape[0]-1)
    x, y = x[keep], y[keep]
    order = np.argsort(-z[y, x], kind="stable")[:limit]
    x, y = x[order], y[order]
    center = z[y, x]

    def offset(a, b):
        ok = np.isfinite(a) & np.isfinite(b) & (center > np.maximum(a, b))
        out = np.zeros_like(center)
        out[ok] = .5 * (b[ok]-a[ok]) / (2*center[ok]-a[ok]-b[ok])
        return out

    return np.column_stack((x + offset(z[y,x-1], z[y,x+1]),
                            y + offset(z[y-1,x], z[y+1,x])))


def peak_seeds(prep, times, limit, *, masked=False):
    """Propose straight paths from training images, allowing masked endpoints.

    Seek objects entering from the outer 5% of any detector edge, where
    masked data or a rapid fade can dilute a full-span stack. Require three
    peak votes and a sustained signal in four consecutive training images.
    In masked mode use the actual valid footprint instead of the rectangular
    edge. Skip missing samples when measuring runs. Keep a minimum of four
    usable training samples, three independent peak votes and a separate
    proposal budget. Use the same subset and budget for time controls.
    """
    times = np.asarray(times, float)
    span = float(np.ptp(times))
    if span <= 0 or len(times) < 7 or limit <= 0:
        return []
    cube = prep["raw_z_cube"]
    ref = prep["frames"][len(times)//2]
    spec = ref["spec"]
    scale = ref["scale_as"]
    vmin = max(5.5/span, spec.min_speed_as_h/(3600*scale))
    vmax = spec.max_speed_as_h/(3600*scale)
    train = np.flatnonzero(np.arange(len(times)) % 3 != 1)
    clock = times - (times.min() + span/2)
    chronological = train[np.argsort(clock[train])]
    height, width = cube.shape[1:]
    peaks = {i: _peaks(cube[i], 3200 if masked else 2200) for i in train}
    if masked:
        # A path that crosses a mask must have an anchor within its maximum
        # travel of a missing pixel. The square is a conservative prefilter.
        missing = ~np.isfinite(cube[train]).all(axis=0)
        missing[[0, -1], :] = True
        missing[:, [0, -1]] = True
        radius = min(max(width, height), math.ceil(span*vmax) + 2)
        near = maximum_filter(missing, size=2*radius+1)
        for f, p in peaks.items():
            x, y = np.rint(p).astype(int).T
            peaks[f] = p[near[y, x]]
    trees = {i:cKDTree(p) for i,p in peaks.items() if len(p)}
    drift = np.array([prep["star_vx_px_s"],prep["star_vy_px_s"]])
    star_exclusion = max(5.5/span, .22*np.linalg.norm(drift))
    peak_maps = {}
    for f,p in peaks.items():
        flag = np.zeros(cube.shape[1:], bool)
        u,v = np.rint(p).astype(int).T
        flag[v,u] = True
        peak_maps[f] = maximum_filter(flag, 5)
    # A small number of well-separated anchor pairs bounds the work on
    # crowded images and long sequences. All training epochs vote.
    anchors = train[np.unique(np.linspace(0, len(train)-1, min(7,len(train))).round().astype(int))]
    hits = []
    for k, i in enumerate(anchors):
        for j in anchors[k+1:]:
            dt = clock[j]-clock[i]
            if abs(dt) < .35*span or i not in trees or j not in trees:
                continue
            # Chunk to avoid materializing an all-pairs matrix on long spans.
            for start in range(0, len(peaks[i]), 128):
                a = peaks[i][start:start+128]
                pairs = cKDTree(a).sparse_distance_matrix(trees[j], abs(dt)*vmax, output_type="ndarray")
                pairs = pairs[pairs["v"] >= abs(dt)*vmin]
                if not len(pairs):
                    continue
                first = a[pairs["i"]]
                vel = (peaks[j][pairs["j"]]-first)/dt
                offset = first - vel*clock[i] - [ref["sun_x"],ref["sun_y"]]
                radial = -(vel*offset).sum(axis=1)
                # Reserve this extra pass for approaching sungrazers. The
                # original exhaustive grid still searches every direction.
                good = ((np.hypot(*(vel-drift).T) >= star_exclusion) &
                        (radial >= .35*np.hypot(*offset.T)*np.hypot(*vel.T)))
                if not masked:
                    entry = first - vel*(clock[i] + span/2)
                    edge = np.minimum(entry, [width, height] - entry).min(axis=1)
                    good &= edge < .05*min(height, width)
                if not good.any():
                    continue
                vel,first = vel[good],first[good]
                origin = first - vel*clock[i]
                total = np.zeros(len(vel))
                count = np.zeros(len(vel), int)
                votes = np.zeros(len(vel), int)
                run = np.zeros(len(vel), int)
                longest = run.copy()
                for f in chronological:
                    pos = origin + clock[f]*vel
                    x, y = np.rint(pos).astype(int).T
                    ok = (x>=0) & (y>=0) & (x<cube.shape[2]) & (y<cube.shape[1])
                    val = np.full(len(x), np.nan)
                    val[ok] = cube[f,y[ok],x[ok]]
                    total += np.nan_to_num(np.clip(val,-.5,3.5),nan=0.)
                    count += np.isfinite(val)
                    # Missing data neither add a vote nor count as a failed
                    # observation. A valid weak measurement still breaks a run.
                    updated = (run+1)*(val >= 1.5)
                    run = np.where(np.isfinite(val), updated, run) if masked else updated
                    longest = np.maximum(longest, run)
                    votes[ok] += peak_maps[f][y[ok],x[ok]]
                keep = (count >= max(4, math.ceil(len(train)*.6))) & (votes >= 3)
                if masked:
                    keep &= (count < len(train)) & (longest >= 3) & (total >= 5*np.sqrt(count))
                else:
                    keep &= longest >= 4
                which = np.flatnonzero(keep)
                if not len(which):
                    continue
                score = total[which] / np.sqrt(count[which]) + .5*longest[which]
                for idx in np.argsort(-score,kind="stable")[:limit]:
                    q = which[idx]
                    if score[idx] < 4.5:
                        break
                    hits.append((float(score[idx]), *origin[q], *vel[q]))
    kept = []
    # The native vetter anchors its coordinates to the first supplied time,
    # which need not be the earliest exposure in a shuffled trial.
    delta = float(times[0]-times.min())
    for score,x,y,vx,vy in sorted(hits,reverse=True):
        x, y = x + vx*delta, y + vy*delta
        if any(math.hypot(x-r["x"],y-r["y"]) < 3 and
               math.hypot(vx-r["vx"],vy-r["vy"])*span < 6 for r in kept):
            continue
        kept.append(dict(x=float(x), y=float(y), vx=float(vx), vy=float(vy), coarse_score=score))
        if len(kept)>=limit:
            break
    return kept


def passes_supplement_checks(candidate):
    """Stricter out-of-sample evidence for the additional search trials."""
    if not candidate or not candidate["quality"] or candidate["controls_as_strong"]:
        return False
    points = candidate["points"]
    return (
        candidate["n_used"] >= 6
        and candidate["support_n"] >= .8*candidate["n_used"]
        and candidate["held_score"] >= 3.5
        and sum(p[6] and p[5] > 1 for p in points) >= 2
        and all(p[5] > .5 for p in points)
        and candidate["full_score"] >= candidate["max_control_score"] + 1.5
        and candidate["rim_ratio"] <= .25
        and candidate["fwhm_px"] <= 3.5
    )
