"""Independent exposure checks for a follow-up assignment."""
from __future__ import annotations

import warnings
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter, map_coordinates
from PIL import Image
from photometry_app.core import discovery_v2
from photometry_app.core.research_ztf import epochs, extract, regrid, serialize, decisions, catalog


def register(batch, paths):
    ref = WCS(naxis=2)
    ref.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    ref.wcs.crval = [batch["ra"], batch["dec"]]
    ref.wcs.crpix = [166,166]
    ref.wcs.cdelt = [-1/3600,1/3600]
    planes = []
    for f,path in zip(batch["frames"],paths):
        image,h = fits.getdata(path,header=True)
        if abs(h["OBSJD"]-f["obsjd"]) > 1e-6:
            raise ValueError("Wrong time")
        image = (image.astype(np.float32)-np.nanmedian(image))*10**(.4*(26.-h["MAGZP"]))
        plane, _ = regrid(image,WCS(h).celestial,ref,(331,331))
        planes.append(plane)
    cube = np.stack(planes)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="All-NaN slice encountered")
        template = np.nanmedian(cube,axis=0)
    template[np.isfinite(cube).sum(axis=0)<4] = np.nan
    return ref, cube-template, template


def stack(ref, frames, batch, output):
    """Find one offset on odd exposures, then score exactly there on even ones."""
    rad = int(np.ceil(max(f["prediction"]["radius_arcsec"] for f in batch["frames"])))
    side = max(60, rad+8)
    yy,xx = np.mgrid[-side:side+1,-side:side+1]
    fields = []
    for image, f in zip(frames, batch["frames"]):
        p = f["prediction"]
        cx, cy = ref.world_to_pixel_values(p["ra"],p["dec"])
        filtered = gaussian_filter(image,max(.7,f["seeing"]/2.355),truncate=3)
        cut = map_coordinates(filtered,(yy+cy,xx+cx),order=1,cval=np.nan)
        med = np.nanmedian(cut)
        sig = np.nanmedian(np.abs(cut-med))*1.4826
        if not sig > 0:
            raise ValueError("No usable sky")
        fields.append((cut-med)/sig)

    def combine(array):
        count = np.isfinite(array).sum(axis=0)
        ok = count >= max(3, int(np.ceil(len(array)*.6)))
        return np.where(ok,np.nansum(np.clip(array,-5,5),axis=0)/np.sqrt(np.maximum(count,1)),np.nan)

    odd, even = combine(fields[::2]), combine(fields[1::2])
    inside = np.hypot(xx,yy) <= rad
    y,x = np.unravel_index(np.nanargmax(np.where(inside,odd,np.nan)),odd.shape)
    pixels = np.array([frame[y,x] for frame in fields])
    signal = float(even[y,x]) if np.isfinite(even[y,x]) else None
    supported = bool(odd[y,x]>=6. and signal is not None and signal>=5.
                     and np.sum(pixels[1::2]>2) >= max(2,len(fields)//5))
    montage = np.hstack([odd, even, combine(fields)])
    im = Image.fromarray(np.clip(70 + 16*np.nan_to_num(montage),0,255).astype(np.uint8))
    im.resize((im.width*3,im.height*3), Image.Resampling.NEAREST).save(output/"split-stack.png")
    return dict(radius_arcsec=rad, east_arcsec=int(side-x), north_arcsec=int(y-side),
                selection_score=float(odd[y,x]), validation_score=signal,
                z=[float(v) if np.isfinite(v) else None for v in pixels], supported=supported)


def analyse(batch, paths, output, *, catalog_source=None):
    times = epochs(batch)
    ref, residual, template = register(batch, paths)
    split = stack(ref,residual,batch,output)
    rows = extract(np.nan_to_num(residual),np.nan_to_num(template),paths,times,"v2",2.,3.1,250)
    found = discovery_v2.link(rows,frame_times=times, pixel_scale_arcsec_per_pixel=1.,
                              minimum_candidate_frames=5, min_seed_displacement_px=2.,
                              min_motion_px_per_hour=4.,max_motion_px_per_hour=100.,
                              min_fraction=.40, max_rms=.65)
    tracks = serialize(found,ref,"third")
    coverage = 0
    if tracks:
        report = (catalog_source or catalog)(batch, output)
        coverage = sum(bool(q["ok"]) for q in report["queries"])
        checks = decisions(tracks,report)
        for k,t in tracks.items():
            t["screen"] = checks[k]
            shifts = []
            for o in t["observations"]:
                p = batch["frames"][o["i"]]["prediction"]
                a,b = ref.world_to_pixel_values(p["ra"],p["dec"])
                shifts.append([float(a)-o["x"],o["y"]-float(b)])
            offset = np.mean(shifts,axis=0)
            t["offset_arcsec"] = offset.tolist()
            t["scatter_arcsec"] = float(np.sqrt(np.mean(np.sum((shifts-offset)**2,axis=1))))
            t["consistent"] = bool(np.linalg.norm(offset) <= split["radius_arcsec"] and t["scatter_arcsec"] < 1.)
    return dict(id=batch["id"], finished=True, split=split, tracks=tracks,coverage=coverage)
