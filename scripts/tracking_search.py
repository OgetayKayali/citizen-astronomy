"""Run CAst's CPU or CUDA search on a registered, signed residual cube."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from astropy.io import fits

from photometry_app.core.tracking_search import search_tracks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cube", type=Path, help="3-D FITS primary array, ordered (time, y, x)")
    parser.add_argument("midpoints", type=Path, help="Text rows of seconds and seeing FWHM in pixels")
    parser.add_argument("velocities", type=Path, help="Text rows of vx vy, in pixels per second")
    parser.add_argument("--mode", choices=["fast", "deep"], default="fast")
    parser.add_argument("--backend", choices=["cpu", "auto", "cuda"], default="cpu")
    parser.add_argument("--threshold", type=float, default=6.)
    parser.add_argument("--limit", type=int, default=25)
    args = parser.parse_args()
    header = np.loadtxt(args.midpoints, ndmin=2)
    if header.shape[1] != 2:
        parser.error("Expected two columns of midpoint seconds and FWHM")
    times, widths = header.T
    velocities = np.loadtxt(args.velocities, ndmin=2)
    tracks = search_tracks(fits.getdata(args.cube, 0), times, velocities,
                           fwhm=widths, threshold=args.threshold,
                           max_candidates=args.limit, mode=args.mode, backend=args.backend)
    print(json.dumps(dict(mode=args.mode, requested_backend=args.backend, threshold=args.threshold,
                          reference_s=times.min()+np.ptp(times)/2,
                          tracks=[asdict(track) for track in tracks]), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
