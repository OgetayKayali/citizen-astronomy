"""Synthetic, offline FITS responses for the isolated desktop worker tests."""
from contextlib import contextmanager
import io
from unittest.mock import patch

import ztf_work as codec


@contextmanager
def synthetic_archive(manifest):
    import numpy as np
    import requests
    from astropy.io import fits
    from astropy.wcs import WCS
    from photometry_app.core import discovery_screening as sky
    from photometry_app.core import research_ztf as search

    batch=codec.expand(manifest)
    images={f["url"]:f for f in batch["frames"]}
    rng=np.random.default_rng(73)
    def synthetic_response(session,req,**kwargs):
        frame=images[req.url]
        w=WCS(naxis=2)
        w.wcs.crpix=[96.,96.]
        w.wcs.crval=[143.,17.]
        w.wcs.cdelt=[-1/3600,1/3600]
        w.wcs.ctype=["RA---TAN","DEC--TAN"]
        hdr=w.to_header()
        hdr.update(OBSJD=frame["obsjd"],EXPTIME=30.,PIXSCALE=1.,MAGZP=25.)
        output=io.BytesIO()
        noise=rng.normal(size=(192,192)).astype("f4")
        if batch["observer"]=="W84":
            primary=fits.PrimaryHDU()
            primary.header["MJD-OBS"]=frame["obsjd"]-2400000.5
            primary.header.update(EXPTIME=30.,INSTRUME="DECam")
            fits.HDUList([primary,fits.ImageHDU(noise,hdr)]).writeto(output)
        else:
            fits.writeto(output,noise,hdr)
        response=requests.Response()
        response.status_code=200
        response.raw=io.BytesIO(output.getvalue())
        return response
    def fake_catalog(epochs,**kwargs):
        report=dict(schema=sky._SCHEMA, field=kwargs, tracks={},
                    queries=[dict(ok=False,predictions=[],epoch_utc=t.isoformat()) for t in epochs])
        report["catalog_sha256"]=sky._checksum(report)
        return report
    with patch.object(requests.Session,"send",synthetic_response), patch.object(
            search,"query_field",fake_catalog):
        yield search
