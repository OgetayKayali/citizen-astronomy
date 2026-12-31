"""Scientific processing shared by the desktop worker and the operator CLI."""
import hashlib
import json
from pathlib import Path
import tempfile
from uuid import UUID

from photometry_app.core.research_storage import RESULTS as OUTPUT, prepare_results
if __package__:
    from . import nea_work as codec
    from .ztf_work import ENGINE, RECOVERY, validate_report
    from .nea_work import (NEA_ENGINE, NEA_FOLLOWUP, OC_ENGINE, OC_FOLLOWUP, SOLAR_ENGINE, SOLAR_FOLLOWUP,
                           TESS_ENGINE, TESS_FOLLOWUP, expand_any, is_nea_followup, is_nea_manifest,
                           validate_any_report, validate_nea_report)
    from .oc_work import OC_ENGINES, OC_VERSION, is_oc_followup, is_oc_manifest
    from .solar_work import (SOLAR_ENGINES, SOLAR_VERSION, build_solar_report, is_solar_followup, is_solar_manifest)
    from .tess_work import (EB_ENGINE, EB_VERSION, eb_report, is_tess_followup, is_tess_manifest,
                            tess_candidate_in_range, tess_followup_in_range, validate_tess_report)
else:
    import nea_work as codec
    from ztf_work import ENGINE, RECOVERY, validate_report
    from nea_work import (NEA_ENGINE, NEA_FOLLOWUP, OC_ENGINE, OC_FOLLOWUP, SOLAR_ENGINE, SOLAR_FOLLOWUP,
                          TESS_ENGINE, TESS_FOLLOWUP, expand_any, is_nea_followup, is_nea_manifest,
                          validate_any_report, validate_nea_report)
    from oc_work import OC_ENGINES, OC_VERSION, is_oc_followup, is_oc_manifest
    from solar_work import (SOLAR_ENGINES, SOLAR_VERSION, build_solar_report, is_solar_followup, is_solar_manifest)
    from tess_work import (EB_ENGINE, EB_VERSION, eb_report, is_tess_followup, is_tess_manifest,
                           tess_candidate_in_range, tess_followup_in_range, validate_tess_report)


def summary(result):
    deep = result["metrics"]["deep"]
    sample = []
    for track in result["tracks"].values():
        if track["screen"]["status"] == "unmatched":
            first = track["observations"][0]
            sample.append([float(v) for v in (first["ra"], first["dec"], track["speed"], track["rms"])])
            if len(sample) == 10:
                break
    return dict(tracks=int(deep["tracks"]), unmatched=int(deep["status"].get("unmatched",0)),
                coverage=int(result["coverage"]), shuffled=int(deep["shuffled"]), sample=sample)


def scientific_report(result, hashes):
    # Saved benchmark results can also contain standard and legacy detections.
    result = dict(result, tracks={k:t for k,t in result["tracks"].items() if k.startswith("deep-")})
    report = summary(result)
    tracks = []
    for key, track in result["tracks"].items():
        screen = track["screen"]
        points = [[int(obs["i"]), *[float(obs[k]) for k in ("ra","dec","x","y","snr")]]
                  for obs in track["observations"]]
        tracks.append(dict(id=key, status=screen["status"], name=screen.get("name") or "",
                           speed=float(track["speed"]), rms=float(track["rms"]), points=points))
    report["science"] = dict(version=1, hashes=list(hashes), tracks=tracks)
    return validate_report(report, len(hashes), science=True)


def decam_cutout(session,frame,path, *, before_write=None):
    """Keep only one public multi-extension DECam exposure on disk at a time."""
    import numpy as np
    from astropy.io import fits
    from astropy.nddata import Cutout2D
    from astropy.wcs import WCS
    raw=path.with_suffix(".fz")
    from photometry_app.core import research_images as store
    cache = vars(session).get("archive_cache")
    url = frame["url"]
    restored = cache and cache.restore(url, raw, 768_000_000, before_write)
    if not restored:
        with session.get(url,stream=True,timeout=(15,150)) as response, raw.open("xb") as f:
            for block in response.iter_content(262144):
                if before_write:
                    before_write(f.tell(), len(block))
                f.write(block)
                if f.tell()>768_000_000:
                    raise ValueError("Oversize DECam product")
            store.check_length(response, f.tell())
    with fits.open(raw,memmap=False) as hdus:
        hdr=hdus[0].header
        if ("decam" not in hdr.get("INSTRUME","").lower() or
                abs(float(hdr["MJD-OBS"])+2400000.5-frame["obsjd"])>2/86400 or
                abs(float(hdr["EXPTIME"])-frame["exptime"])>1):
            raise ValueError("Unexpected DECam exposure")
        for hdu in hdus[1:]:
            if not hdu.is_image or hdu.header.get("NAXIS")!=2:
                continue
            wcs=WCS(hdu.header).celestial
            if wcs.pixel_n_dim!=2:
                continue
            p=frame["prediction"]
            x,y=wcs.world_to_pixel_values(p["ra"],p["dec"])
            if not (20<x<hdu.header["NAXIS1"]-20 and 20<y<hdu.header["NAXIS2"]-20):
                continue
            cut=Cutout2D(hdu.data.astype("f4"),(float(x),float(y)),(1500,1500),wcs=wcs,mode="partial")
            scatter=np.nanmedian(np.abs(cut.data-np.nanmedian(cut.data)))
            if not np.isfinite(scatter) or scatter<=0:
                raise ValueError("Invalid DECam background")
            out=cut.wcs.to_header(relax=True)
            out.update(OBSJD=frame["obsjd"],MAGZP=26.)
            image = cut.data/scatter
            if before_write:
                # Raw exposure and FITS cutout coexist until the cutout is saved.
                # Allow extra space for the WCS header and FITS block padding.
                before_write(raw.stat().st_size, image.nbytes + 65536)
            fits.writeto(path,image,out)
            break
        else:
            raise ValueError("Predicted position falls outside usable DECam detectors")
    if cache and not restored:
        cache.put_file(url, raw)
    fingerprint = store.digest(raw)
    raw.unlink()
    return fingerprint


def recovery_report(result,hashes):
    tracks={"deep-"+k.split("-")[1]:t for k,t in result["tracks"].items()}
    counts={}
    for t in tracks.values():
        status=t["screen"]["status"]
        counts[status]=counts.get(status,0)+1
    data=dict(tracks=tracks,coverage=result["coverage"],
              metrics=dict(deep=dict(tracks=len(tracks),status=counts,shuffled=0)))
    report=scientific_report(data,hashes)
    s=result["split"]
    report["split"]=[s["east_arcsec"],s["north_arcsec"],s["selection_score"],
                     s["validation_score"] if s["validation_score"] is not None else -1,
                     sum(v is not None and v>2 for v in s["z"][1::2])]
    return validate_report(report,len(hashes),science=True,recovery=True)


def nea_report(result, hashes, *, followup=False):
    tracks = result["tracks"]
    unmatched = [
        [float(t["ra_deg"]), float(t["dec_deg"]), float(t["speed_as_h"]), float(t["held_score"])]
        for t in tracks if t["quality"] and t["status"] == "unmatched"
    ]
    report = dict(
        tracks=len(tracks),
        unmatched=len(unmatched),
        coverage=int(result["coverage"]),
        shuffled=int(result["quality_shuffled"]),
        sample=unmatched[:10],
        science=dict(
            version=2,
            engine=NEA_FOLLOWUP if followup else NEA_ENGINE,
            backend=str(result["backend"]),
            gpu_arch=str(result.get("gpu_arch") or ""),
            hashes=list(hashes),
            registration=result["registration"],
            passes=result["passes"],
            tracks=tracks,
            raw_shuffled=int(result["raw_shuffled"]),
        ),
    )
    if followup:
        report["followup"] = result["followup"]
    return validate_nea_report(report, len(hashes), followup=followup)


def tess_report(result, *, followup=False):
    # Previously saved measurements can pass vetting yet exceed the wire
    # limits. Keep them locally and build every count and sample from survivors.
    cands = [c for c in result["candidates"] if tess_candidate_in_range(c)]
    if followup:
        meta = result["followup"]
        if not tess_followup_in_range(meta):
            # Use the v3 no-usable-measurement representation. The original
            # values stay in evidence.json, never clipped into a detection.
            cands = []
            meta = dict(meta, supported=False, measured_depth_ppm=0.0, depth_ratio=0.0,
                        red_snr=0.0, phase_rank=999, n_transits=0)
    quality = [
        [float(c["ra_deg"]), float(c["dec_deg"]), float(c["depth_ppm"]), float(c["red_snr"])]
        for c in cands if c["quality"]
    ]
    report = dict(
        tracks=len(cands),
        unmatched=len(quality),
        coverage=int(result["stars_measured"]),
        shuffled=int(result["inverted_hits"]),
        sample=quality[:10],
        science=dict(
            version=3,
            engine=TESS_FOLLOWUP if followup else TESS_ENGINE,
            tile_sha256=str(result["tile_sha256"]),
            sector=int(result["sector"]),
            camera=int(result["camera"]),
            ccd=int(result["ccd"]),
            n_cadences_total=int(result["n_cadences_total"]),
            n_cadences_good=int(result["n_cadences_good"]),
            span_days=float(result["span_days"]),
            stars_catalog=int(result["stars_catalog"]),
            stars_measured=int(result["stars_measured"]),
            median_red_ppm=float(result["median_red_ppm"]),
            jitter_rms_px=float(result["jitter_rms_px"]),
            inverted_hits=int(result["inverted_hits"]),
            candidates=cands,
        ),
    )
    if followup:
        report["followup"] = dict(meta, supported=False) if meta["supported"] and not quality else meta
    return validate_tess_report(report, int(result["stars_catalog"]), followup=followup)


def _saved_tess_report(path, unit, batch, engine):
    """Resume after evidence was committed but before a report was built."""
    evidence = json.loads(path.read_bytes())
    result = evidence["result"]
    if (evidence["manifest"] != unit or evidence["engine"] != engine or result["engine"] != engine
            or any(result[k] != batch[k] for k in ("id", "sector", "camera", "ccd"))
            or result["stars_catalog"] != len(batch["stars"])
            or evidence["sha256"]["tile"] != result["tile_sha256"]):
        raise ValueError("Saved TESS measurements do not match this assignment")
    followup = engine == TESS_FOLLOWUP
    targets = ({batch["target_tic"]} if followup else
               {star["tic_id"] for star in batch["stars"] if star["own"]})
    if any(c["tic_id"] not in targets for c in result["candidates"]):
        raise ValueError("Saved TESS measurements contain an unassigned target")
    return tess_report(result, followup=followup)


def replay_asteroid(report, *, scratch=None, checkpoint=None):
    """Repeat an original submission with verified archive frames and no live catalog lookups.

    Use a fresh workspace so neither a prior submission nor a newer catalog
    cache can substitute for computation. Returns a fresh science report.
    """
    replay = report["replay"]
    unit, engine, assignment = replay["manifest"], replay["engine"], replay["assignment"]
    codec.validate_any_report(report, len(unit["frames"]), engine=engine, science=True,
                              unit=unit, assignment=assignment)
    catalog = codec.replay_catalog(report, unit, engine, assignment)
    lease = dict(id=assignment, manifest=unit, engine_version=engine, science_version=report["science"]["version"])
    with tempfile.TemporaryDirectory(dir=scratch) as root:
        return compute(lease, Path(root), scratch=scratch, checkpoint=checkpoint,
                       _replay=(report["science"]["hashes"], catalog))


def compute(lease, output=OUTPUT, *, checkpoint=None, scratch=None, storage=None, gpu_pace=None,
            oc_provider=None, on_preview=None, usage=None, _replay=None):
    import requests
    from photometry_app.core import research_images as store

    class Archive(requests.Session):
        def get(self, url, **kwargs):
            response = super().get(url, allow_redirects=False, **kwargs)
            if response.status_code != 200:
                response.close()
                raise store.ImageArchiveError(response.status_code, response.headers.get("Retry-After"))
            return response

    assignment = str(UUID(lease["id"]))
    unit = lease["manifest"]
    engine = lease.get("engine_version")
    solar = engine in SOLAR_ENGINES or is_solar_manifest(unit)
    solar_fup = engine == SOLAR_FOLLOWUP or is_solar_followup(unit)
    if solar and lease.get("science_version") not in (None, SOLAR_VERSION):
        raise ValueError("Incompatible solar survey lease")
    oc = (not solar) and (engine in OC_ENGINES or is_oc_manifest(unit))
    oc_fup = (not solar) and (engine == OC_FOLLOWUP or is_oc_followup(unit))
    if oc and lease.get("science_version") not in (None, OC_VERSION):
        raise ValueError("Incompatible O-C survey lease")
    binary = (not solar) and (not oc) and engine == EB_ENGINE
    if binary != (lease.get("science_version") == EB_VERSION):
        raise ValueError("Incompatible binary survey lease")
    tess = (not solar) and (not oc) and (binary or engine in (TESS_ENGINE, TESS_FOLLOWUP) or is_tess_manifest(unit))
    tess_fup = (not solar) and (not oc) and (engine == TESS_FOLLOWUP or is_tess_followup(unit))
    nea = (not solar) and (not oc) and (not tess) and (engine in (NEA_ENGINE, NEA_FOLLOWUP) or is_nea_manifest(unit))
    nea_fup = (not solar) and (not oc) and (not tess) and (engine == NEA_FOLLOWUP or is_nea_followup(unit))
    recovery = (not solar) and (not oc) and (not tess) and (not nea) and ("station" in unit)
    resolved_engine = (
        (SOLAR_FOLLOWUP if solar_fup else SOLAR_ENGINE) if solar else
        (OC_FOLLOWUP if oc_fup else OC_ENGINE) if oc else
        EB_ENGINE if binary else
        (TESS_FOLLOWUP if tess_fup else TESS_ENGINE) if tess else
        (NEA_FOLLOWUP if nea_fup else NEA_ENGINE) if nea else
        (RECOVERY if recovery else ENGINE)
    )
    batch = expand_any(unit, resolved_engine)
    science = lease.get("science_version") in (1, 2, 3, EB_VERSION, OC_VERSION, SOLAR_VERSION)
    fingerprint = hashlib.sha256(json.dumps(unit,sort_keys=True).encode()).hexdigest()
    destination = output / assignment
    saved = destination / "submission.json"
    expected_n = len(batch["targets"]) if oc else (len(batch["stars"]) if tess else len(batch["frames"]))
    record_replay = (lease.get("asteroid_replay_version") == 1 and science
                     and resolved_engine in codec.ASTEROID_ENGINES)
    if saved.exists():
        cache = json.loads(saved.read_text(encoding="utf8"))
        if cache["fingerprint"] != fingerprint:
            raise ValueError("Local assignment differs from server manifest")
        if not record_replay:
            cache["report"].pop("replay", None)
        return validate_any_report(cache["report"], expected_n, engine=resolved_engine, science=science,
                                   unit=unit, assignment=assignment)
    output.mkdir(parents=True, exist_ok=True)
    if storage:
        storage.check_results(output)
    incomplete = prepare_results(destination, scratch)
    print("Local evidence folder",destination)
    evidence = destination / "evidence.json"
    if oc:
        if usage is not None:
            usage.update(scratch=0, download=0)
        from photometry_app.core import oc_campaign
        provider = oc_provider if oc_provider is not None else oc_campaign.StagedArchivePhotometryProvider()
        report = oc_campaign.analyse_oc_unit(
            unit,
            provider=provider,
            assignment_id=assignment,
            followup=oc_fup,
            checkpoint=checkpoint,
        )
        if checkpoint:
            checkpoint("Saving local evidence", 96)
        store.write_json(
            evidence,
            dict(
                engine=resolved_engine,
                manifest=unit,
                sha256=dict(data=report["science"]["data_sha256"]),
                result=report,
            ),
            storage=storage,
        )
        store.write_json(saved, dict(fingerprint=fingerprint, report=report), storage=storage)
        if incomplete:
            try:
                incomplete.unlink()
            except OSError:
                pass
        return report
    if tess and not binary and evidence.is_file():
        if checkpoint:
            checkpoint("Preparing TESS report", 97)
        report = _saved_tess_report(evidence, unit, batch, resolved_engine)
        store.write_json(saved, dict(fingerprint=fingerprint, report=report), storage=storage)
        return report
    paths, hashes = [], {}
    screening = None

    def catalog_source(*args):
        nonlocal screening
        if _replay is not None:
            if _replay[1] is None:
                raise ValueError("Replay unexpectedly requires a catalog")
            return _replay[1]
        if nea:
            screening = nea_pipeline._skybot_cone(*args)
        else:
            from photometry_app.core.research_ztf import catalog
            screening = catalog(*args)
        return screening

    source = catalog_source if record_replay or _replay is not None else None
    with tempfile.TemporaryDirectory(prefix="cast-fields-", dir=scratch) as temp, Archive() as session:
        session.headers["User-Agent"]="CAst-Asteroid-Comet-Discovery/2.0 (+https://github.com/OgetayKayali/citizen-astronomy/issues)"
        session.archive_cache = store.ArchiveCache(output, storage)
        try:
            session.archive_cache.prune()
        except OSError:
            pass  # Optional cache may be busy or unavailable.
        used = 0

        def check_write(offset, pending):
            storage.check_write(temp, used + offset, pending)
            if usage is not None:
                usage["scratch"] = max(usage.get("scratch", 0), used + offset + pending)
                usage["download"] = usage.get("download", 0) + pending

        guard = check_write if storage else None
        if tess:
            from photometry_app.core import tess_pipeline
            from photometry_app.core.research_cpu import frame_workers
            with requests.Session() as s3_session:
                s3_session.headers["User-Agent"] = session.headers["User-Agent"]
                s3_session.archive_cache = session.archive_cache
                s3_session.retry_seconds = store.retry_seconds
                if binary:
                    from photometry_app.core import eb_pipeline
                    result = eb_pipeline.analyse_eb_tile(
                        batch, destination / "candidates", session=s3_session, before_write=guard,
                        checkpoint=checkpoint, frame_workers=frame_workers if checkpoint else None,
                        period_search="vetted",
                    )
                    # Keep light curves in the desktop cleanup protocol's candidate directory.
                    for hit in result["candidates"]:
                        hit["evidence"] = "candidates/" + hit["evidence"]
                elif tess_fup:
                    result = tess_pipeline.analyse_tess_followup(
                        batch, destination, session=s3_session, before_write=guard,
                        checkpoint=checkpoint, frame_workers=frame_workers if checkpoint else None,
                    )
                else:
                    result = tess_pipeline.analyse_tess_tile(
                        batch, destination, session=s3_session, before_write=guard,
                        checkpoint=checkpoint, frame_workers=frame_workers if checkpoint else None,
                    )
            hashes["tile"] = result["tile_sha256"]
            if storage:
                storage.check_free(output)
        else:
            total = len(batch["frames"])
            download_options = {}
            if solar:
                from photometry_app.core import solar_instruments as inst
                spec = inst.INSTRUMENTS[batch["instrument"]]
                shapes = set()

                def check_shape(raw_shape):
                    _, shape = inst.frame_geometry(raw_shape, spec)
                    shapes.add(shape)
                    if len(shapes) > 1:
                        raise inst.MixedSolarDimensions(f"Mixed frame dimensions in solar batch: {sorted(shapes)}")

                download_options["on_shape"] = check_shape
            if checkpoint:
                def retry_image(attempt, attempts):
                    checkpoint(f"Downloading image {i+1} of {total} (attempt {attempt}/{attempts})", 4 + 44*i//total)

                download_options["on_retry"] = retry_image
            for i, frame in enumerate(batch["frames"]):
                if checkpoint:
                    checkpoint(f"Downloading image {i+1} of {total}", 4 + 44*i//total)
                url = frame["url"]
                path = Path(temp) / (f"frame_{i}.fits" if (recovery or nea or solar) else url.rsplit("/",1)[1])
                print("Fetching",path.name,flush=True)
                if recovery and batch["observer"]=="W84":
                    hashes[path.name]=decam_cutout(session,frame,path,before_write=guard)
                else:
                    hashes[path.name] = store.download(url, path, session, before_write=guard, **download_options)
                if _replay is not None and hashes[path.name] != _replay[0][i]:
                    raise ValueError(f"Archive frame {i + 1} has changed since submission")
                used += path.stat().st_size
                paths.append(path)
            if storage:
                storage.check_free(output)
            if solar:
                from photometry_app.core import solar_survey
                hash_list = [hashes[p.name] for p in paths]
                pv_dir = destination / "preview"
                if solar_fup:
                    result = solar_survey.analyse_solar_followup(
                        batch, paths, hash_list, checkpoint=checkpoint,
                        preview_dir=pv_dir, on_preview=on_preview,
                    )
                else:
                    result = solar_survey.analyse_solar_batch(
                        batch, paths, hash_list, backend="auto", gpu_pace=gpu_pace,
                        checkpoint=checkpoint, preview_dir=pv_dir, on_preview=on_preview,
                    )
            elif nea:
                from photometry_app.core import nea_pipeline
                from photometry_app.core.research_cpu import frame_workers
                if nea_fup:
                    result = nea_pipeline.analyse_nea_followup(
                        batch, paths, destination, checkpoint=checkpoint, catalog_source=source,
                        frame_workers=frame_workers if checkpoint else None,
                    )
                else:
                    from photometry_app.core.research_gpu import probe_gpu
                    gpu_info = probe_gpu(self_test=False)
                    if not gpu_info.available:
                        raise RuntimeError("GpuUnavailable")
                    result = nea_pipeline.analyse_nea(
                        batch, paths, destination, backend="cuda", checkpoint=checkpoint,
                        frame_workers=frame_workers if checkpoint else None,
                        gpu_pace=gpu_pace, gpu_arch=gpu_info.arch, catalog_source=source,
                    )
            elif recovery:
                from photometry_app.core import research_recovery as follow
                if checkpoint:
                    checkpoint("Checking motion in independent exposure sets",55)
                result=follow.analyse(batch, paths, destination, catalog_source=source)
            else:
                # TESS requires no asteroid detection or Photutils extensions.
                from photometry_app.core import research_ztf as search
                from photometry_app.core.research_cpu import frame_workers
                result = search.analyse(batch,destination,paths,benchmark=False,threshold=3.5,limit=3400,
                                        checkpoint=checkpoint, frame_workers=frame_workers if checkpoint else None,
                                        catalog_source=source)
    if checkpoint:
        checkpoint("Saving local evidence", 96)
    store.write_json(evidence,
                     dict(engine=resolved_engine, manifest=unit, sha256=hashes, result=result), storage=storage)
    if checkpoint and tess and not binary:
        checkpoint("Preparing TESS report", 97)
    report = (build_solar_report(result, assignment, followup=solar_fup) if solar else
              eb_report(result, unit, assignment) if binary else
              tess_report(result, followup=tess_fup) if tess else
              nea_report(result, list(hashes.values()), followup=nea_fup) if nea else
              recovery_report(result,list(hashes.values())) if recovery else
              scientific_report(result, list(hashes.values())) if science
              else validate_report(summary(result),len(paths)))
    cache = dict(fingerprint=fingerprint, report=report)
    if record_replay:
        from photometry_app.app_metadata import APP_VERSION
        try:
            replay = codec.make_replay(resolved_engine, assignment, unit, screening, APP_VERSION)
            enriched = dict(report, replay=replay)
            validate_any_report(enriched, expected_n, engine=resolved_engine, science=True,
                                unit=unit, assignment=assignment)
            # Bind cleanup to the files that actually produced this report.
            files = [evidence]
            if screening is not None:
                files.append(destination / ("skybot_nea.json.gz" if nea else "skybot.json.gz"))
            cache["local_hashes"] = {f.name: store.digest(f) for f in files}
            cache["report"] = report = enriched
        except (ValueError, KeyError, TypeError, OverflowError, OSError):
            # Never truncate a dense catalog or lose an otherwise valid submission.
            # Plain reports cannot authorize cleanup.
            print("Keeping local evidence because the full replay could not be attached.")
    store.write_json(saved, cache, storage=storage)
    if incomplete:
        try:
            incomplete.unlink()
        except OSError:
            pass  # The parent retries cleanup and keeps committed evidence.
    return report
