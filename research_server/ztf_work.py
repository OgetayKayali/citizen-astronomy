"""Shared instruction format. Rebuild public archive URLs from validated IDs."""
import json
import re
from datetime import datetime

ENGINE = "cast-ztf-deep-v1"
RECOVERY = "cast-recovery-v1"
PRODUCTS = "https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci/"
BATCH = re.compile(r"ztf_([0-9]{8})_([0-9]{6})_(z[gri])_(c(?:0[1-9]|1[0-6]))_(q[1-4])")


def number(x, low, high):
    if type(x) not in (int, float) or not low <= x <= high:
        raise ValueError("Invalid numeric field")
    return x


def expand(unit):
    if isinstance(unit,dict) and "station" in unit:
        return expand_recovery(unit)
    if not isinstance(unit, dict) or set(unit) != {"id", "ra", "dec", "frames"}:
        raise ValueError("Invalid ZTF batch")
    match = BATCH.fullmatch(str(unit["id"]))
    frames = unit["frames"]
    if not match or not isinstance(frames, list) or not 4 <= len(frames) <= 24:
        raise ValueError("Expected a ZTF field with 4 to 24 frames")
    day, field, band, ccd, quad = match.groups()
    date = datetime.strptime(day, "%Y%m%d")
    jd = date.toordinal() + 1721424.5
    result = dict(id=unit["id"], observer="I41", ra=number(unit["ra"], 0, 360),
                  dec=number(unit["dec"], -90, 90), frames=[])
    last = 0
    for frame in frames:
        if not isinstance(frame, list) or len(frame) != 4:
            raise ValueError("Invalid frame")
        stamp, obs, exposure, seeing = frame
        if not isinstance(stamp, str) or not re.fullmatch(day + r"[0-9]{6}", stamp):
            raise ValueError("Frame date does not match batch")
        fraction = stamp[8:]
        filename = f"ztf_{stamp}_{field}_{band}_{ccd}_o_{quad}_sciimg.fits"
        url = f"{PRODUCTS}{day[:4]}/{day[4:]}/{fraction}/{filename}"
        number(obs, jd, jd+1)
        if obs <= last or abs(obs-jd-int(fraction)/1e6) > .002 or (
                result["frames"] and stamp <= result["frames"][-1]["filefracday"]):
            raise ValueError("Invalid ZTF time or frame order")
        last = obs
        result["frames"].append(dict(filefracday=stamp, obsjd=obs, exptime=number(exposure, 1, 600),
                                     seeing=number(seeing, .1, 20), url=url))
    return result


def compact(batch):
    frames = batch["frames"]
    unit = dict(id=batch["id"], ra=batch["ra"], dec=batch["dec"],
                frames=[[f[k] for k in ("filefracday", "obsjd", "exptime", "seeing")] for f in frames])
    actual = expand(unit)
    if batch["observer"] != "I41" or any(a["url"] != b["url"] for a,b in zip(frames,actual["frames"])):
        raise ValueError("Expected original ZTF IRSA science image URLs")
    return unit


def expand_recovery(unit):
    """Reconstruct fixed archive URLs. A lease never supplies a URL or filename."""
    if set(unit)!={"id","station","frames"} or not isinstance(unit["id"],str):
        raise ValueError("Invalid recovery unit")
    station,frames=unit["station"],unit["frames"]
    m=re.fullmatch(r"recover_(I41|W84)_([0-9]{8})_[0-9a-f]{32}",unit["id"])
    if not m or m[1]!=station or not isinstance(frames,list) or not 6<=len(frames)<=(8 if station=="W84" else 12):
        raise ValueError("Invalid recovery batch")
    jd=datetime.strptime(m[2],"%Y%m%d").toordinal()+1721424.5
    seen=set()
    rows=[]
    for f in frames:
        if not isinstance(f,list) or len(f)!=7 or not isinstance(f[0],str):
            raise ValueError("Invalid exposure")
        key,obs,exp,seeing,ra,dec,radius=f
        number(obs,jd,jd+1)
        number(exp,1,600)
        number(seeing,.1,5)
        number(ra,0,360)
        number(dec,-90,90)
        number(radius,0,115)
        if key in seen or (rows and obs<=rows[-1]["obsjd"]):
            raise ValueError("Duplicate or unordered exposure")
        seen.add(key)
        if station=="I41":
            z=re.fullmatch(r"([0-9]{14})_([0-9]{6})_(z[gri])_(c(?:0[1-9]|1[0-6]))_(q[1-4])",key)
            if not z or not z[1].startswith(m[2]) or abs(obs-jd-int(z[1][8:])/1e6)>.002:
                raise ValueError("Invalid IRSA exposure")
            stamp,field,band,ccd,quad=z.groups()
            url=(f"{PRODUCTS}{stamp[:4]}/{stamp[4:8]}/{stamp[8:]}/ztf_{stamp}_{field}_{band}_{ccd}_o_{quad}_sciimg.fits"
                 f"?center={ra:.8f},{dec:.8f}deg&size=6arcmin")
        else:
            if not re.fullmatch("[0-9a-f]{32}",key):
                raise ValueError("Invalid DECam exposure")
            url=f"https://astroarchive.noirlab.edu/api/retrieve/{key}/"
        rows.append(dict(url=url,obsjd=obs,exptime=exp,seeing=seeing,
                         prediction=dict(ra=ra,dec=dec,radius_arcsec=radius)))
    p=rows[len(rows)//2]["prediction"]
    return dict(id=unit["id"],observer=station,ra=p["ra"],dec=p["dec"],frames=rows)


def validate_report(data, frame_count, *, science=False, recovery=False):
    keys = {"tracks","unmatched","coverage","shuffled","sample"}
    if science:
        keys.add("science")
    if recovery:
        keys.add("split")
    if not isinstance(data, dict) or set(data) != keys:
        raise ValueError("Invalid report fields")
    for key in ("tracks", "unmatched", "coverage", "shuffled"):
        if type(data[key]) is not int or not 0 <= data[key] <= 1_000_000:
            raise ValueError("Invalid count")
    if data["unmatched"] > data["tracks"] or data["coverage"] > frame_count:
        raise ValueError("Inconsistent counts")
    sample = data["sample"]
    if not isinstance(sample, list) or len(sample) != min(10, data["unmatched"]):
        raise ValueError("Missing candidate sample")
    for point in sample:
        if not isinstance(point, list) or len(point) != 4:
            raise ValueError("Invalid candidate")
        for value, bounds in zip(point, [(0,360),(-90,90),(0,10000),(0,1000)]):
            number(value,*bounds)
    if science:
        validate_science(data, frame_count)
    if recovery:
        split=data["split"]
        if not isinstance(split,list) or len(split)!=5:
            raise ValueError("Missing recovery evidence")
        for value in split[:2]:
            number(value,-115,115)
        for value in split[2:4]:
            number(value,-1e6,1e6)
        if type(split[4]) is not int or not 0<=split[4]<=frame_count//2:
            raise ValueError("Invalid recovery support")
    return data


def validate_science(report, frame_count):
    payload = report["science"]
    if (not isinstance(payload, dict) or set(payload) != {"version", "hashes", "tracks"}
            or type(payload["version"]) is not int or payload["version"] != 1):
        raise ValueError("Unsupported scientific result")
    hashes, tracks = payload["hashes"], payload["tracks"]
    if (not isinstance(hashes, list) or len(hashes) != frame_count
            or not all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in hashes)
            or len(set(hashes)) != frame_count):
        raise ValueError("Invalid image fingerprints")
    if not isinstance(tracks, list) or len(tracks) != report["tracks"] or len(tracks) > 512:
        raise ValueError("Invalid tracklet count")
    ids, unmatched = set(), []
    for track in tracks:
        if not isinstance(track, dict) or set(track) != {"id","status","name","speed","rms","points"}:
            raise ValueError("Invalid tracklet")
        key, status, name = track["id"], track["status"], track["name"]
        if not isinstance(key, str) or not re.fullmatch(r"deep-[0-9]{3,6}", key) or key in ids:
            raise ValueError("Invalid track ID")
        ids.add(key)
        if status not in ("unmatched","known","ambiguous","unverified"):
            raise ValueError("Invalid screening status")
        if not isinstance(name, str) or not name.isprintable() or len(name)>128 or bool(name) != (status=="known"):
            raise ValueError("Invalid catalog designation")
        number(track["speed"], 0, 10000)
        number(track["rms"], 0, 1000)
        points = track["points"]
        if not isinstance(points, list) or not 3 <= len(points) <= frame_count:
            raise ValueError("Invalid observation count")
        previous = -1
        for point in points:
            if (not isinstance(point, list) or len(point)!=6 or type(point[0]) is not int
                    or not previous < point[0] < frame_count):
                raise ValueError("Invalid exposure index")
            previous = point[0]
            for value, limits in zip(point[1:], ((0,360),(-90,90),(0,10000),(0,10000),(-1e9,1e9))):
                number(value, *limits)
        if status == "unmatched":
            unmatched.append([*points[0][1:3], track["speed"], track["rms"]])
    if len(unmatched) != report["unmatched"] or unmatched[:10] != report["sample"]:
        raise ValueError("Summary does not match observations")
    if len(json.dumps(report, allow_nan=False)) > 990000:
        raise ValueError("Scientific payload too large")
