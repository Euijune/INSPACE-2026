"""Run-local copy of the S500 vehicle model whose navigation camera follows a camera profile.

The ``nav_camera`` sensor of ``sim/px4/models/s500_nav_aligned`` gets the
profile's horizontal FOV, image size and rate, a pinhole (gnomonical) lens with
fx = fy = width / (2 tan(hfov/2)), cx = width/2, cy = height/2 and zero
distortion. The repository model is not modified.
"""
import json
import math
from pathlib import Path
import re
import shutil
import xml.etree.ElementTree as ET

VEHICLE = "s500_nav_aligned"


def load_profile(config_path, name=None):
    config = json.loads(Path(config_path).read_text())
    name = name or config["default_profile"]
    if name not in config["profiles"]:
        raise ValueError(f"unknown camera profile {name}; known: {sorted(config['profiles'])}")
    return name, config["profiles"][name]


def patch_camera(sdf, hfov_rad, width, height, rate_hz=30.0):
    block = re.search(r'<sensor name="nav_camera" type="camera">.*?</sensor>', sdf, re.S)
    if block is None:
        raise ValueError("nav_camera sensor not found")
    text = block.group(0)
    for tag, value in (("horizontal_fov", repr(hfov_rad)), ("width", str(width)), ("height", str(height))):
        text, count = re.subn(rf"<{tag}>[^<]*</{tag}>", f"<{tag}>{value}</{tag}>", text)
        if count != 1:
            raise ValueError(f"nav_camera <{tag}> expected once, found {count}")
    sensor = ET.fromstring(text)
    sensor.find("update_rate").text = str(rate_hz)
    camera = sensor.find("camera")
    for tag in ("lens", "distortion"):
        old = camera.find(tag)
        if old is not None:
            camera.remove(old)
    lens = ET.SubElement(camera, "lens")
    ET.SubElement(lens, "type").text = "gnomonical"
    intrinsics = ET.SubElement(lens, "intrinsics")
    focal = width / (2 * math.tan(hfov_rad / 2))
    for tag, value in (("fx", focal), ("fy", focal), ("cx", width/2), ("cy", height/2), ("s", 0)):
        ET.SubElement(intrinsics, tag).text = str(value)
    distortion = ET.SubElement(camera, "distortion")
    for tag in ("k1", "k2", "k3", "p1", "p2"):
        ET.SubElement(distortion, tag).text = "0"
    ET.SubElement(distortion, "center").text = "0.5 0.5"
    return sdf[:block.start()] + ET.tostring(sensor, encoding="unicode") + sdf[block.end():]


def build_model_dir(models, output, profile_name, profile):
    """Write ``output/s500_nav_aligned`` and ``output/camera_profile.json``; return the camera record."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(Path(models) / VEHICLE, output / VEHICLE, symlinks=True)
    hfov = math.radians(profile["horizontal_fov_deg"])
    rate_hz = profile.get("rate_hz", 30.0)
    sdf_path = output / VEHICLE / "model.sdf"
    sdf_path.write_text(patch_camera(sdf_path.read_text(), hfov, profile["width"], profile["height"], rate_hz))
    fx = (profile["width"] / 2) / math.tan(hfov / 2)
    record = {"profile": profile_name, **profile, "horizontal_fov_rad": hfov, "rate_hz": rate_hz,
              "vertical_fov_deg": math.degrees(2*math.atan(profile["height"]/(2*fx))),
              "pinhole": {"fx": fx, "fy": fx, "cx": profile["width"] / 2, "cy": profile["height"] / 2},
              "patched_sdf": str(sdf_path)}
    (output / "camera_profile.json").write_text(json.dumps(record, indent=2) + "\n")
    return record
