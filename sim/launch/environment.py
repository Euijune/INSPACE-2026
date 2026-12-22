"""Resolve a route manifest to its Gazebo environment, check the world file and write the run-local world.

Environment layout (schema 2, under ``$REGAIN_DATA/environments/<name>``)::

    environment_assets/manifest.json       environment_id, origin, route_ids, ...
    environment_assets/<id>.map.json       map texture manifest
    environment_assets/model/              Gazebo model of the terrain (model://<id>)
    routes/<route_id>/route.json           launch_enu_m, route_start_enu_m, waypoints_enu_m, ...

The world file is ``sim/px4/worlds/<environment_id>.sdf``; its geographic origin
must equal the manifest origin.
"""
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

SAFE_ID = re.compile(r"^[A-Za-z0-9_]+$")
TAKEOFF_PAD_MODEL = "takeoff_pad"


class EnvironmentResolutionError(ValueError):
    """Raised when a route cannot be mapped to one coherent environment."""


@dataclass(frozen=True)
class EnvironmentResolution:
    schema_version: int
    environment_id: str
    dataset: str
    environment_root: str
    environment_manifest: str
    route_manifest: str
    route_id: str
    map_manifest: str
    model_dir: str
    canonical_world_sdf: str
    origin: tuple
    launch_enu_m: tuple
    spawn_enu_m: tuple
    initial_yaw_enu_deg: float

    @property
    def initial_yaw_enu_rad(self):
        return math.radians(self.initial_yaw_enu_deg)

    def to_dict(self):
        payload = asdict(self)
        for key in ("origin", "launch_enu_m", "spawn_enu_m"):
            payload[key] = list(payload[key])
        payload["initial_yaw_enu_rad"] = self.initial_yaw_enu_rad
        payload["legacy"] = False
        return payload


def _read_json(path, label):
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise EnvironmentResolutionError(f"cannot read {label} {path}: {error}") from error
    if not isinstance(payload, dict):
        raise EnvironmentResolutionError(f"{label} must contain a JSON object: {path}")
    return payload


def _finite(values, length, label):
    if isinstance(values, (str, bytes)) or values is None or len(values) != length:
        raise EnvironmentResolutionError(f"{label} must contain {length} values")
    try:
        converted = tuple(float(value) for value in values)
    except (TypeError, ValueError) as error:
        raise EnvironmentResolutionError(f"{label} must be numeric") from error
    if not all(math.isfinite(value) for value in converted):
        raise EnvironmentResolutionError(f"{label} must be finite")
    return converted


def _environment_root(route):
    for parent in route.parents:
        if parent.name == "routes":
            return parent.parent
    raise EnvironmentResolutionError(f"route must be stored below an environment routes directory: {route}")


def resolve_environment(route_path, world_root, *, registered=True):
    """Resolution of one route. ``registered=False`` accepts a route missing from the manifest's route_ids."""
    route = Path(route_path).resolve()
    if not route.is_file():
        raise EnvironmentResolutionError(f"route is missing: {route}")
    route_payload = _read_json(route, "route manifest")
    environment_root = _environment_root(route)
    manifest_path = environment_root / "environment_assets/manifest.json"
    manifest = _read_json(manifest_path, "environment manifest")
    if manifest.get("schema_version") != 2:
        raise EnvironmentResolutionError(f"environment manifest schema_version must be 2: {manifest_path}")
    environment_id = manifest.get("environment_id")
    if not isinstance(environment_id, str) or not SAFE_ID.fullmatch(environment_id):
        raise EnvironmentResolutionError("environment_id must contain only ASCII letters, digits, and underscores")
    route_id = route_payload.get("route_id", route.parent.name)
    if not isinstance(route_id, str) or not route_id:
        raise EnvironmentResolutionError("route_id must be a non-empty string")
    if registered and route_id not in (manifest.get("route_ids") or []):
        raise EnvironmentResolutionError(f"route {route_id!r} is not registered by {manifest_path}")
    if route_payload.get("world") not in (None, environment_id):
        raise EnvironmentResolutionError(f"route world does not match environment {environment_id!r}")

    assets = environment_root / "environment_assets"
    map_manifest = assets / f"{environment_id}.map.json"
    model_dir = assets / "model"
    for path, label in ((map_manifest, "map manifest"), (model_dir / "model.sdf", "environment model SDF"),
                        (model_dir / "model.config", "environment model config")):
        if not path.is_file():
            raise EnvironmentResolutionError(f"{label} is missing: {path}")
    model_name = ET.parse(model_dir / "model.config").findtext("./name")
    if model_name != environment_id:
        raise EnvironmentResolutionError(f"model name {model_name!r} does not match environment {environment_id!r}")

    launch_east, launch_north = _finite(route_payload.get("launch_enu_m"), 2, "launch_enu_m")
    launch_up = _finite((route_payload.get("launch_up_m", 0.0),), 1, "launch_up_m")[0]
    clearance = _finite((route_payload.get("spawn_pad_clearance_m", manifest.get("spawn_pad_clearance_m", 0.0)),),
                        1, "spawn_pad_clearance_m")[0]
    route_east, route_north = _finite(route_payload.get("route_start_enu_m"), 2, "route_start_enu_m")
    explicit_yaw = route_payload.get("initial_yaw_enu_deg")
    if explicit_yaw is None:
        yaw_deg = math.degrees(math.atan2(route_north - launch_north, route_east - launch_east))
    else:
        yaw_deg = _finite((explicit_yaw,), 1, "initial_yaw_enu_deg")[0]
    origin_raw = manifest.get("origin") or {}
    origin = _finite((origin_raw.get("latitude_deg"), origin_raw.get("longitude_deg"),
                      origin_raw.get("elevation_m")), 3, "origin")
    dataset = manifest.get("dataset")
    if not isinstance(dataset, str) or not dataset:
        dataset = environment_root.parents[1].name
    return EnvironmentResolution(
        schema_version=2, environment_id=environment_id, dataset=dataset,
        environment_root=str(environment_root), environment_manifest=str(manifest_path),
        route_manifest=str(route), route_id=route_id, map_manifest=str(map_manifest.resolve()),
        model_dir=str(model_dir.resolve()),
        canonical_world_sdf=str((Path(world_root) / f"{environment_id}.sdf").resolve()),
        origin=origin, launch_enu_m=(launch_east, launch_north, launch_up),
        spawn_enu_m=(launch_east, launch_north, launch_up + clearance), initial_yaw_enu_deg=yaw_deg)


def write_resolution(path, resolution):
    Path(path).write_text(json.dumps(resolution.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def validate_world(resolution):
    """The world must be named after the environment, include its model and share its geographic origin."""
    path = Path(resolution.canonical_world_sdf)
    try:
        world = ET.parse(path).getroot().find("./world")
    except (OSError, ET.ParseError) as error:
        raise EnvironmentResolutionError(f"cannot parse world {path}: {error}") from error
    if world is None or world.attrib.get("name") != resolution.environment_id:
        raise EnvironmentResolutionError(f"world name does not match {resolution.environment_id!r}: {path}")
    if f"model://{resolution.environment_id}" not in [item.text for item in world.findall("./include/uri")]:
        raise EnvironmentResolutionError(f"world must include model://{resolution.environment_id}: {path}")
    spherical = world.find("./spherical_coordinates")
    actual = tuple(float(spherical.findtext(tag)) for tag in ("latitude_deg", "longitude_deg", "elevation"))
    if any(abs(a - b) > 1e-9 for a, b in zip(actual, resolution.origin)):
        raise EnvironmentResolutionError(f"world geographic origin does not match the environment manifest: {path}")


def local_world(resolution, target, pad_info=None):
    """Copy the world to ``target``; with ``pad_info`` add a static 4 m launch box under the spawn point.

    The Korean terrain models have no flat launch platform, so the box top sits 4 cm below the spawn height and
    its bottom 20 cm below the launch ground.
    """
    xml = ET.parse(resolution.canonical_world_sdf)
    world = xml.getroot().find("world")
    if pad_info is not None:
        east, north, spawn = resolution.spawn_enu_m
        ground = resolution.launch_enu_m[2]
        top = spawn - 0.04
        if top <= ground:
            raise ValueError("launch clearance must accommodate the takeoff pad")
        bottom, size = ground - 0.20, 4.0
        thickness = top - bottom
        model = ET.SubElement(world, "model", name=TAKEOFF_PAD_MODEL)
        ET.SubElement(model, "static").text = "true"
        ET.SubElement(model, "pose").text = f"{east} {north} {top-thickness/2} 0 0 0"
        link = ET.SubElement(model, "link", name="platform")
        for element in ("collision", "visual"):
            item = ET.SubElement(link, element, name=element)
            box = ET.SubElement(ET.SubElement(item, "geometry"), "box")
            ET.SubElement(box, "size").text = f"{size} {size} {thickness}"
            if element == "visual":
                material = ET.SubElement(item, "material")
                ET.SubElement(material, "ambient").text = "0.14 0.17 0.22 1"
                ET.SubElement(material, "diffuse").text = "0.14 0.17 0.22 1"
        with Path(pad_info).open("x") as stream:
            json.dump(dict(model=TAKEOFF_PAD_MODEL, east_m=east, north_m=north, top_up_m=top, length_m=size,
                           width_m=size, thickness_m=thickness), stream, indent=2)
            stream.write("\n")
    xml.write(target, encoding="utf-8", xml_declaration=True)

