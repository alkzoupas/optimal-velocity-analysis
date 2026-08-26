"""OSM fetch utilities for Sonoma Raceway centerline."""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from .geometry import (
    GeoPoint,
    is_closed,
    way_length,
    remove_duplicate_neighbors,
    distance_xy,
    project,
    projection_origin,
)
from .optimizer import write_geo_csv


SONOMA_BBOX = (38.145, -122.475, 38.175, -122.435)
OVERPASS_ENDPOINTS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.openstreetmap.ru/api/interpreter",
)


def overpass_query() -> str:
    south, west, north, east = SONOMA_BBOX
    return f"""[out:json][timeout:25];
(
  way["highway"="raceway"]({south},{west},{north},{east});
);
out body geom;"""


def fetch_overpass_json() -> dict:
    payload = urllib.parse.urlencode({"data": overpass_query()}).encode()
    errors = []
    for endpoint in OVERPASS_ENDPOINTS:
        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={"User-Agent": "optimal-velocity-sonoma/0.1"},
        )
        try:
            with urllib.request.urlopen(req, timeout=40) as r:
                return json.load(r)
        except Exception as exc:  # pragma: no cover - network fallback
            errors.append(f"{endpoint}: {exc}")
            time.sleep(0.5)
    raise RuntimeError("Overpass fetch failed:\n" + "\n".join(errors))


def fetch_osm_map_json() -> dict:
    south, west, north, east = SONOMA_BBOX
    url = f"https://api.openstreetmap.org/api/0.6/map?bbox={west},{south},{east},{north}"
    req = urllib.request.Request(url, headers={"User-Agent": "optimal-velocity-sonoma/0.1"})
    with urllib.request.urlopen(req, timeout=40) as r:
        root = ET.fromstring(r.read())
    nodes: dict[str, GeoPoint] = {}
    for node in root.findall("node"):
        nodes[node.attrib["id"]] = GeoPoint(float(node.attrib["lat"]), float(node.attrib["lon"]))
    elements = []
    for way in root.findall("way"):
        tags = {tag.attrib["k"]: tag.attrib["v"] for tag in way.findall("tag")}
        if tags.get("highway") != "raceway":
            continue
        geometry = []
        for nd in way.findall("nd"):
            point = nodes.get(nd.attrib["ref"])
            if point:
                geometry.append({"lat": point.lat, "lon": point.lon})
        elements.append({"type": "way", "id": int(way.attrib["id"]), "tags": tags, "geometry": geometry})
    return {"elements": elements, "source": url}


def should_use_way(element: dict) -> bool:
    tags = element.get("tags", {})
    name = tags.get("name", "")
    if "Dragstrip" in name or "Pit" in name or "hairpin" in name.lower():
        return False
    geom = element.get("geometry") or []
    points = [GeoPoint(p["lat"], p["lon"]) for p in geom]
    if len(points) < 2:
        return False
    centroid_lat = sum(p.lat for p in points) / len(points)
    centroid_lon = sum(p.lon for p in points) / len(points)
    # The bbox also captures the southern karting course. It is mapped as
    # highway=raceway but sits apart from the main road course.
    if not name and centroid_lat < 38.157 and centroid_lon > -122.454:
        return False
    # OSM includes the karting course as small closed loops south of the main course.
    if is_closed(points) and way_length(points) < 1400:
        return False
    return True


def assemble_way_chain(ways: list[list[GeoPoint]]) -> list[GeoPoint]:
    if not ways:
        raise ValueError("no raceway ways survived filtering")
    unused = [remove_duplicate_neighbors(w) for w in ways]
    start_index = max(range(len(unused)), key=lambda i: way_length(unused[i]))
    chain = unused.pop(start_index)
    origin = projection_origin([p for w in unused for p in w] + chain)

    def endpoint_distance(a: GeoPoint, b: GeoPoint) -> float:
        return distance_xy(project(a, origin), project(b, origin))

    while unused:
        if endpoint_distance(chain[0], chain[-1]) < 8.0 and way_length(chain) > 3500:
            break
        candidates = []
        for idx, way in enumerate(unused):
            candidates.extend(
                [
                    (endpoint_distance(chain[-1], way[0]), idx, False, "append"),
                    (endpoint_distance(chain[-1], way[-1]), idx, True, "append"),
                    (endpoint_distance(chain[0], way[-1]), idx, False, "prepend"),
                    (endpoint_distance(chain[0], way[0]), idx, True, "prepend"),
                ]
            )
        gap, idx, reverse, mode = min(candidates, key=lambda c: c[0])
        way = unused.pop(idx)
        if reverse:
            way = list(reversed(way))
        if gap > 85:
            continue
        if mode == "append":
            chain.extend(way[1:] if endpoint_distance(chain[-1], way[0]) < 2 else way)
        else:
            chain = (way[:-1] if endpoint_distance(chain[0], way[-1]) < 2 else way) + chain

    if not is_closed(chain):
        chain.append(chain[0])
    return remove_duplicate_neighbors(chain)


def fetch_sonoma(output: Path, raw_output: Path | None) -> None:
    try:
        data = fetch_osm_map_json()
    except Exception:
        data = fetch_overpass_json()
    if raw_output:
        raw_output.parent.mkdir(parents=True, exist_ok=True)
        raw_output.write_text(json.dumps(data, indent=2))
    ways = []
    for element in data.get("elements", []):
        if element.get("type") == "way" and should_use_way(element):
            ways.append([GeoPoint(p["lat"], p["lon"]) for p in element["geometry"]])
    chain = assemble_way_chain(ways)
    write_geo_csv(output, chain)
    print(f"wrote {len(chain)} Sonoma track points to {output}")
