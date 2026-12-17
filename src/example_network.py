from pathlib import Path

from osm_extract import BoundingBox
from station_graph import StationGraph, build_station_graph_from_pbf


SWISS_EXAMPLE_PBF = Path(
    r"C:\Users\sean\Desktop\flock_labs_data\BioX_data\study_area.osm.pbf"
)
SWISS_EXAMPLE_OSMIUM = Path(
    r"C:\Users\sean\miniforge3\envs\osmium\Library\bin\osmium.exe"
)
SWISS_EXAMPLE_BBOX = BoundingBox(8.1886, 47.4019, 8.4214, 47.5094)


def build_swiss_example_graph(
    source_pbf: str | Path | None = None,
    osmium: str | Path | None = None,
    coords: tuple[float, float, float, float] | None = None) -> StationGraph:
    pbf_path = Path(source_pbf).expanduser().resolve() if source_pbf is not None else SWISS_EXAMPLE_PBF
    osmium_path = Path(osmium).expanduser().resolve() if osmium is not None else SWISS_EXAMPLE_OSMIUM
    bbox = BoundingBox(coords[0], coords[1], coords[2], coords[3]) if coords is not None else SWISS_EXAMPLE_BBOX
    return build_station_graph_from_pbf(
        pbf_path,
        bbox,
        osmium=osmium_path,
    )
