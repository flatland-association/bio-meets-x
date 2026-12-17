from pathlib import Path
from unittest.mock import Mock, call

import pytest

from src.osm_extract import BoundingBox, extract_osm_bbox, extract_osm_cases


def test_bounding_box_uses_west_south_east_north_order():
    box = BoundingBox(west=8.18, south=47.40, east=8.44, north=47.52)

    assert box.osmium_argument == "8.18,47.4,8.44,47.52"


@pytest.mark.parametrize(
    "values",
    [
        (8.4, 47.4, 8.2, 47.5),
        (8.2, 47.6, 8.4, 47.5),
        (-181, 47.4, 8.4, 47.5),
        (8.2, -91, 8.4, 47.5),
        (8.2, 47.4, 181, 47.5),
        (8.2, 47.4, 8.4, 91),
    ],
)
def test_bounding_box_rejects_invalid_coordinates(values):
    with pytest.raises(ValueError):
        BoundingBox(*values)


def test_extract_invokes_osmium_bbox_then_railway_tag_filter(tmp_path):
    source = tmp_path / "switzerland.osm.pbf"
    source.touch()
    output = tmp_path / "small_case.osm.pbf"
    runner = Mock()
    box = BoundingBox(8.18, 47.40, 8.44, 47.52)

    result = extract_osm_bbox(source, output, box, osmium="osmium.exe", runner=runner)

    assert result == output
    assert runner.call_args_list[0].args[0] == [
        "osmium.exe",
        "extract",
        "-b",
        "8.18,47.4,8.44,47.52",
        "--strategy=complete_ways",
        str(source),
        "-o",
        runner.call_args_list[0].args[0][-1],
    ]
    intermediate = Path(runner.call_args_list[0].args[0][-1])
    assert intermediate.suffix == ".pbf"
    runner.assert_has_calls(
        [
            call(
                [
                    "osmium.exe",
                    "extract",
                    "-b",
                    "8.18,47.4,8.44,47.52",
                    "--strategy=complete_ways",
                    str(source),
                    "-o",
                    str(intermediate),
                ],
                check=True,
            ),
            call(
                [
                    "osmium.exe",
                    "tags-filter",
                    str(intermediate),
                    "w/railway=rail",
                    "-o",
                    str(output),
                ],
                check=True,
            ),
        ]
    )
    assert runner.call_count == 2


def test_extract_rejects_missing_source_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="source PBF"):
        extract_osm_bbox(
            tmp_path / "missing.osm.pbf",
            tmp_path / "output.osm.pbf",
            BoundingBox(8.18, 47.40, 8.44, 47.52),
            runner=Mock(),
        )


def test_extract_rejects_same_input_and_output_path(tmp_path):
    source = tmp_path / "switzerland.osm.pbf"
    source.touch()

    with pytest.raises(ValueError, match="different"):
        extract_osm_bbox(
            source,
            source,
            BoundingBox(8.18, 47.40, 8.44, 47.52),
            runner=Mock(),
        )


def test_extract_named_cases_writes_one_output_per_box(tmp_path):
    source = tmp_path / "switzerland.osm.pbf"
    source.touch()
    runner = Mock()
    boxes = {
        "baden": BoundingBox(8.25, 47.44, 8.34, 47.50),
        "brugg": BoundingBox(8.18, 47.47, 8.25, 47.52),
    }

    results = extract_osm_cases(source, tmp_path / "cases", boxes, runner=runner)

    assert results == {
        "baden": tmp_path / "cases" / "baden.osm.pbf",
        "brugg": tmp_path / "cases" / "brugg.osm.pbf",
    }
    assert runner.call_count == 4


def test_batch_case_names_must_be_safe_file_stems(tmp_path):
    source = tmp_path / "switzerland.osm.pbf"
    source.touch()

    with pytest.raises(ValueError, match="case name"):
        extract_osm_cases(
            source,
            tmp_path,
            {"../outside": BoundingBox(8.25, 47.44, 8.34, 47.50)},
            runner=Mock(),
        )