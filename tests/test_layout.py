from __future__ import annotations

import pytest

from ds_crawler import (
    DatasetWriter,
    build_layout_addon,
    get_layout_addon,
    register_layout_addon_validator,
)
from ds_crawler.zip_utils import DATASET_HEAD_FILENAME, read_metadata_json


def test_build_layout_addon_validates_axes() -> None:
    addon = build_layout_addon(
        family="demo",
        sample_axis_name="file_id",
        sample_axis_location="hierarchy",
        variant_axis_name="fog_augmentation",
        variant_axis_location="file_id",
        derived_from={"source_modality": "rgb"},
    )

    assert addon == {
        "version": "1.0",
        "family": "demo",
        "sample_axis": {"name": "file_id", "location": "hierarchy"},
        "variant_axis": {"name": "fog_augmentation", "location": "file_id"},
        "derived_from": {"source_modality": "rgb"},
    }


def test_build_layout_addon_rejects_unknown_axis_location() -> None:
    with pytest.raises(ValueError, match="location"):
        build_layout_addon(
            sample_axis_name="file_id",
            sample_axis_location="directory",
        )


def test_dataset_writer_persists_euler_layout_addon(tmp_path) -> None:
    root = tmp_path / "aug_rgb"
    layout = build_layout_addon(
        sample_axis_name="file_id",
        sample_axis_location="hierarchy",
        variant_axis_name="fog_augmentation",
        variant_axis_location="file_id",
    )
    writer = DatasetWriter(
        root,
        name="Augmented RGB",
        type="rgb",
        meta={"range": [0, 255]},
        euler_layout=layout,
    )
    path = writer.get_path("/scene:Scene01/file_id:0001/mor_10m", "mor_10m.png")
    path.write_bytes(b"")
    writer.save_index()

    head = read_metadata_json(root, DATASET_HEAD_FILENAME)

    assert head is not None
    assert head["addons"]["euler_layout"] == layout
    assert get_layout_addon({"head": head}) == layout


def _head_with_layout(layout: dict) -> dict:
    return {
        "contract": {"kind": "dataset_head", "version": "1.0"},
        "dataset": {"id": "demo", "name": "Demo", "attributes": {}},
        "modality": {"key": "rgb", "meta": {"range": [0, 255]}},
        "addons": {"euler_layout": layout},
    }


def test_euler_layout_rules_are_registered_with_the_contract() -> None:
    # Importing ds_crawler registers them, so any head parsed in this process
    # is checked, not only heads ds-crawler's writer builds.
    from euler_dataset_contract import get_registered_addon_validators

    assert "euler_layout" in get_registered_addon_validators()
    assert register_layout_addon_validator() is False  # idempotent


def test_contract_head_parsing_applies_the_euler_layout_rules() -> None:
    from euler_dataset_contract import parse_dataset_head

    valid = build_layout_addon(sample_axis_name="file_id", sample_axis_location="file_id")
    parsed = parse_dataset_head(_head_with_layout(valid))
    assert parsed.get_addon("euler_layout") == valid

    invalid = {"version": "1.0", "sample_axis": {"name": "file_id", "location": "directory"}}
    with pytest.raises(ValueError, match=r"addons\.euler_layout\.sample_axis\.location"):
        parse_dataset_head(_head_with_layout(invalid))
