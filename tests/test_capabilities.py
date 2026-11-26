"""indexing_capability_report: what ds-crawler tells the suite it can do."""

from __future__ import annotations

import importlib.metadata
import json
import sys
from pathlib import Path

import pytest

from ds_crawler import build_dataset_artifacts_from_files, indexing_capability_report
from ds_crawler.capabilities import REPORT_KIND, REPORT_VERSION
from ds_crawler.cli import main
from ds_crawler.handlers import HANDLERS, BaseHandler

from .current_helpers import create_files


def _contracts(report: dict) -> dict[str, dict]:
    return {entry["kind"]: entry for entry in report["contracts"]}


def test_report_is_versioned_and_json_serializable() -> None:
    report = indexing_capability_report()

    assert report["contract"] == {"kind": REPORT_KIND, "version": REPORT_VERSION}
    assert report["contract"] == {"kind": "indexing_capability_report", "version": "1.0"}
    assert report["package"]["name"] == "ds-crawler"
    assert report["package"]["version"] == importlib.metadata.version("ds-crawler")
    assert json.loads(json.dumps(report)) == report


def test_report_lists_every_owned_contract_with_its_version() -> None:
    contracts = _contracts(indexing_capability_report())

    assert {kind: entry["version"] for kind, entry in contracts.items()} == {
        "ds_crawler_config": "2.0",
        "dataset_index": "1.0",
        "dataset_split": "1.0",
        "metadata_scopes": "1.0",
    }
    assert contracts["metadata_scopes"]["scoped"] is False
    assert contracts["dataset_index"]["file"] == "index.json"


def test_report_versions_are_the_versions_ds_crawler_writes(tmp_path: Path) -> None:
    root = tmp_path / "rgb"
    root.mkdir()
    create_files(root, ["Scene01/0001.png"])
    bundle = build_dataset_artifacts_from_files(
        dataset={"name": "Demo RGB"},
        modality={"key": "rgb"},
        indexing={"id": {"regex": r"^[^/]+/(.+)\.png$"}},
        files=[root / "Scene01/0001.png"],
        base_path=root,
        metadata_scope="rgb",
    )
    contracts = _contracts(indexing_capability_report())
    written = {
        artifact["contract"]["kind"]: artifact["contract"]["version"]
        for artifact in bundle["artifacts"].values()
        if artifact["contract"]["kind"] in contracts
    }

    assert set(written) == {"ds_crawler_config", "dataset_index", "metadata_scopes"}
    for kind, version in written.items():
        assert contracts[kind]["version"] == version


def test_report_names_the_euler_layout_addon_and_its_validator() -> None:
    report = indexing_capability_report()

    assert report["addons"][0]["name"] == "euler_layout"
    assert report["addons"][0]["version"] == "1.0"
    assert report["addons"][0]["validator"] == "ds-crawler"
    assert {"euler_layout", "euler_loading"} <= set(report["addon_validators"])
    assert report["uses"][0]["kind"] == "dataset_head"


def test_report_lists_builtin_and_registered_handlers(monkeypatch) -> None:
    class LabHandler(BaseHandler):
        def get_files(self):
            return iter(())

    monkeypatch.setitem(HANDLERS, "lab_dataset", LabHandler)
    handlers = {entry["name"]: entry for entry in indexing_capability_report()["handlers"]}

    assert handlers["generic"]["class"] == "ds_crawler.handlers.generic:GenericHandler"
    assert handlers["zip"]["class"] == "ds_crawler.handlers.zip_handler:ZipHandler"
    assert handlers["lab_dataset"]["class"].endswith(":" + LabHandler.__qualname__)


def test_report_is_registered_as_the_ds_crawler_capability() -> None:
    eps = importlib.metadata.entry_points()
    group = (
        eps.select(group="euler.capabilities")
        if hasattr(eps, "select")
        else eps.get("euler.capabilities", ())
    )
    targets = {ep.name: ep.value for ep in group}
    assert targets["ds-crawler"] == "ds_crawler.capabilities:indexing_capability_report"


def test_suite_report_collects_the_capability() -> None:
    suite = pytest.importorskip("euler_dataset_contract.suite")
    capabilities, findings = suite.collect_capabilities(only=["ds-crawler"])

    assert capabilities["ds-crawler"]["status"] == "ok"
    assert capabilities["ds-crawler"]["report"]["contract"]["kind"] == REPORT_KIND
    assert not [f for f in findings if f["subject"] == "ds-crawler"]


def test_cli_prints_the_report(monkeypatch, capsys) -> None:
    monkeypatch.setattr(sys, "argv", ["ds-crawler", "capabilities"])
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["contract"]["kind"] == REPORT_KIND
