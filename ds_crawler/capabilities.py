"""What this ds-crawler installation can do: ``indexing_capability_report`` 1.0.

ds-crawler registers :func:`indexing_capability_report` in the suite's
``euler.capabilities`` entry-point group, so ``euler-suite report`` (and
euler-view, per cluster environment) can see which versions of ds-crawler's
documents this installation writes and reads, which dataset-head addons it
owns and validates, and which file-discovery handlers it has. ``ds-crawler
capabilities`` prints the same report.
"""

from __future__ import annotations

import importlib.metadata
from typing import Any

from ._dataset_contract import (
    DATASET_CONTRACT_VERSION,
    DATASET_HEAD_KIND,
    get_registered_addon_validators,
)
from .contracts import (
    EULER_LAYOUT_ADDON,
    METADATA_DIR,
    OWNED_ADDONS,
    OWNED_CONTRACTS,
)
from .handlers import HANDLERS, GenericHandler, ZipHandler
from .layout import _validate_registered_layout_addon
from .zip_utils import DATASET_HEAD_FILENAME

REPORT_KIND = "indexing_capability_report"
REPORT_VERSION = "1.0"
PACKAGE_NAME = "ds-crawler"


def _package_version() -> str | None:
    try:
        return importlib.metadata.version(PACKAGE_NAME)
    except importlib.metadata.PackageNotFoundError:
        return None


def _class_path(cls: type) -> str:
    return f"{cls.__module__}:{cls.__qualname__}"


def _handlers() -> list[dict[str, Any]]:
    handlers = [
        {
            "name": "generic",
            "class": _class_path(GenericHandler),
            "selected_when": "the dataset path is a directory (default)",
        },
        {
            "name": "zip",
            "class": _class_path(ZipHandler),
            "selected_when": "the dataset path is a .zip archive",
        },
    ]
    for name in sorted(HANDLERS):
        handlers.append(
            {
                "name": name,
                "class": _class_path(HANDLERS[name]),
                "selected_when": f"the dataset is named {name!r}",
            }
        )
    return handlers


def _addons() -> list[dict[str, Any]]:
    registered = get_registered_addon_validators()
    addons = []
    for addon in OWNED_ADDONS:
        entry = dict(addon)
        validator = registered.get(str(addon["name"]))
        if addon["name"] == EULER_LAYOUT_ADDON:
            entry["validator"] = (
                "ds-crawler"
                if validator is _validate_registered_layout_addon
                else ("other" if validator is not None else None)
            )
        addons.append(entry)
    return addons


def indexing_capability_report() -> dict[str, Any]:
    """The versioned documents ds-crawler owns, its addons and its handlers.

    ``contracts`` lists every document ds-crawler writes and reads, with the
    version it writes; ``file`` is relative to ``metadata_dir`` (or to
    ``metadata_dir/<scope>/`` when ``scoped``). ``uses`` lists the contracts
    ds-crawler consumes from other packages. ``addon_validators`` is every
    dataset-head addon whose payload this process checks.
    """
    return {
        "contract": {"kind": REPORT_KIND, "version": REPORT_VERSION},
        "package": {"name": PACKAGE_NAME, "version": _package_version()},
        "metadata_dir": METADATA_DIR,
        "contracts": [dict(contract) for contract in OWNED_CONTRACTS],
        "addons": _addons(),
        "uses": [
            {
                "kind": DATASET_HEAD_KIND,
                "version": DATASET_CONTRACT_VERSION,
                "owner": "euler-dataset-contract",
                "file": DATASET_HEAD_FILENAME,
                "scoped": True,
            }
        ],
        "addon_validators": sorted(get_registered_addon_validators()),
        "handlers": _handlers(),
    }


__all__ = [
    "PACKAGE_NAME",
    "REPORT_KIND",
    "REPORT_VERSION",
    "indexing_capability_report",
]
