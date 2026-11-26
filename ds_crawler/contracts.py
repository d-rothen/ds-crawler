"""The versioned documents ds-crawler owns, defined once.

ds-crawler writes and reads these files under a dataset's ``.ds_crawler/``
metadata directory (or ``.ds_crawler/<scope>/`` for a metadata scope). Every
module that stamps or checks a ``contract: {kind, version}`` envelope takes the
kind and version from here, and :func:`ds_crawler.capabilities.indexing_capability_report`
publishes the same table, so what ds-crawler writes and what it says it writes
cannot drift apart.

This module has no imports, so any module can depend on it.
"""

from __future__ import annotations

METADATA_DIR = ".ds_crawler"

CRAWLER_CONFIG_KIND = "ds_crawler_config"
CRAWLER_CONFIG_VERSION = "2.0"
CRAWLER_CONFIG_FILENAME = "ds-crawler.json"

DATASET_INDEX_KIND = "dataset_index"
DATASET_INDEX_VERSION = "1.0"
DATASET_INDEX_FILENAME = "index.json"

DATASET_SPLIT_KIND = "dataset_split"
DATASET_SPLIT_VERSION = "1.0"
DATASET_SPLIT_FILENAME = "split_<name>.json"

METADATA_SCOPES_KIND = "metadata_scopes"
METADATA_SCOPES_VERSION = "1.0"
METADATA_SCOPES_FILENAME = "scopes.json"

EULER_LAYOUT_ADDON = "euler_layout"
EULER_LAYOUT_VERSION = "1.0"

#: ``{kind, version, file, scoped, description}`` of every document ds-crawler
#: owns. ``file`` is relative to the metadata directory; ``scoped`` says whether
#: the document lives in ``.ds_crawler/<scope>/`` when a metadata scope is used.
OWNED_CONTRACTS: tuple[dict[str, object], ...] = (
    {
        "kind": CRAWLER_CONFIG_KIND,
        "version": CRAWLER_CONFIG_VERSION,
        "file": CRAWLER_CONFIG_FILENAME,
        "scoped": True,
        "description": "How a dataset's files are indexed: id/path/hierarchy "
        "regexes, path filters, file extensions.",
    },
    {
        "kind": DATASET_INDEX_KIND,
        "version": DATASET_INDEX_VERSION,
        "file": DATASET_INDEX_FILENAME,
        "scoped": True,
        "description": "The indexed files of one modality, as a hierarchy of "
        "file ids.",
    },
    {
        "kind": DATASET_SPLIT_KIND,
        "version": DATASET_SPLIT_VERSION,
        "file": DATASET_SPLIT_FILENAME,
        "scoped": True,
        "description": "A named subset of a dataset's indexed file ids.",
    },
    {
        "kind": METADATA_SCOPES_KIND,
        "version": METADATA_SCOPES_VERSION,
        "file": METADATA_SCOPES_FILENAME,
        "scoped": False,
        "description": "The metadata scopes (one per modality) a dataset "
        "directory offers.",
    },
)

#: ``{name, version, description}`` of every dataset-head addon ds-crawler owns.
OWNED_ADDONS: tuple[dict[str, object], ...] = (
    {
        "name": EULER_LAYOUT_ADDON,
        "version": EULER_LAYOUT_VERSION,
        "description": "How a modality's files relate to the logical sample "
        "axis and an optional variant/augmentation axis.",
    },
)

__all__ = [
    "CRAWLER_CONFIG_FILENAME",
    "CRAWLER_CONFIG_KIND",
    "CRAWLER_CONFIG_VERSION",
    "DATASET_INDEX_FILENAME",
    "DATASET_INDEX_KIND",
    "DATASET_INDEX_VERSION",
    "DATASET_SPLIT_FILENAME",
    "DATASET_SPLIT_KIND",
    "DATASET_SPLIT_VERSION",
    "EULER_LAYOUT_ADDON",
    "EULER_LAYOUT_VERSION",
    "METADATA_DIR",
    "METADATA_SCOPES_FILENAME",
    "METADATA_SCOPES_KIND",
    "METADATA_SCOPES_VERSION",
    "OWNED_ADDONS",
    "OWNED_CONTRACTS",
]
