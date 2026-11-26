# ds-crawler

[![CI](https://github.com/d-rothen/ds-crawler/actions/workflows/ci.yml/badge.svg)](https://github.com/d-rothen/ds-crawler/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ds-crawler.svg)](https://pypi.org/project/ds-crawler/)
[![Python](https://img.shields.io/pypi/pyversions/ds-crawler.svg)](https://pypi.org/project/ds-crawler/)

Build stable, queryable metadata for datasets whose structure is encoded in
file paths.

`ds-crawler` scans directories or ZIP archives, extracts IDs, hierarchy, and
properties with regular expressions, and writes a small set of versioned JSON
artifacts. It also aligns modalities, creates reproducible splits, copies or
extracts subsets, and indexes generated outputs.

- Directory and `.zip` inputs use the same API.
- Regex capture groups define IDs, hierarchy, and file properties.
- Include/exclude filters keep irrelevant files out of the index.
- Named splits and metadata scopes are first-class artifacts.
- Dataset semantics live in the shared `euler-dataset-contract` format.

## Installation

```bash
pip install ds-crawler
```

Progress bars are optional:

```bash
pip install "ds-crawler[progress]"
```

Python 3.9 or newer is required.

## Quick start

Given this dataset:

```text
foggy_rgb/
├── .ds_crawler/
│   ├── dataset-head.json
│   └── ds-crawler.json
├── scene_01/
│   ├── 0001.png
│   └── 0002.png
└── scene_02/
    └── 0001.png
```

describe its semantic identity in `.ds_crawler/dataset-head.json`:

```json
{
  "contract": {"kind": "dataset_head", "version": "1.0"},
  "dataset": {"id": "foggy_rgb", "name": "Foggy RGB"},
  "modality": {
    "key": "rgb",
    "meta": {"range": [0, 255]}
  },
  "addons": {
    "euler_train": {
      "version": "1.0",
      "used_as": "input",
      "slot": "dehaze.input.rgb"
    }
  }
}
```

Then describe how paths become index entries in
`.ds_crawler/ds-crawler.json`:

```json
{
  "contract": {"kind": "ds_crawler_config", "version": "2.0"},
  "head_file": "dataset-head.json",
  "source": {"path": "."},
  "indexing": {
    "id": {
      "regex": "^(?P<scene>[^/]+)/(?P<frame>\\d+)\\.png$",
      "join_char": "+"
    },
    "hierarchy": {
      "regex": "^(?P<scene>[^/]+)/",
      "separator": ":"
    },
    "properties": {
      "basename": {
        "regex": "^(?P<frame>\\d+)\\.(?P<ext>png)$"
      }
    },
    "files": {"extensions": [".png"]},
    "constraints": {"flat_ids_unique": true}
  }
}
```

Index and persist the dataset:

```python
from ds_crawler import get_files, index_dataset_from_path

output = index_dataset_from_path("/data/foggy_rgb", save_index=True)

print(output["head"]["dataset"]["name"])
print(get_files(output))
```

The returned object is hydrated with the dataset head and indexing recipe for
convenience. The saved `index.json` stays minimal.

For a self-contained example that creates a temporary dataset, see
[`examples/basic_usage.py`](examples/basic_usage.py).

## Artifact layout

For a physical root containing several logical modalities, prefer the scoped
layout. Each modality gets a complete, isolated artifact set and `scopes.json`
provides the discovery manifest:

```text
foggy_rgb/
├── .ds_crawler/
│   ├── scopes.json
│   ├── rgb/
│   │   ├── dataset-head.json
│   │   ├── ds-crawler.json
│   │   ├── index.json
│   │   └── split_train.json
│   └── camera_extrinsics/
│       ├── dataset-head.json
│       ├── ds-crawler.json
│       └── index.json
└── ...
```

Pass `metadata_scope="rgb"` (or another safe modality name) to path-based APIs
to read and write `.ds_crawler/rgb/`. Scoped writes maintain `scopes.json`
automatically. When several writers share one root, give each a
`path_prefix` as well (e.g. `DatasetWriter(root, ..., metadata_scope="rgb",
path_prefix="rgb")`): its files then go to `rgb/...` and the index paths say so,
so datasets with the same IDs and basenames do not overwrite each other.

For a root with just one logical dataset, the compact unscoped layout remains
supported:

```text
foggy_rgb/
├── .ds_crawler/
│   ├── dataset-head.json
│   ├── ds-crawler.json
│   ├── index.json
│   └── split_train.json
└── ...
```

The files in either artifact set are:

| File | Purpose |
|---|---|
| `dataset-head.json` | Dataset identity, modality metadata, and namespaced addons. |
| `ds-crawler.json` | Source and indexing recipe. |
| `index.json` | Materialized recursive file index. |
| `split_<name>.json` | A named, filtered index with provenance. |

See [the configuration reference](docs/configuration.md) for every supported
field, artifact shape, path filter, and hierarchy pattern.

### What an installation can do

```bash
ds-crawler capabilities
```

prints the `indexing_capability_report` (1.0): the version of every document
this installation writes (`ds_crawler_config` 2.0, `dataset_index` 1.0,
`dataset_split` 1.0, `metadata_scopes` 1.0), the `euler_layout` addon (1.0) it
owns, the dataset-head contract it uses, the addons whose payloads it checks,
and its file-discovery handlers. ds-crawler registers the same report in the
suite's `euler.capabilities` entry-point group, so `euler-suite report` (and
euler-view, per cluster environment) sees it next to the other Euler
packages' reports.

Importing ds-crawler registers the `euler_layout` rules with
euler-dataset-contract, as it does the contract's own `euler_loading` rules, so
every dataset head parsed in that process is checked against them, not only
heads ds-crawler's writer builds.

## Common workflows

### Use the CLI

A CLI config can reference one or more datasets that already contain crawler
metadata:

```json
{
  "datasets": [
    {"path": "/data/foggy_rgb"},
    {"path": "/data/foggy_depth"}
  ]
}
```

```bash
ds-crawler index datasets.json
```

`index` is optional for backwards compatibility, so `ds-crawler datasets.json`
is equivalent. Useful flags include:

| Flag | Effect |
|---|---|
| `--strict` | Abort on duplicate IDs. |
| `--sample N` | Keep every Nth matched file deterministically. |
| `--match-index PATH` | Keep only hierarchy-qualified IDs found in another index. |
| `--metadata-scope SCOPE` | Read and write a scoped artifact set. |
| `--workdir PATH` | Resolve relative dataset paths from a specific directory. |
| `--verbose` | Log each skipped file. |

### Align modalities

```python
from ds_crawler import align_datasets

aligned = align_datasets(
    {"modality": "rgb", "source": "/data/foggy_rgb"},
    {"modality": "depth", "source": "/data/foggy_depth"},
)

rgb_path = aligned["scene-scene_01+frame-0001"]["rgb"]["path"]
```

Alignment is by leaf ID. For modalities that apply at an ancestor hierarchy
level, preserve the hierarchy and join in the consumer instead; the runnable
[`augmented RGB example`](examples/augmented_rgb_example.py) demonstrates that
layout.

### Create reproducible splits

```python
from ds_crawler import create_dataset_splits, load_dataset_split

create_dataset_splits(
    "/data/foggy_rgb",
    split_names=["train", "validation"],
    ratios=[80, 20],
    seed=42,
)

train = load_dataset_split("/data/foggy_rgb", "train")
```

Use `create_aligned_dataset_splits` for several modalities,
`create_hierarchy_dataset_splits` for hierarchy rules, or
`create_mapped_dataset_splits` for an explicit qualified-ID mapping.
`copy_dataset_splits` transfers an existing partition to a sibling dataset and
fails before writing if any target ID is missing.

### Write generated data

```python
from ds_crawler import DatasetWriter

head = {
    "contract": {"kind": "dataset_head", "version": "1.0"},
    "dataset": {"id": "predicted_rgb", "name": "Predicted RGB"},
    "modality": {"key": "rgb", "meta": {"range": [0, 255]}},
}

writer = DatasetWriter("/data/predicted_rgb", head=head)
path = writer.get_path("/scene:scene_01/frame-0001", "0001.png")
path.write_bytes(encoded_image)
writer.save_index()
```

`ZipDatasetWriter` provides the same index-building behavior for a new ZIP
archive and accepts bytes or writable file-like objects.

### Index existing files with IDs from elsewhere

When a dataset's IDs or hierarchy cannot be derived from its paths, for
example when they come from the dataset's own metadata tables, build the index
yourself and save it as a *prebuilt* index:

```python
from ds_crawler import build_dataset_head, build_index_output, save_dataset_index

head = build_dataset_head(
    dataset={"id": "demo_lidar", "name": "Demo lidar"},
    modality={"key": "lidar_point_cloud"},
)
index = {"children": {"scene:a": {"files": [
    {"path": "sweeps/lidar_100.bin", "id": "57",
     "path_properties": {}, "basename_properties": {}},
]}}}
output = build_index_output(
    head=head, index=index, generator={"name": "my-tool", "version": "1.0"}
)
save_dataset_index("/data/demo", output, metadata_scope="lidar")
```

The files must already exist below the dataset root; only metadata is
written. `ds-crawler.json` records `source.prebuilt_index_file`, so loading
reads the index back instead of crawling. `save_dataset_index` also persists
the output of `index_dataset_from_files`, keeping its regexes. That lets you
crawl one directory and write the index into another root holding the same
relative paths.

### Migrate legacy metadata

Normal loading is intentionally strict about the current schema. Migrate older
`output.json`-based datasets explicitly:

```bash
ds-crawler migrate-metadata /data/legacy_dataset
ds-crawler migrate-metadata /data/archive.zip
ds-crawler migrate-metadata /data/datasets --scan-zips
```

Run `ds-crawler migrate-metadata --help` for archive scanning, inline split,
and metadata-scope options.

## Python API

The main entry points are re-exported from `ds_crawler`:

| Area | Entry points |
|---|---|
| Build | `build_dataset_head`, `build_crawler_config`, `build_dataset_artifacts_from_files`, `build_index_output` |
| Index | `index_dataset`, `index_dataset_from_files`, `index_dataset_from_path` |
| Inspect | `get_files`, `collect_qualified_ids`, `get_dataset_contract`, `get_dataset_properties` |
| Split | `create_dataset_splits`, `create_aligned_dataset_splits`, `create_hierarchy_dataset_splits`, `create_mapped_dataset_splits`, `load_dataset_split` |
| Transform | `align_datasets`, `copy_dataset`, `extract_datasets`, `split_dataset`, `split_datasets` |
| Write | `DatasetWriter`, `ZipDatasetWriter`, `save_dataset_index` |
| Validate | `validate_crawler_config`, `validate_dataset`, `validate_output` |
| Describe | `indexing_capability_report` |

All core path-based workflows support directories and ZIP archives. Scope-aware
operations accept `metadata_scope`; multi-source operations also expose
per-source scope arguments where needed.

## Development

```bash
git clone https://github.com/d-rothen/ds-crawler.git
cd ds-crawler
uv sync --extra dev
uv run pytest
uv run ruff check .
uv build
```

Please read [CONTRIBUTING.md](CONTRIBUTING.md) before submitting a change. To
report a vulnerability, follow [SECURITY.md](SECURITY.md).

## License

Licensed under the [MIT License](LICENSE). Copyright © 2026 Daniel Rothenpieler
<rothenpielerdaniel@gmail.com>.

See [Phase 2 validated-publication](docs/validated-publication.md) for the opt-in captured spatial workflow (2.11.0, unreleased).
