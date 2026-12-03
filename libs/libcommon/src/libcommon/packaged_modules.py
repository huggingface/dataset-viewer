# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

import importlib
from typing import Any

import pyarrow.dataset as ds
from datasets.utils.patching import patch_submodule

from libcommon.parquet_compression import raise_if_brotli_compressed


class _BrotliRefusingParquetFileFormat(ds.ParquetFileFormat):  # type: ignore
    def make_fragment(self, *args: Any, **kwargs: Any) -> Any:
        fragment = super().make_fragment(*args, **kwargs)
        raise_if_brotli_compressed(fragment.metadata)
        return fragment


# The Parquet builder and the folder-based builders (for metadata.parquet files) decode the pages with
# ParquetFileFormat().make_fragment(f).to_batches(), so check the codecs in the footer of each file first.
for module_name in [
    "datasets.packaged_modules.parquet.parquet",
    "datasets.packaged_modules.folder_based_builder.folder_based_builder",
]:
    patch_submodule(
        importlib.import_module(module_name), "pyarrow.dataset.ParquetFileFormat", _BrotliRefusingParquetFileFormat
    ).start()
