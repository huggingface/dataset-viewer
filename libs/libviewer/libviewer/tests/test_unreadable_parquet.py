import asyncio
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import libviewer as lv


def make_dataset(tmp_path: Path) -> tuple[lv.Dataset, Path]:
    data_dir = tmp_path / "data"
    metadata_dir = tmp_path / "metadata"
    data_dir.mkdir()
    metadata_dir.mkdir()
    table = pa.table({"text": [f"row {i}" for i in range(1000)]})
    path = data_dir / "0000.parquet"
    pq.write_table(table, path, compression="snappy", use_dictionary=False)
    pq.write_table(
        table, metadata_dir / "0000.parquet", compression="snappy", use_dictionary=False
    )
    dataset = lv.Dataset(
        name="corrupt",
        files=[
            {
                "path": path.name,
                "size": path.stat().st_size,
                "num_rows": table.num_rows,
                "metadata_path": path.name,
            }
        ],
        data_store=f"file://{data_dir}",
        metadata_store=f"file://{metadata_dir}",
    )
    return dataset, path


def scan(dataset: lv.Dataset, **kwargs):
    async def run():
        return await dataset.scan(**kwargs)

    return asyncio.run(run())


def test_a_corrupt_page_header_raises_an_unreadable_parquet_error(
    tmp_path: Path,
) -> None:
    dataset, path = make_dataset(tmp_path)
    data = bytearray(path.read_bytes())
    # the page header of the column chunk follows the 4 bytes of the "PAR1" magic
    data[4:20] = b"\xff" * 16
    path.write_bytes(data)

    with pytest.raises(lv.UnreadableParquetError):
        scan(dataset, offset=0, limit=10)


def test_a_missing_file_raises_a_dataset_error_only(tmp_path: Path) -> None:
    dataset, path = make_dataset(tmp_path)
    path.unlink()

    with pytest.raises(lv.DatasetError) as exc_info:
        scan(dataset, offset=0, limit=10)
    assert not isinstance(exc_info.value, lv.UnreadableParquetError)


def test_a_scan_over_the_size_limit_raises_a_dataset_error_only(
    tmp_path: Path,
) -> None:
    dataset, _ = make_dataset(tmp_path)

    with pytest.raises(lv.DatasetError, match="Scan size limit exceeded") as exc_info:
        scan(dataset, offset=0, limit=10, scan_size_limit=1)
    assert not isinstance(exc_info.value, lv.UnreadableParquetError)
