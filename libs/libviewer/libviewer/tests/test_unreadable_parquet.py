from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import libviewer as lv


def make_dataset(tmp_path: Path) -> tuple[lv.Dataset, Path]:
    table = pa.table({"text": [f"row {i}" for i in range(1000)]})
    path = tmp_path / "0000.parquet"
    pq.write_table(table, path, compression="snappy", use_dictionary=False)
    file = {
        "path": path.name,
        "size": path.stat().st_size,
        "num_rows": table.num_rows,
        "metadata_path": path.name,
    }
    dataset = lv.Dataset(
        name="corrupt",
        files=[file],
        data_store=f"file://{tmp_path}",
        metadata_store=f"file://{tmp_path}",
    )
    return dataset, path


def test_a_corrupt_page_header_raises_an_unreadable_parquet_error(
    tmp_path: Path,
) -> None:
    dataset, path = make_dataset(tmp_path)
    data = bytearray(path.read_bytes())
    # the page header of the column chunk follows the 4 bytes of the "PAR1" magic
    data[4:20] = b"\xff" * 16
    path.write_bytes(data)

    with pytest.raises(lv.UnreadableParquetError):
        dataset.sync_scan(offset=0, limit=10)


def test_a_scan_over_the_size_limit_raises_a_scan_size_exceeded_error(
    tmp_path: Path,
) -> None:
    dataset, _ = make_dataset(tmp_path)

    with pytest.raises(lv.ScanSizeExceededError, match="Scan size limit exceeded"):
        dataset.sync_scan(offset=0, limit=10, scan_size_limit=1)
