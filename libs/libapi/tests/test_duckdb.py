import asyncio
import os
import socket
import threading
import time
from pathlib import Path
from typing import Any, Optional
from unittest.mock import patch

import anyio
import duckdb as duckdb_lib
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from duckdb import OutOfMemoryException
from libcommon.exceptions import ParquetBrotliCompressionNotSupportedError
from libcommon.parquet_utils import ParquetFileMetadataItem
from libcommon.storage import clean_dir
from pytest import TempPathFactory

from libapi import duckdb
from libapi.duckdb import check_available_disk_space
from libapi.exceptions import ParquetSchemaMismatchError, ResponseNotReadyError, UnreadableParquetFileError

# TODO(QL): test duckdb indexing


@pytest.mark.parametrize("subpath", [None, "does_not_exist"])
def test_check_available_disk_space(tmp_path_factory: TempPathFactory, subpath: Optional[str]) -> None:
    path = tmp_path_factory.mktemp("test_check_available_disk_space")
    if subpath:
        path = path / subpath
    check_available_disk_space(path=path, required_space=1)


@pytest.mark.anyio
async def test_reading_the_parquet_footers_does_not_block_the_event_loop(tmp_path: Path) -> None:
    parquet_metadata_directory = tmp_path / "parquet-metadata"
    (parquet_metadata_directory / "ds/default/train").mkdir(parents=True)
    pq.write_table(pa.table({"a": [1, 2, 3]}), parquet_metadata_directory / "ds/default/train/0000.parquet")
    split_parquet_files: list[ParquetFileMetadataItem] = [
        {
            "dataset": "ds",
            "config": "default",
            "split": "train",
            "url": "https://huggingface.co/datasets/ds/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
            "filename": "0000.parquet",
            "size": 1,
            "num_rows": 3,
            "parquet_metadata_subpath": "ds/default/train/0000.parquet",
        }
    ]
    read_metadata = pq.read_metadata

    def slow_read_metadata(*args: Any, **kwargs: Any) -> Any:
        # a cold read on the NFS volume
        time.sleep(0.5)
        return read_metadata(*args, **kwargs)

    ticks = 0

    async def heartbeat() -> None:
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0.05)

    async def build_index_file_once(index_file_location: str, *args: Any, **kwargs: Any) -> None:
        Path(index_file_location).touch()

    heartbeat_task = asyncio.create_task(heartbeat())
    with (
        patch("libcommon.parquet_utils.pq.read_metadata", side_effect=slow_read_metadata),
        patch.object(duckdb, "_build_index_file_once", build_index_file_once),
    ):
        await duckdb.get_index_file_location_and_build_if_missing(
            duckdb_index_file_directory=tmp_path / "duckdb-index",
            dataset="ds",
            revision="revision",
            config="default",
            split="train",
            hf_token=None,
            max_split_size_bytes=10**9,
            extensions_directory=None,
            parquet_metadata_directory=parquet_metadata_directory,
            split_parquet_files=split_parquet_files,
            features={"a": {"dtype": "int64", "_type": "Value"}},
        )
    heartbeat_task.cancel()
    assert ticks >= 5


@pytest.mark.anyio
async def test_index_is_built_once_and_never_read_before_complete(tmp_path: Path) -> None:
    parquet_metadata_directory = tmp_path / "parquet-metadata"
    (parquet_metadata_directory / "ds/default/train").mkdir(parents=True)
    pq.write_table(pa.table({"a": [1, 2, 3]}), parquet_metadata_directory / "ds/default/train/0000.parquet")
    split_parquet_files: list[ParquetFileMetadataItem] = [
        {
            "dataset": "ds",
            "config": "default",
            "split": "train",
            "url": "https://huggingface.co/datasets/ds/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
            "filename": "0000.parquet",
            "size": 1,
            "num_rows": 3,
            "parquet_metadata_subpath": "ds/default/train/0000.parquet",
        }
    ]
    builds = 0

    def build_index_file(_cache_folder: Path, index_folder: Path, *args: Any) -> None:
        nonlocal builds
        _dataset, _revision, _config, _split, repo_file_location, *_ = args
        builds += 1
        index_file = Path(f"{index_folder}/{repo_file_location}")
        tmp_index_file = Path(f"{index_file}.tmp")
        tmp_index_file.write_bytes(b"partial")
        time.sleep(0.6)
        tmp_index_file.write_bytes(b"complete")
        tmp_index_file.replace(index_file)

    async def request() -> Optional[bytes]:
        try:
            index_file_location, _ = await duckdb.get_index_file_location_and_build_if_missing(
                duckdb_index_file_directory=tmp_path / "duckdb-index",
                dataset="ds",
                revision="revision",
                config="default",
                split="train",
                hf_token=None,
                max_split_size_bytes=10**9,
                extensions_directory=None,
                parquet_metadata_directory=parquet_metadata_directory,
                split_parquet_files=split_parquet_files,
                features={"a": {"dtype": "int64", "_type": "Value"}},
            )
        except ResponseNotReadyError:
            return None
        return Path(index_file_location).read_bytes()

    async def requests_every_100ms() -> list[Optional[bytes]]:
        tasks = []
        for _ in range(10):
            tasks.append(asyncio.create_task(request()))
            await asyncio.sleep(0.1)
        return await asyncio.gather(*tasks)

    # requests give up waiting after 0.2s, while the build goes on for 0.6s
    with (
        patch.object(duckdb, "build_index_file", build_index_file),
        patch.object(duckdb, "INDEX_BUILD_WAIT_SECONDS", 0.2),
    ):
        contents = await requests_every_100ms()

    assert builds == 1
    assert set(contents) == {None, b"complete"}


@pytest.mark.anyio
async def test_index_builds_do_not_take_the_default_threads(tmp_path: Path) -> None:
    release = threading.Event()
    limiter = anyio.CapacityLimiter(2)
    with (
        patch.object(duckdb, "build_index_file", lambda *_: release.wait() and False),
        patch.object(duckdb, "_index_build_limiter", limiter),
        patch.object(duckdb, "INDEX_BUILD_STALE_SECONDS", float("inf")),
    ):
        # more builds than the 40 threads of the default anyio limiter
        builds = [
            asyncio.create_task(duckdb._build_index_file_once(str(tmp_path / f"{i}.duckdb"), None)) for i in range(50)
        ]
        await asyncio.sleep(0.2)  # let the builds take their threads
        with anyio.move_on_after(1) as scope:
            await anyio.to_thread.run_sync(lambda: None)
        borrowed = limiter.borrowed_tokens
        release.set()
        await asyncio.gather(*builds)

    assert not scope.cancelled_caught  # a thread was free for the auth check and the queries
    assert borrowed == 2


@pytest.mark.anyio
async def test_stale_index_builds_are_skipped(tmp_path: Path) -> None:
    built: list[str] = []
    fresh, stale = str(tmp_path / "fresh.duckdb"), str(tmp_path / "stale.duckdb")
    # the last request time is shared by the uvicorn workers through the mtime of this file
    Path(fresh + ".requested").touch()
    Path(stale + ".requested").touch()
    old = time.time() - duckdb.INDEX_BUILD_STALE_SECONDS - 1
    os.utime(stale + ".requested", (old, old))

    def build_index_file(name: str) -> bool:
        built.append(name)
        return True

    with patch.object(duckdb, "build_index_file", build_index_file):
        await duckdb._build_index_file_once(fresh, None, "fresh")
        await duckdb._build_index_file_once(stale, None, "stale")

    assert built == ["fresh"]


@pytest.mark.anyio
async def test_shared_index_cache(tmp_path: Path) -> None:
    built: list[str] = []
    local, shared = tmp_path / "local", tmp_path / "shared"

    def build_index_file(name: str) -> bool:
        built.append(name)
        Path(local / name / "index.duckdb").write_bytes(f"index of {name}".encode())
        return True

    async def get_index(name: str) -> bytes:
        index = local / name / "index.duckdb"
        index.parent.mkdir(parents=True, exist_ok=True)
        index.with_suffix(".duckdb.requested").touch()
        await duckdb._build_index_file_once(str(index), str(shared / name / "index.duckdb"), name)
        return index.read_bytes()

    # another pod already built "a": it is copied from the shared cache, not built
    (shared / "a").mkdir(parents=True)
    (shared / "a" / "index.duckdb").write_bytes(b"index of a")
    with patch.object(duckdb, "build_index_file", build_index_file):
        assert await get_index("a") == b"index of a"
        # "b" is built here, then copied to the shared cache for the other pods, in the background
        assert await get_index("b") == b"index of b"
        await asyncio.gather(*duckdb._all_tasks)

    assert built == ["b"]
    assert (shared / "b" / "index.duckdb").read_bytes() == b"index of b"
    assert not list(shared.rglob("*.tmp"))


def _mark_as_building(shared: Path, builder: str, idle_seconds: float = 0) -> Path:
    building = Path(str(shared) + duckdb.SHARED_INDEX_BUILDING_SUFFIX)
    building.parent.mkdir(parents=True, exist_ok=True)
    building.write_text(builder)
    os.utime(building, (time.time() - idle_seconds,) * 2)
    return building


@pytest.mark.anyio
async def test_index_built_by_another_pod_is_waited_for(tmp_path: Path) -> None:
    index, shared = tmp_path / "local" / "index.duckdb", tmp_path / "shared" / "index.duckdb"
    index.parent.mkdir(parents=True)
    index.with_suffix(".duckdb.requested").touch()
    building = _mark_as_building(shared, "other-pod")

    async def share_after_a_while() -> None:
        await asyncio.sleep(0.1)
        shared.write_bytes(b"index built by the other pod")
        building.unlink()

    with (
        patch.object(duckdb, "build_index_file") as build_index_file,
        patch.object(duckdb, "SHARED_INDEX_WAIT_SECONDS", 0.01),
    ):
        await asyncio.gather(duckdb._build_index_file_once(str(index), str(shared), "ds"), share_after_a_while())

    build_index_file.assert_not_called()
    assert index.read_bytes() == b"index built by the other pod"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "builder,idle_seconds",
    [
        # the pod that was building died
        ("other-pod", duckdb.SHARED_INDEX_BUILDING_STALE_SECONDS + 1),
        # a uvicorn worker of this pod that died while building
        (socket.gethostname(), 0),
    ],
)
async def test_index_left_by_a_dead_builder_is_built(tmp_path: Path, builder: str, idle_seconds: int) -> None:
    index, shared = tmp_path / "local" / "index.duckdb", tmp_path / "shared" / "index.duckdb"
    index.parent.mkdir(parents=True)
    index.with_suffix(".duckdb.requested").touch()
    building = _mark_as_building(shared, builder, idle_seconds)
    marked_while_building: list[str] = []

    def build_index_file(_: str) -> bool:
        marked_while_building.append(building.read_text())
        index.write_bytes(b"index built here")
        return True

    with patch.object(duckdb, "build_index_file", build_index_file):
        await duckdb._build_index_file_once(str(index), str(shared), "ds")
        await asyncio.gather(*duckdb._all_tasks)

    assert marked_while_building == [socket.gethostname()]
    assert shared.read_bytes() == b"index built here"
    # the other pods do not wait anymore once the index is shared
    assert not building.exists()


@pytest.mark.anyio
async def test_index_built_by_another_pod_is_not_waited_for_once_not_requested(tmp_path: Path) -> None:
    index, shared = tmp_path / "local" / "index.duckdb", tmp_path / "shared" / "index.duckdb"
    index.parent.mkdir(parents=True)
    _mark_as_building(shared, "other-pod")

    with patch.object(duckdb, "build_index_file") as build_index_file:
        await duckdb._build_index_file_once(str(index), str(shared), "ds")

    build_index_file.assert_not_called()
    assert not index.exists()


@pytest.mark.anyio
async def test_incomplete_index_is_not_shared(tmp_path: Path) -> None:
    index, shared = tmp_path / "local" / "index.duckdb", tmp_path / "shared" / "index.duckdb"
    index.parent.mkdir(parents=True)
    index.with_suffix(".duckdb.requested").touch()

    def build_index_file(_: str) -> bool:
        index.write_bytes(b"index without the transformed columns")
        return False

    with patch.object(duckdb, "build_index_file", build_index_file):
        await duckdb._build_index_file_once(str(index), str(shared), "ds")
        await asyncio.gather(*duckdb._all_tasks)

    assert index.is_file()
    assert not shared.exists()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "error,builds",
    [
        (OutOfMemoryException("Out of Memory Error"), 1),
        (UnreadableParquetFileError("Malformed JSON"), 1),
        (ParquetBrotliCompressionNotSupportedError("Brotli"), 1),
        (RuntimeError("Hub"), 2),
    ],
)
async def test_failed_index_builds_are_not_retried_right_away(tmp_path: Path, error: Exception, builds: int) -> None:
    parquet_metadata_directory = tmp_path / "parquet-metadata"
    (parquet_metadata_directory / "ds/default/train").mkdir(parents=True)
    pq.write_table(pa.table({"a": [1, 2, 3]}), parquet_metadata_directory / "ds/default/train/0000.parquet")
    split_parquet_files: list[ParquetFileMetadataItem] = [
        {
            "dataset": "ds",
            "config": "default",
            "split": "train",
            "url": "https://huggingface.co/datasets/ds/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
            "filename": "0000.parquet",
            "size": 1,
            "num_rows": 3,
            "parquet_metadata_subpath": "ds/default/train/0000.parquet",
        }
    ]
    started = 0

    def build_index_file(*_: Any) -> bool:
        nonlocal started
        started += 1
        raise error

    async def request() -> None:
        with pytest.raises(type(error)):
            await duckdb.get_index_file_location_and_build_if_missing(
                duckdb_index_file_directory=tmp_path / "duckdb-index",
                dataset="ds",
                revision="revision",
                config="default",
                split="train",
                hf_token=None,
                max_split_size_bytes=10**9,
                extensions_directory=None,
                parquet_metadata_directory=parquet_metadata_directory,
                split_parquet_files=split_parquet_files,
                features={"a": {"dtype": "int64", "_type": "Value"}},
            )
        await asyncio.sleep(0)  # let the build task end

    with patch.object(duckdb, "build_index_file", build_index_file):
        await request()
        await request()
        assert started == builds
        with patch.object(duckdb, "FAILED_INDEX_BUILD_RETRY_SECONDS", 0):
            await request()

    assert started == builds + 1


@pytest.mark.anyio
async def test_served_shared_indexes_are_marked_as_used(tmp_path: Path) -> None:
    local, shared = tmp_path / "local", tmp_path / "shared"
    parquet_metadata_directory = tmp_path / "parquet-metadata"
    (parquet_metadata_directory / "ds/default/train").mkdir(parents=True)
    pq.write_table(pa.table({"a": [1]}), parquet_metadata_directory / "ds/default/train/0000.parquet")
    split_parquet_files: list[ParquetFileMetadataItem] = [
        {
            "dataset": "ds",
            "config": "default",
            "split": "train",
            "url": "https://huggingface.co/datasets/ds/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
            "filename": "0000.parquet",
            "size": 1,
            "num_rows": 1,
            "parquet_metadata_subpath": "ds/default/train/0000.parquet",
        }
    ]

    def build_index_file(_cache_folder: Path, index_folder: Path, *args: Any) -> bool:
        _dataset, _revision, _config, _split, repo_file_location, *_ = args
        Path(f"{index_folder}/{repo_file_location}").write_bytes(b"index")
        return True

    async def request() -> None:
        await duckdb.get_index_file_location_and_build_if_missing(
            duckdb_index_file_directory=local,
            dataset="ds",
            revision="revision",
            config="default",
            split="train",
            hf_token=None,
            max_split_size_bytes=10**9,
            extensions_directory=None,
            parquet_metadata_directory=parquet_metadata_directory,
            split_parquet_files=split_parquet_files,
            features={"a": {"dtype": "int64", "_type": "Value"}},
            shared_index_directory=shared,
        )
        await asyncio.gather(*duckdb._all_tasks)

    with patch.object(duckdb, "build_index_file", build_index_file):
        await request()  # built here, then uploaded to the shared cache
        [shared_index] = shared.rglob("index.duckdb")
        marker = Path(str(shared_index) + duckdb.SHARED_INDEX_USED_SUFFIX)
        # the first marker races with the upload, in the background: serve the shared index again
        duckdb._shared_index_marked_at.clear()
        await request()
        first_mark = marker.read_text()
        await request()  # marked less than SHARED_INDEX_USED_INTERVAL_SECONDS ago: not rewritten
        assert marker.read_text() == first_mark


@pytest.mark.anyio
async def test_markers_do_not_delay_the_copies_from_the_shared_cache(tmp_path: Path) -> None:
    release = threading.Event()
    with patch.object(duckdb, "_mark_shared_index_used", lambda _: release.wait()):
        # more markers than their limiter takes, all blocked
        markers = [
            asyncio.create_task(
                anyio.to_thread.run_sync(
                    duckdb._mark_shared_index_used, str(i), limiter=duckdb._shared_index_marker_limiter
                )
            )
            for i in range(10)
        ]
        await asyncio.sleep(0.2)
        with anyio.move_on_after(1) as scope:
            await anyio.to_thread.run_sync(lambda: None, limiter=duckdb._shared_cache_limiter)
        release.set()
        await asyncio.gather(*markers)

    assert not scope.cancelled_caught  # a copy got a slot while the markers waited


def test_index_build_starts_over_after_a_killed_build(tmp_path: Path) -> None:
    parquet_metadata_directory = tmp_path / "parquet-metadata"
    (parquet_metadata_directory / "ds/default/train").mkdir(parents=True)
    parquet_file = parquet_metadata_directory / "ds/default/train/0000.parquet"
    pq.write_table(pa.table({"a": [[1], [2, 3]]}), parquet_file)
    split_parquet_files: list[ParquetFileMetadataItem] = [
        {
            "dataset": "ds",
            "config": "default",
            "split": "train",
            "url": "https://huggingface.co/datasets/ds/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
            "filename": "0000.parquet",
            "size": 1,
            "num_rows": 2,
            "parquet_metadata_subpath": "ds/default/train/0000.parquet",
        }
    ]
    index_folder = tmp_path / "index"
    index_file = index_folder / "default/train/index.duckdb"
    # a uvicorn worker killed during the build leaves its temporary file, with the tables it had created
    index_file.parent.mkdir(parents=True)
    duckdb_lib.execute("INSTALL 'fts';")
    with duckdb_lib.connect(f"{index_file}.tmp") as con:
        con.sql("CREATE TABLE transformed_df_table AS SELECT 1 AS a;")

    with patch.object(duckdb, "download_file_from_hub", lambda **_: str(parquet_file)):
        complete = duckdb.build_index_file(
            tmp_path / "cache",
            index_folder,
            "ds",
            "revision",
            "default",
            "train",
            "default/train/index.duckdb",
            None,
            10**9,
            None,
            parquet_metadata_directory,
            split_parquet_files,
            {"a": {"feature": {"dtype": "int64", "_type": "Value"}, "_type": "List"}},
        )

    assert complete
    with duckdb_lib.connect(str(index_file), read_only=True) as con:
        assert con.sql('SELECT "a.length" FROM data ORDER BY __hf_index_id').fetchall() == [(1,), (2,)]


@pytest.mark.anyio
async def test_a_held_index_lock_is_marked_as_used(tmp_path: Path) -> None:
    index_file_location = str(tmp_path / "index.duckdb")
    lock_file = Path(index_file_location + ".lock")
    lock_file.touch()
    os.utime(lock_file, (0, 0))
    last_used_during_build = None

    def build_index_file_unless_stale(*_: Any) -> bool:
        nonlocal last_used_during_build
        last_used_during_build = os.path.getatime(lock_file)
        return False

    with patch.object(duckdb, "_build_index_file_unless_stale", build_index_file_unless_stale):
        await duckdb._build_index_file_once(index_file_location, None)

    assert last_used_during_build is not None
    assert last_used_during_build > time.time() - 60


def _build_index_file(tmp_path: Path, table: pa.Table, features: dict[str, Any]) -> bool:
    parquet_metadata_directory = tmp_path / "parquet-metadata"
    (parquet_metadata_directory / "ds/default/train").mkdir(parents=True)
    pq.write_table(table, parquet_metadata_directory / "ds/default/train/0000.parquet")
    split_parquet_files: list[ParquetFileMetadataItem] = [
        {
            "dataset": "ds",
            "config": "default",
            "split": "train",
            "url": "https://huggingface.co/datasets/ds/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
            "filename": "0000.parquet",
            "size": 1,
            "num_rows": table.num_rows,
            "parquet_metadata_subpath": "ds/default/train/0000.parquet",
        }
    ]
    return duckdb.build_index_file(
        tmp_path / "cache",
        tmp_path / "index",
        "ds",
        "revision",
        "default",
        "train",
        "default/train/index.duckdb",
        None,
        10**9,
        None,
        parquet_metadata_directory,
        split_parquet_files,
        features,
    )


def test_index_build_refuses_a_downloaded_brotli_file(tmp_path: Path) -> None:
    # the cached footer says snappy, but the head of the parquet branch now holds a brotli file
    table = pa.table({"text": ["a"]})
    downloaded_file = tmp_path / "downloaded.parquet"
    pq.write_table(table, downloaded_file, compression="brotli")

    with (
        patch.object(duckdb, "download_file_from_hub", lambda **_: str(downloaded_file)),
        patch.object(duckdb, "duckdb_connect") as duckdb_connect,
        pytest.raises(ParquetBrotliCompressionNotSupportedError),
    ):
        _build_index_file(tmp_path, table, {"text": {"dtype": "string", "_type": "Value"}})
    duckdb_connect.assert_not_called()


def test_index_build_marks_the_downloaded_files_as_used(tmp_path: Path) -> None:
    table = pa.table({"a": [1]})
    downloaded_file = tmp_path / "downloaded.parquet"
    pq.write_table(table, downloaded_file)
    # a file already in the hub cache keeps the time of its first download
    os.utime(downloaded_file, (0, 0))
    last_used_at_build = None

    def duckdb_connect(**_: Any) -> None:
        nonlocal last_used_at_build
        last_used_at_build = downloaded_file.stat().st_mtime
        raise RuntimeError("stop the build")

    with (
        patch.object(duckdb, "download_file_from_hub", lambda **_: str(downloaded_file)),
        patch.object(duckdb, "duckdb_connect", duckdb_connect),
        pytest.raises(RuntimeError),
    ):
        _build_index_file(tmp_path, table, {"a": {"dtype": "int64", "_type": "Value"}})

    assert last_used_at_build is not None
    assert last_used_at_build > time.time() - 60


@pytest.mark.parametrize(
    "table,features,error",
    [
        (
            pa.table({"a": [1]}),
            {"b": {"dtype": "int64", "_type": "Value"}},
            ParquetSchemaMismatchError,
        ),
        (
            pa.table({"j": pa.array(['{"a": 1}', "{malformed"], type=pa.json_())}),
            {"j": {"dtype": "string", "_type": "Value"}},
            UnreadableParquetFileError,
        ),
    ],
)
def test_index_build_of_unreadable_parquet_files_is_not_an_unexpected_error(
    tmp_path: Path, table: pa.Table, features: dict[str, Any], error: type[Exception]
) -> None:
    downloaded_file = tmp_path / "downloaded.parquet"
    pq.write_table(table, downloaded_file)

    with (
        patch.object(duckdb, "download_file_from_hub", lambda **_: str(downloaded_file)),
        pytest.raises(error),
    ):
        _build_index_file(tmp_path, table, features)
    assert not list((tmp_path / "index").rglob("*.duckdb*"))


@pytest.mark.anyio
@pytest.mark.parametrize("partial", [False, True])
async def test_filter_does_not_wait_for_full_text_builds(tmp_path: Path, partial: bool) -> None:
    files: list[ParquetFileMetadataItem] = []
    for name, text in [("0000.parquet", "cat"), ("0001.parquet", "dog")]:
        pq.write_table(pa.table({"text": [text]}), tmp_path / name)
        files.append(
            {
                "dataset": "ds",
                "config": "default",
                "split": "train",
                "url": f"https://huggingface.co/datasets/ds/resolve/refs%2Fconvert%2Fparquet/default/train/{name}",
                "filename": name,
                "size": (tmp_path / name).stat().st_size,
                "num_rows": 1,
                "parquet_metadata_subpath": name,
            }
        )

    def download_file(filename: str, **kwargs: Any) -> str:
        return str(tmp_path / Path(filename).name)

    async def request(for_filter: bool) -> str:
        path, is_partial = await duckdb.get_index_file_location_and_build_if_missing(
            duckdb_index_file_directory=tmp_path / "cache",
            dataset="ds",
            revision="revision",
            config="default",
            split="train",
            hf_token=None,
            max_split_size_bytes=1 if partial else 10**9,
            extensions_directory=None,
            parquet_metadata_directory=tmp_path,
            split_parquet_files=files,
            features={"text": {"dtype": "string", "_type": "Value"}},
            for_filter=for_filter,
        )
        assert is_partial == partial
        return path

    limiter = anyio.CapacityLimiter(1)
    with (
        patch.object(duckdb, "_index_build_limiter", limiter),
        patch.object(duckdb, "download_file_from_hub", side_effect=download_file) as download,
        patch.object(duckdb, "HfApi") as hub,
        patch.object(duckdb, "create_index", wraps=duckdb.create_index) as create,
    ):
        hub.return_value.dataset_info.return_value.card_data = None
        async with limiter:
            with anyio.fail_after(5):
                first, second = await asyncio.gather(request(True), request(True))
            assert first == second
            assert download.call_count == (1 if partial else 2)
            create.assert_not_called()
            with duckdb_lib.connect(first, read_only=True) as con:
                rows = con.sql("SELECT text FROM data ORDER BY text DESC").fetchall()
                assert rows == ([("cat",)] if partial else [("dog",), ("cat",)])

        full = await request(False)
        assert full != first
        create.assert_called_once()
        with duckdb_lib.connect(full, read_only=True) as con:
            con.sql("LOAD fts;")
            assert con.sql(
                "SELECT text FROM data WHERE fts_main_data.match_bm25(__hf_index_id, 'cat') IS NOT NULL"
            ).fetchall() == [("cat",)]
        # Once the full index is available, filtering stops refreshing the filter-only file.
        os.utime(first, (0, 0))
        assert await request(True) == full
        clean_dir(tmp_path / "cache", expired_time_interval_seconds=3600)
        assert not Path(first).exists()
        assert Path(full).exists()
