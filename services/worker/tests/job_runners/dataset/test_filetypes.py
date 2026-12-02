# SPDX-License-Identifier: Apache-2.0
# Copyright 2024 The HuggingFace Authors.


import threading
import time
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from fsspec.implementations.dirfs import DirFileSystem
from fsspec.implementations.local import LocalFileSystem
from huggingface_hub.hf_api import RepoSibling
from libcommon.dtos import Priority

from worker.config import AppConfig
from worker.dtos import Filetype
from worker.job_runners.dataset import filetypes as filetypes_module
from worker.job_runners.dataset.filetypes import (
    DatasetFiletypesJobRunner,
    count_extensions_in_archives,
    get_counter_from_archive,
    get_filetypes,
    get_filetypes_from_archives,
)
from worker.resources import LibrariesResource

from ..utils import REVISION_NAME


@pytest.mark.parametrize(
    "siblings,expected_filetypes",
    [
        (
            [
                RepoSibling("file1.txt"),
                RepoSibling("file2.txt"),
            ],
            [
                Filetype(extension=".txt", count=2),
            ],
        ),
        (
            [
                RepoSibling("file1.txt"),
                RepoSibling("file2.tXt"),
                RepoSibling("file2.TXT"),
            ],
            [
                Filetype(extension=".txt", count=3),
            ],
        ),
        (
            [
                RepoSibling("file1.txt"),
                RepoSibling("file2.txt"),
                RepoSibling("file3.csv"),
                RepoSibling("file3.tar"),
                RepoSibling("file3.tar.gz"),
                RepoSibling("file3.tar.gz_1"),
                RepoSibling("file3.tar.gz-1"),
                RepoSibling("file3.tar.gz?dl=1-1"),
                RepoSibling("file.gz"),
                RepoSibling("file.json.gz"),
                RepoSibling(".gitignore"),
            ],
            [
                Filetype(extension=".txt", count=2),
                Filetype(extension=".csv", count=1),
                Filetype(extension=".tar", count=1),
                Filetype(extension=".gz", count=6),
                Filetype(extension=".tar", count=4, compressed_in=".gz"),
                Filetype(extension=".json", count=1, compressed_in=".gz"),
                Filetype(extension="", count=1),
            ],
        ),
    ],
)
def test_get_filetypes(siblings: list[RepoSibling], expected_filetypes: list[Filetype]) -> None:
    filetypes = get_filetypes(siblings)
    assert filetypes == expected_filetypes


def write_zip(path: Path, member_names: list[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zip_file:
        for member_name in member_names:
            if member_name.endswith("/"):
                zip_file.mkdir(member_name)
            else:
                zip_file.writestr(member_name, b"content")
    return str(path)


def test_get_counter_from_archive(tmp_path: Path) -> None:
    path = write_zip(
        tmp_path / "data.zarr.zip",
        [
            "zarr.json",
            "var/",
            "var/zarr.json",
            "var/c/0/0",
            "var/c/0/1",
            "images/a.JPG",
            ".hidden/b.jpg",
            "images/.c.jpg",
            "__MACOSX/images/._a.JPG",
        ],
    )
    counter = get_counter_from_archive(LocalFileSystem(), path, threading.Lock())
    assert counter == {(".json", ".zip"): 2, ("", ".zip"): 2, (".jpg", ".zip"): 1}


def test_get_counter_from_archive_with_large_central_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # the central directory does not fit in the first range read at the end of the archive
    monkeypatch.setattr(filetypes_module, "ARCHIVE_TAIL_BYTES", 64)
    path = write_zip(tmp_path / "data.zip", [f"dir/file_{i}.txt" for i in range(100)])
    counter = get_counter_from_archive(LocalFileSystem(), path, threading.Lock())
    assert counter == {(".txt", ".zip"): 100}


def test_count_extensions_in_archives(tmp_path: Path) -> None:
    paths = [write_zip(tmp_path / f"archive_{i}.zip", [f"file_{i}.csv", "file.json"]) for i in range(20)]
    counter, num_listed = count_extensions_in_archives(LocalFileSystem(), paths, max_workers=4)
    assert num_listed == 20
    assert list(counter.items()) == [((".csv", ".zip"), 20), ((".json", ".zip"), 20)]


def test_count_extensions_in_archives_stops_after_time_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = [write_zip(tmp_path / f"archive_{i}.zip", ["file.csv"]) for i in range(4)]
    slow_path = write_zip(tmp_path / "slow.zip", ["file.jpg"])

    def get_counter_slowly(fs: Any, path: str, info_lock: threading.Lock) -> Any:
        if path == slow_path:
            time.sleep(2)
        return get_counter_from_archive(fs, path, info_lock)

    monkeypatch.setattr(filetypes_module, "get_counter_from_archive", get_counter_slowly)
    start = time.monotonic()
    counter, num_listed = count_extensions_in_archives(
        LocalFileSystem(), [slow_path, *paths], max_workers=2, time_budget_seconds=1
    )
    assert time.monotonic() - start < 1.5
    assert num_listed == 4
    assert counter == {(".csv", ".zip"): 4}


def test_get_filetypes_from_archives(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = "user/dataset"
    revision = "abc123"
    write_zip(tmp_path / f"datasets/{dataset}@{revision}/a.zip", ["1.wav", "2.wav", "meta.csv"])
    write_zip(tmp_path / f"datasets/{dataset}@{revision}/sub/b.ZIP", ["3.wav"])
    fs_kwargs: dict[str, Any] = {}

    def fake_hf_file_system(**kwargs: Any) -> DirFileSystem:
        fs_kwargs.update(kwargs)
        return DirFileSystem(path=str(tmp_path), fs=LocalFileSystem())

    monkeypatch.setattr(filetypes_module, "HfFileSystem", fake_hf_file_system)
    filetypes, progress = get_filetypes_from_archives(
        dataset=dataset,
        archive_filenames=["a.zip", "sub/b.ZIP"],
        hf_endpoint="https://hub.example",
        hf_token="token",
        revision=revision,
    )
    assert progress == 1.0
    assert filetypes == [
        Filetype(extension=".wav", count=3, archived_in=".zip"),
        Filetype(extension=".csv", count=1, archived_in=".zip"),
    ]
    assert fs_kwargs["endpoint"] == "https://hub.example"
    assert fs_kwargs["token"] == "token"


def test_get_filetypes_from_archives_after_time_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = "user/dataset"
    revision = "abc123"
    archive_filenames = [f"audio/{i}.zip" for i in range(5)] + [f"images/{i}.zip" for i in range(5)]
    for archive_filename in archive_filenames:
        member = "file.wav" if archive_filename.startswith("audio/") else "file.jpg"
        write_zip(tmp_path / f"datasets/{dataset}@{revision}/{archive_filename}", [member])
    monkeypatch.setattr(
        filetypes_module, "HfFileSystem", lambda **kwargs: DirFileSystem(path=str(tmp_path), fs=LocalFileSystem())
    )

    def count_half_of_the_archives(fs: Any, paths: list[str]) -> Any:
        return count_extensions_in_archives(fs, paths[: len(paths) // 2])

    monkeypatch.setattr(filetypes_module, "count_extensions_in_archives", count_half_of_the_archives)
    filetypes, progress = get_filetypes_from_archives(
        dataset=dataset, archive_filenames=archive_filenames, hf_endpoint="unused", revision=revision
    )
    assert progress == 0.5
    # the archives listed are a sample of both directories, and the counts estimate all the archives
    assert {filetype["extension"] for filetype in filetypes} == {".wav", ".jpg"}
    assert sum(filetype["count"] for filetype in filetypes) == len(archive_filenames)


def test_get_filetypes_from_archives_without_archives() -> None:
    assert get_filetypes_from_archives(dataset="user/dataset", archive_filenames=[], hf_endpoint="unused") == ([], 1.0)


@pytest.mark.real_dataset
@pytest.mark.parametrize(
    "dataset,archive_filenames,filetypes",
    [
        (
            "severo/LILA",
            ["data/Caltech_Camera_Traps.jsonl.zip"],
            [
                Filetype(extension=".jsonl", count=1, archived_in=".zip"),
            ],
        ),
        (
            "severo/winogavil",
            ["winogavil_images.zip"],
            [
                Filetype(extension=".jpg", count=2044, archived_in=".zip"),
            ],
        ),
    ],
)
def test_get_filetypes_from_archive(
    use_hub_prod_endpoint: pytest.MonkeyPatch,
    dataset: str,
    archive_filenames: list[str],
    filetypes: list[Filetype],
) -> None:
    assert get_filetypes_from_archives(
        dataset=dataset, archive_filenames=archive_filenames, hf_endpoint="https://huggingface.co", hf_token=None
    ) == (filetypes, 1.0)


GetJobRunner = Callable[[str, AppConfig], DatasetFiletypesJobRunner]


@pytest.fixture
def get_job_runner(
    libraries_resource: LibrariesResource,
) -> GetJobRunner:
    def _get_job_runner(
        dataset: str,
        app_config: AppConfig,
    ) -> DatasetFiletypesJobRunner:
        return DatasetFiletypesJobRunner(
            job_info={
                "type": DatasetFiletypesJobRunner.get_job_type(),
                "params": {
                    "dataset": dataset,
                    "revision": REVISION_NAME,
                    "config": None,
                    "split": None,
                },
                "job_id": "job_id",
                "priority": Priority.NORMAL,
                "difficulty": 50,
                "started_at": None,
            },
            app_config=app_config,
            hf_datasets_cache=libraries_resource.hf_datasets_cache,
        )

    return _get_job_runner


@pytest.mark.real_dataset
@pytest.mark.parametrize(
    "dataset,filetypes",
    [
        (
            "severo/LILA",
            [
                Filetype(extension="", count=1),
                Filetype(extension=".py", count=1),
                Filetype(extension=".zip", count=18),
                Filetype(extension=".md", count=1),
                Filetype(extension=".jsonl", count=18, archived_in=".zip"),
            ],
        ),
        (
            "severo/winogavil",
            [
                Filetype(extension="", count=1),
                Filetype(extension=".md", count=1),
                Filetype(extension=".py", count=1),
                Filetype(extension=".csv", count=1),
                Filetype(extension=".zip", count=1),
                Filetype(extension=".jpg", count=2044, archived_in=".zip"),
            ],
        ),
    ],
)
def test_compute(
    app_config_prod: AppConfig,
    use_hub_prod_endpoint: pytest.MonkeyPatch,
    dataset: str,
    filetypes: list[Filetype],
    get_job_runner: GetJobRunner,
) -> None:
    job_runner = get_job_runner(dataset, app_config_prod)
    job_runner.pre_compute()
    response = list(job_runner.compute())[0]
    job_runner.post_compute()
    content = response.content
    assert content["filetypes"] == filetypes
