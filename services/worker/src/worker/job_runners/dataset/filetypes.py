# SPDX-License-Identifier: Apache-2.0
# Copyright 2022 The HuggingFace Authors.

import logging
import posixpath
import random
import threading
import zipfile
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Optional

from fsspec import AbstractFileSystem
from huggingface_hub import HfFileSystem
from huggingface_hub.hf_api import HfApi, RepoSibling
from huggingface_hub.utils import RepositoryNotFoundError
from libcommon.exceptions import DatasetNotFoundError

from worker.dtos import DatasetFiletypesResponse, Filetype, JobResult
from worker.job_runners.dataset.dataset_job_runner import DatasetJobRunnerWithDatasetsCache
from worker.utils import FileExtensionTuple, get_file_extension


def extension_to_filetype(file_extension_tuple: FileExtensionTuple, count: int) -> Filetype:
    if file_extension_tuple[1]:
        return Filetype(extension=file_extension_tuple[0], count=count, compressed_in=file_extension_tuple[1])
    return Filetype(extension=file_extension_tuple[0], count=count)


def get_filetypes(siblings: list[RepoSibling]) -> list[Filetype]:
    # count by extension

    counter = Counter[FileExtensionTuple](
        t for sibling in siblings for t in get_file_extension(sibling.rfilename).get_tuples()
    )

    return [extension_to_filetype(k, v) for k, v in counter.items()]


# Listing the archives must never take the whole job to the 40-minute maximum duration: after this budget, the
# job estimates the counts from the archives listed so far, and sets the progress to the share of archives listed.
ARCHIVES_LISTING_TIME_BUDGET_SECONDS = 300
ARCHIVES_LISTING_MAX_WORKERS = 8
# One range request at the end of the archive gets the end of central directory record and, most of the time, the
# whole central directory. Larger central directories are completed with more range requests.
ARCHIVE_TAIL_BYTES = 1024 * 1024


def is_hidden(member_name: str) -> bool:
    # same rule as datasets.utils.file_utils.FilesIterable, which skips hidden files and directories
    return any(part.startswith((".", "__")) for part in member_name.split("/"))


def get_counter_from_archive(
    fs: AbstractFileSystem, path: str, info_lock: threading.Lock
) -> Counter[FileExtensionTuple]:
    archived_in = get_file_extension(path, recursive=False, clean=False).extension
    # the first call lists the parent directory and caches it: serialize the calls so that the threads don't all list it
    with info_lock:
        size = fs.size(path)
    with fs.open(path, "rb", block_size=ARCHIVE_TAIL_BYTES, cache_type="bytes", size=size) as f:
        f.seek(max(0, size - ARCHIVE_TAIL_BYTES))
        f.read(ARCHIVE_TAIL_BYTES)
        # zipfile only reads the end of central directory record and the central directory
        members = zipfile.ZipFile(f).infolist()
    return Counter[FileExtensionTuple](
        (get_file_extension(posixpath.basename(member.filename), recursive=False, clean=False).extension, archived_in)
        for member in members
        if not member.is_dir() and not is_hidden(member.filename)
    )


def count_extensions_in_archives(
    fs: AbstractFileSystem,
    paths: list[str],
    max_workers: int = ARCHIVES_LISTING_MAX_WORKERS,
    time_budget_seconds: float = ARCHIVES_LISTING_TIME_BUDGET_SECONDS,
) -> tuple[Counter[FileExtensionTuple], int]:
    info_lock = threading.Lock()
    executor = ThreadPoolExecutor(max_workers=max_workers)
    try:
        futures = [executor.submit(get_counter_from_archive, fs, path, info_lock) for path in paths]
        done, not_done = wait(futures, timeout=time_budget_seconds)
    finally:
        executor.shutdown(wait=False, cancel_futures=True)
    if not_done:
        logging.warning(
            f"Listed {len(done)} of {len(paths)} archives in {time_budget_seconds}s. "
            "The file types are estimated from the archives listed so far."
        )
    counter = Counter[FileExtensionTuple]()
    for future in futures:
        if future in done:
            counter.update(future.result())
    return counter, len(done)


def get_filetypes_from_archives(
    dataset: str,
    archive_filenames: list[str],
    hf_endpoint: str,
    hf_token: Optional[str] = None,
    revision: Optional[str] = None,
) -> tuple[list[Filetype], float]:
    if not archive_filenames:
        return [], 1.0
    fs = HfFileSystem(endpoint=hf_endpoint, token=hf_token, skip_instance_cache=True)
    repo_path = f"datasets/{dataset}@{revision}" if revision else f"datasets/{dataset}"
    paths = [f"{repo_path}/{archive_filename}" for archive_filename in archive_filenames]
    # after the time budget, the archives listed are a random sample of all the archives (not only the first
    # directories), and their counts are scaled up to estimate the counts of all the archives
    random.Random(dataset).shuffle(paths)  # nosec B311
    counter, num_listed = count_extensions_in_archives(fs=fs, paths=paths)
    scale = len(paths) / num_listed if num_listed else 0
    filetypes = [
        Filetype(extension=extension, count=round(v * scale), archived_in=archived_in)
        if archived_in
        else Filetype(extension=extension, count=round(v * scale))
        for (extension, archived_in), v in counter.items()
    ]
    return filetypes, num_listed / len(archive_filenames)


def compute_filetypes_response(
    dataset: str,
    hf_endpoint: str,
    hf_token: Optional[str] = None,
) -> tuple[DatasetFiletypesResponse, float]:
    """
    Get the response of 'dataset-filetypes' for one specific dataset on huggingface.co.
    It is assumed that the dataset exists and can be accessed using the token.

    Args:
        dataset (`str`):
            A namespace (user or an organization) and a repo name separated by a `/`.
        hf_token (`str`, *optional*):
            An authentication token (See https://huggingface.co/settings/token)

    Raises:
        [~`huggingface_hub.utils.RepositoryNotFoundError`]:
            If repository is not found (error 404): wrong repo_id/repo_type, private
            but not authenticated or repo does not exist.

    Returns:
        `tuple[DatasetFiletypesResponse, float]`: An object with the files count for each extension, and the
          progress: the share of the zip archives listed within the time budget.
    """
    logging.info(f"compute 'dataset-filetypes' for {dataset=}")

    # get the list of files
    try:
        info = HfApi(endpoint=hf_endpoint, token=hf_token).dataset_info(dataset)
    except RepositoryNotFoundError as err:
        raise DatasetNotFoundError(f"Cannot get the dataset info for {dataset=}") from err

    # get file types count
    filetypes = get_filetypes(info.siblings or [])

    # look into the zip archives to get the file types
    SUPPORTED_ARCHIVE_EXTENSIONS = [".zip"]
    archive_filenames = [
        sibling.rfilename
        for sibling in (info.siblings or [])
        if get_file_extension(sibling.rfilename, recursive=False, clean=False).extension
        in SUPPORTED_ARCHIVE_EXTENSIONS
    ]
    filetypes_from_archives, progress = get_filetypes_from_archives(
        dataset=dataset,
        archive_filenames=archive_filenames,
        hf_endpoint=hf_endpoint,
        hf_token=hf_token,
        revision=info.sha,
    )

    return DatasetFiletypesResponse(filetypes=filetypes + filetypes_from_archives), progress


class DatasetFiletypesJobRunner(DatasetJobRunnerWithDatasetsCache):
    @staticmethod
    def get_job_type() -> str:
        return "dataset-filetypes"

    def compute(self) -> Iterator[JobResult]:
        response_content, progress = compute_filetypes_response(
            dataset=self.dataset,
            hf_endpoint=self.app_config.common.hf_endpoint,
            hf_token=self.app_config.common.hf_token,
        )
        yield JobResult(response_content, progress=progress)
