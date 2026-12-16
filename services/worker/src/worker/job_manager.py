# SPDX-License-Identifier: Apache-2.0
# Copyright 2022 The HuggingFace Authors.

import logging
from collections.abc import Iterator
from http import HTTPStatus
from typing import Optional
from uuid import uuid4

from bson.errors import InvalidDocument
from libcommon.config import CommonConfig
from libcommon.constants import MAX_FAILED_RUNS_PER_ERROR_CODE
from libcommon.dtos import CachedJob, JobInfo, JobParams, JobResult, Priority
from libcommon.exceptions import (
    CustomError,
    DatasetNotFoundError,
    HfHubError,
    JobManagerCrashedError,
    JobManagerExceededMaximumDurationError,
    JobManagerExceededMaximumMemoryError,
    JobManagerTerminatedError,
    PreviousStepStillProcessingError,
    ResponseNotStorableError,
    TooBigContentError,
    UnexpectedError,
)
from libcommon.orchestrator import finish_job, get_failed_runs, get_shortcut_job_key, save_job_result
from libcommon.processing_graph import ProcessingStepDoesNotExist, processing_graph
from libcommon.prometheus import StepProfiler
from libcommon.simple_cache import (
    CachedArtifactError,
    CachedArtifactNotFoundError,
)
from libcommon.utils import get_duration_or_none, json_dumps
from mongoengine.errors import OperationError

from worker.config import AppConfig, WorkerConfig
from worker.dtos import ShortcutJobResult
from worker.job_runner import JobRunner
from worker.shared import is_transient_network_error

# the server refuses a document over 16 MiB that the driver lets through: the command limit is 16 MiB + 16 KiB
DOCUMENT_TOO_LARGE_ERROR_CODES = (10334, 17419, 17420)


class JobManager:
    """
    A job manager is a class that handles a job runner compute, for a specific processing step.

    Args:
        job_info (`JobInfo`):
            The job to process. It contains the job_id, the job type, the dataset, the revision, the config,
            the split and the priority level.
        app_config (`AppConfig`):
            The app config.
        job_runner (`JobRunner`):
            The job runner to use.
    """

    job_id: str
    job_params: JobParams
    priority: Priority
    worker_config: WorkerConfig
    common_config: CommonConfig
    job_runner: Optional[JobRunner]
    job_runner_version: int

    def __init__(
        self,
        job_info: JobInfo,
        app_config: AppConfig,
        job_runner: Optional[JobRunner] = None,
    ) -> None:
        self.job_info = job_info
        self.job_type = job_info["type"]
        self.job_id = job_info["job_id"]
        self.priority = job_info["priority"]
        self.job_params = job_info["params"]
        self.common_config = app_config.common
        self.worker_config = app_config.worker
        self.job_runner = job_runner
        self.job_runner_version = processing_graph.get_processing_step_by_job_type(self.job_type).job_runner_version
        self.shortcut_jobs_by_key: dict[str, CachedJob] = {}
        self._failed_runs: Optional[int] = None
        self.setup()

    def setup(self) -> None:
        if self.job_runner is None:
            return
        job_type = self.job_runner.get_job_type()
        if self.job_type != job_type:
            raise ValueError(
                f"The submitted job type is {self.job_type}, but the job manager only processes {job_type}"
            )

    @property
    def runner(self) -> JobRunner:
        # the executor creates its job managers without a job runner: it only saves errors and finishes jobs
        if self.job_runner is None:
            raise ValueError("This job manager has no job runner: it can't compute the job.")
        return self.job_runner

    @property
    def failed_runs(self) -> int:
        if self._failed_runs is None:
            with StepProfiler("job_manager", "get_failed_runs"):
                self._failed_runs = get_failed_runs(self.job_info)
        return self._failed_runs

    def __str__(self) -> str:
        return f"JobManager(job_id={self.job_id} dataset={self.job_params['dataset']} job_info={self.job_info}"

    def log(self, level: int, msg: str) -> None:
        logging.log(level=level, msg=f"[{self.job_type}] {msg}")

    def debug(self, msg: str) -> None:
        self.log(level=logging.DEBUG, msg=msg)

    def info(self, msg: str) -> None:
        self.log(level=logging.INFO, msg=msg)

    def warning(self, msg: str) -> None:
        self.log(level=logging.WARNING, msg=msg)

    def exception(self, msg: str) -> None:
        self.log(level=logging.ERROR, msg=msg)

    def critical(self, msg: str) -> None:
        self.log(level=logging.CRITICAL, msg=msg)

    def run_job(self) -> Iterator[JobResult]:
        job_result: Optional[JobResult] = None
        # the shortcut entries are children of the job's entry: saved before it, they would be older than their parent,
        # and the backfill would compute them again
        shortcut_job_results: list[JobResult] = []
        try:
            self.runner.validate()
            for job_result in self.process():
                if job_result["job_info"]["job_id"] == self.job_id:
                    yield job_result
                else:
                    shortcut_job_results.append(job_result)
            yield from shortcut_job_results
        except Exception:
            if job_result is None:
                yield {
                    "job_info": self.job_info,
                    "job_runner_version": self.job_runner_version,
                    "is_success": False,
                    "output": None,
                    "duration": get_duration_or_none(self.job_info["started_at"]),
                }
                self.debug(f"job output with ERROR - {self}")

    def save_job_result(self, job_result: JobResult) -> None:
        try:
            first_job_created_at = save_job_result(job_result=job_result, failed_runs=self.failed_runs)
        # OverflowError: BSON only stores integers of up to 8 bytes
        except (InvalidDocument, OverflowError, OperationError) as err:
            if (
                isinstance(err, OperationError)
                and getattr(err.__context__, "code", None) not in DOCUMENT_TOO_LARGE_ERROR_CODES
            ):
                raise
            # the message of the exception can contain the content
            self.warning(f"the response of {job_result['job_info']} could not be stored ({type(err).__name__})")
            error = ResponseNotStorableError("The response could not be stored in the cache.")
            first_job_created_at = save_job_result(
                job_result={
                    "job_info": job_result["job_info"],
                    "job_runner_version": job_result["job_runner_version"],
                    "is_success": False,
                    "output": {
                        "content": dict(error.as_response()),
                        "http_status": error.status_code,
                        "error_code": error.code,
                        "details": dict(error.as_response_with_cause()),
                        "progress": None,
                    },
                    "duration": job_result["duration"],
                },
                failed_runs=self.failed_runs,
            )
        # finish() plans the children from the job info: give them the start kept on the entry, not a retry's
        if job_result["job_info"]["job_id"] == self.job_id:
            self.job_info["first_job_created_at"] = first_job_created_at

    def finish(self) -> None:
        finish_job(job_info=self.job_info, shortcut_jobs_by_key=self.shortcut_jobs_by_key)

    def process(
        self,
    ) -> Iterator[JobResult]:
        self.info(f"compute {self}")
        started_at = self.job_info["started_at"]
        try:
            try:
                self.runner.pre_compute()
                for job_result in self.runner.compute():
                    content = job_result.content

                    # Validate content size
                    if len(json_dumps(content)) > self.worker_config.content_max_bytes:
                        raise TooBigContentError(
                            "The computed response content exceeds the supported size in bytes"
                            f" ({self.worker_config.content_max_bytes})."
                        )
                    if isinstance(job_result, ShortcutJobResult):
                        # use a dict in case it updates the same job multiple times
                        self.shortcut_jobs_by_key[get_shortcut_job_key(job_result.job)] = job_result.job
                        job_info = JobInfo(
                            job_id=self.job_id + "-shortcut-" + str(uuid4()),
                            type=job_result.job["kind"],
                            params={
                                "dataset": job_result.job["dataset"],
                                "revision": self.job_info["params"]["revision"],
                                "config": job_result.job["config"],
                                "split": job_result.job["split"],
                            },
                            priority=self.job_info["priority"],
                            difficulty=self.job_info["difficulty"],
                            started_at=self.job_info["started_at"],
                            created_at=self.job_info.get("created_at"),
                            first_job_created_at=self.job_info.get("first_job_created_at"),
                        )
                        try:
                            processing_step = processing_graph.get_processing_step_by_job_type(job_result.job["kind"])
                            job_runner_version = processing_step.job_runner_version
                        except ProcessingStepDoesNotExist as shortcut_e:
                            raise ValueError(
                                f"Processing step for job type {job_info['type']} does not exist"
                            ) from shortcut_e
                    else:
                        job_info = self.job_info
                        job_runner_version = self.job_runner_version
                    yield {
                        "job_info": job_info,
                        "job_runner_version": job_runner_version,
                        "is_success": True,
                        "output": {
                            "content": content,
                            "http_status": HTTPStatus.OK,
                            "error_code": None,
                            "details": None,
                            "progress": job_result.progress,
                        },
                        "duration": get_duration_or_none(started_at),
                    }
            except CachedArtifactNotFoundError as err:
                raise PreviousStepStillProcessingError(
                    message="The previous steps are still being processed", cause=err
                )
            finally:
                # ensure the post_compute hook is called even if the compute raises an exception
                self.runner.post_compute()
            self.debug(
                f"dataset={self.job_params['dataset']} revision={self.job_params['revision']} job_info={self.job_info}"
                " is valid"
            )
        except DatasetNotFoundError:
            # To avoid filling the cache, we don't save this error. Otherwise, DoS is possible.
            self.debug(f"the dataset={self.job_params['dataset']} could not be found, don't update the cache")
            yield {
                "job_info": self.job_info,
                "job_runner_version": self.job_runner_version,
                "is_success": False,
                "output": None,
                "duration": get_duration_or_none(started_at),
            }
        except CachedArtifactError as err:
            # A previous step (cached artifact required by the job runner) is an error. We copy the cached entry,
            # so that users can see the underlying error (they are not interested in the internals of the graph).
            # We add an entry to details: "copied_from_artifact", with its identification details, to have a chance
            # to debug if needed.
            self.debug(f"response for job_info={self.job_info} had an error from a previous step")
            yield {
                "job_info": self.job_info,
                "job_runner_version": self.job_runner_version,
                "is_success": False,
                "output": {
                    "content": err.cache_entry_with_details["content"],
                    "http_status": err.cache_entry_with_details["http_status"],
                    "error_code": err.cache_entry_with_details["error_code"],
                    "details": err.enhanced_details,
                    "progress": None,
                },
                "duration": get_duration_or_none(started_at),
            }
        except Exception as err:
            e = err if isinstance(err, CustomError) else UnexpectedError(str(err), err)
            if (
                e.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
                and e.code not in MAX_FAILED_RUNS_PER_ERROR_CODE
                and is_transient_network_error(err)
            ):
                # the job runners wrap the errors of their steps: a network error would be cached for good
                e = HfHubError(str(err), err)
            self.debug(f"response for job_info={self.job_info} had an error")
            yield {
                "job_info": self.job_info,
                "job_runner_version": self.job_runner_version,
                "is_success": False,
                "output": {
                    "content": dict(e.as_response()),
                    "http_status": e.status_code,
                    "error_code": e.code,
                    "details": dict(e.as_response_with_cause()),
                    "progress": None,
                },
                "duration": get_duration_or_none(started_at),
            }

    def set_stuck(self, message: str, reason: str, cause: Optional[BaseException] = None) -> None:
        self.save_error(JobManagerCrashedError(message=message, cause=cause), reason=f"'{reason}'")

    def set_terminated(self) -> None:
        self.save_error(
            JobManagerTerminatedError(
                message="The worker was restarted while running this job. The job will be retried later."
            ),
            reason="terminated",
        )

    def set_exceeded_maximum_memory(self) -> None:
        self.save_error(
            JobManagerExceededMaximumMemoryError(
                message="Job manager was killed while running this job (job exceeded maximum memory)."
            ),
            reason="exceeded maximum memory",
        )

    def set_exceeded_maximum_duration(self) -> None:
        self.save_error(
            JobManagerExceededMaximumDurationError(
                message="Job manager was killed while running this job (job exceeded maximum duration)."
            ),
            reason="exceeded maximum duration",
        )

    def save_error(self, error: CustomError, reason: str) -> None:
        self.info(
            "response for"
            f" dataset={self.job_params['dataset']} revision={self.job_params['revision']} job_info={self.job_info}"
            f" had an error ({reason})"
        )
        self.save_job_result(
            job_result={
                "job_info": self.job_info,
                "job_runner_version": self.job_runner_version,
                "is_success": False,
                "output": {
                    "content": dict(error.as_response()),
                    "http_status": error.status_code,
                    "error_code": error.code,
                    "details": dict(error.as_response_with_cause()),
                    "progress": None,
                },
                "duration": get_duration_or_none(self.job_info["started_at"]),
            }
        )
        self.finish()
