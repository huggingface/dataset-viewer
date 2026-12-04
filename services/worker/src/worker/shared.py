# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The HuggingFace Authors.

# The executor process imports this module: keep the job runners and their libraries out of it, they would double the
# memory of the executor.

from datetime import datetime
from typing import NotRequired, Optional, TypedDict

from libcommon.dtos import JobInfo

# the jobs of these datasets get this many times the maximum duration
MAX_JOB_DURATION_COEFFICIENTS = {"cerebras/SlimPajama-627B": 10}


def get_max_job_duration_seconds(job_info: JobInfo, max_job_duration_seconds: float) -> float:
    return MAX_JOB_DURATION_COEFFICIENTS.get(job_info["params"]["dataset"], 1) * max_job_duration_seconds


class WorkerState(TypedDict):
    current_job_info: Optional[JobInfo]
    last_updated: datetime
    # the job saved its results in the cache: it only has to be finished
    results_saved: NotRequired[bool]
