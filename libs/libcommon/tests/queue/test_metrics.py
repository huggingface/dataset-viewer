# SPDX-License-Identifier: Apache-2.0
# Copyright 2024 The HuggingFace Authors.

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from libcommon.dtos import Status, WorkerSize
from libcommon.queue.metrics import JobTotalMetricDocument, WorkerSizeJobsCountDocument, increase_metric
from libcommon.resources import QueueMongoResource


@pytest.fixture(autouse=True)
def queue_mongo_resource_autouse(queue_mongo_resource: QueueMongoResource) -> QueueMongoResource:
    return queue_mongo_resource


def test_increase_metric_when_several_workers_create_it() -> None:
    # the metrics collector deletes the metrics at zero, and the workers then create them again at the same time: the
    # upsert that loses the race raised a duplicate key error, which stopped the worker loop
    workers = 8
    barrier = Barrier(workers)

    def increase() -> None:
        barrier.wait()
        increase_metric(dataset="dataset", job_type="job_type", status=Status.WAITING, difficulty=50)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        for _ in range(20):
            JobTotalMetricDocument._get_collection().delete_many({})
            WorkerSizeJobsCountDocument._get_collection().delete_many({})
            for future in [executor.submit(increase) for _ in range(workers)]:
                future.result()
            assert JobTotalMetricDocument.objects(job_type="job_type", status=Status.WAITING).get().total == workers
            assert WorkerSizeJobsCountDocument.objects(worker_size=WorkerSize.medium).get().jobs_count == workers
