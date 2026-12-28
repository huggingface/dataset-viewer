# SPDX-License-Identifier: Apache-2.0
# Copyright 2022 The HuggingFace Authors.
import os
import tempfile

from libcommon.log import init_logging
from libcommon.resources import CacheMongoResource, QueueMongoResource

from worker.config import AppConfig
from worker.executor import WorkerExecutor

WORKER_STATE_FILE_NAME = "worker_state.json"


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp_dir:
        state_file_path = os.path.join(tmp_dir, WORKER_STATE_FILE_NAME)
        os.environ["WORKER_STATE_FILE_PATH"] = state_file_path

        app_config = AppConfig.from_env()

        init_logging(level=app_config.log.level)
        # ^ set first to have logs as soon as possible

        with (
            CacheMongoResource(
                database=app_config.cache.mongo_database, host=app_config.cache.mongo_url
            ) as cache_resource,
            QueueMongoResource(
                database=app_config.queue.mongo_database, host=app_config.queue.mongo_url
            ) as queue_resource,
        ):
            if not cache_resource.is_available():
                raise RuntimeError("The connection to the cache database could not be established. Exiting.")
            if not queue_resource.is_available():
                raise RuntimeError("The connection to the queue database could not be established. Exiting.")

            worker_executor = WorkerExecutor(app_config=app_config, state_file_path=state_file_path)
            worker_executor.start()
