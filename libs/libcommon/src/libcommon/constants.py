# SPDX-License-Identifier: Apache-2.0
# Copyright 2022 The HuggingFace Authors.


CACHE_COLLECTION_RESPONSES = "cachedResponsesBlue"
CACHE_MIN_DIFFICULTY_INDEX_NAME = "dataset_kind_min_difficulty"
CACHE_MIN_DIFFICULTY_INDEX_FIELDS = ["dataset", "kind"]
# only the few entries that have a min_difficulty: the index stays small
CACHE_MIN_DIFFICULTY_INDEX_FILTER = {"min_difficulty": {"$exists": True}}
CACHE_MONGOENGINE_ALIAS = "cache"
HF_DATASETS_CACHE_APPNAME = "hf_datasets_cache"
PARQUET_METADATA_CACHE_APPNAME = "datasets_server_parquet_metadata"
DESCRIPTIVE_STATISTICS_CACHE_APPNAME = "dataset_viewer_descriptive_statistics"
DUCKDB_INDEX_CACHE_APPNAME = "dataset_viewer_duckdb_index"
DUCKDB_INDEX_JOB_RUNNER_SUBDIRECTORY = "job_runner"
CACHE_METRICS_COLLECTION = "cacheTotalMetric"
TYPE_STATUS_AND_DATASET_STATUS_JOB_COUNTS_COLLECTION = "jobTotalMetric"
WORKER_TYPE_JOB_COUNTS_COLLECTION = "workerTypeJobCounts"
QUEUE_COLLECTION_JOBS = "jobsBlue"
QUEUE_STARTED_JOB_UNICITY_INDEX_NAME = "unicity_id_started"
QUEUE_STARTED_JOB_UNICITY_INDEX_FIELDS = ["unicity_id"]
QUEUE_STARTED_JOB_UNICITY_INDEX_FILTER = {"status": "started"}
QUEUE_NEXT_WAITING_PREVIEW_JOB_INDEX_FIELDS = [
    "priority",
    "status",
    "worker_size",
    "type",
    "namespace",
    "created_at",
    "dataset",
]
QUEUE_NEXT_WAITING_PREVIEW_JOB_INDEX_NAME = "_".join(
    f"{field}_1" for field in QUEUE_NEXT_WAITING_PREVIEW_JOB_INDEX_FIELDS
)
QUEUE_COLLECTION_PAST_JOBS = "pastJobs"
QUEUE_COLLECTION_LOCKS = "locks"
QUEUE_COLLECTION_DATASET_BLOCKAGES = "datasetBlockages"
QUEUE_MONGOENGINE_ALIAS = "queue"
QUEUE_TTL_SECONDS = 600  # 10 minutes
LOCK_TTL_SECONDS_NO_OWNER = 600  # 10 minutes
LOCK_TTL_SECONDS_TO_START_JOB = 600  # 10 minutes
LOCK_TTL_SECONDS_TO_WRITE_ON_GIT_BRANCH = 3600  # 1 hour

DATASET_SEPARATOR = "--"
DEFAULT_DIFFICULTY = 50
DEFAULT_DIFFICULTY_MAX = 100
DEFAULT_DIFFICULTY_MIN = 0
DEFAULT_INPUT_TYPE = "dataset"
DEFAULT_JOB_RUNNER_VERSION = 1
DIFFICULTY_BONUS_BY_FAILED_RUNS = 20
MIN_BYTES_FOR_BONUS_DIFFICULTY = 3_000_000_000
MIN_MAIN_SIZE_FOR_LOW_FAN_OUT = 100_000_000
NUM_FAN_OUT_CHILDREN_WITH_PRIORITY = 5

PROCESSING_STEP_CONFIG_PARQUET_AND_INFO_ROW_GROUP_SIZE_FOR_AUDIO_DATASETS = 100
PROCESSING_STEP_CONFIG_PARQUET_AND_INFO_ROW_GROUP_SIZE_FOR_IMAGE_DATASETS = 100
PROCESSING_STEP_CONFIG_PARQUET_AND_INFO_ROW_GROUP_SIZE_FOR_PDF_DATASETS = 100
PROCESSING_STEP_CONFIG_PARQUET_AND_INFO_ROW_GROUP_SIZE_FOR_BINARY_DATASETS = 100
PROCESSING_STEP_CONFIG_PARQUET_AND_INFO_ROW_GROUP_SIZE_FOR_VIDEO_DATASETS = (
    1000  # we store the URLs anyway, not the actual files
)
PARQUET_REVISION = "refs/convert/parquet"

TAG_NFAA_CONTENT = "not-for-all-audiences"
TAG_NFAA_SYNONYMS = [TAG_NFAA_CONTENT, "nsfw", "porn", "hentai", "inappropriate"]


DEFAULT_MAX_FAILED_RUNS = 3
EXCEEDED_MAXIMUM_MEMORY_ERROR_CODE = "JobManagerExceededMaximumMemoryError"
LARGE_MAX_FAILED_RUNS = 30  # for errors that should not be permanent
PREVIOUS_STEP_STILL_PROCESSING_ERROR_CODE = "PreviousStepStillProcessingError"
MAX_FAILED_RUNS_PER_ERROR_CODE = {
    # default
    "RetryableConfigNamesError": DEFAULT_MAX_FAILED_RUNS,
    "ConnectionError": DEFAULT_MAX_FAILED_RUNS,
    "ExternalServerError": DEFAULT_MAX_FAILED_RUNS,
    "JobManagerCrashedError": DEFAULT_MAX_FAILED_RUNS,
    EXCEEDED_MAXIMUM_MEMORY_ERROR_CODE: DEFAULT_MAX_FAILED_RUNS,
    "StreamingRowsError": DEFAULT_MAX_FAILED_RUNS,
    # "always" retry
    "CreateCommitError": LARGE_MAX_FAILED_RUNS,
    "HfHubError": LARGE_MAX_FAILED_RUNS,
    "LockedDatasetTimeoutError": LARGE_MAX_FAILED_RUNS,
    # a deploy restarts the workers several times a day, whatever the job
    "JobManagerTerminatedError": LARGE_MAX_FAILED_RUNS,
    PREVIOUS_STEP_STILL_PROCESSING_ERROR_CODE: LARGE_MAX_FAILED_RUNS,
}
# The errors that make the backfill-retryable-errors cron select a dataset. PreviousStepStillProcessingError is not a
# failure of the job: the job of the parent creates the job of the child when it finishes. If the parent finished
# before the error of the child, no job of the parent creates it again: only the full backfill cron retries the child.
ERROR_CODES_TO_RETRY = [
    error_code
    for error_code in MAX_FAILED_RUNS_PER_ERROR_CODE
    if error_code != PREVIOUS_STEP_STILL_PROCESSING_ERROR_CODE
]

# Arrays are not immutable, we have to take care of not modifying them
# Anyway: in all this file, we allow constant reassignment (no use of Final)
CONFIG_HAS_VIEWER_KIND = "config-size"
CONFIG_INFO_KIND = "config-info"
CONFIG_PARQUET_METADATA_KIND = "config-parquet-metadata"
CONFIG_SPLIT_NAMES_KIND = "config-split-names"
DATASET_CONFIG_NAMES_KIND = "dataset-config-names"
DATASET_INFO_KIND = "dataset-info"
SPLIT_HAS_PREVIEW_KIND = "split-first-rows"
SPLIT_HAS_STATISTICS_KIND = "split-descriptive-statistics"

# (parent, child) steps on the path to a first preview: the first child keeps its parent's queue place
# (created_at) instead of joining the back, so a preview waits in line once. Re-runs from other parents
# (e.g. config-info, config-parquet-metadata) join the back as before.
# In a fan-out (one job per config, or per split), only the first NUM_FAN_OUT_CHILDREN_WITH_PRIORITY children get the
# priority of the plan: the other ones are LOW. The Hub lists all the configs in its config selector, so a dataset with
# a few configs gets them all. When the main branch of the dataset is known to hold at least
# MIN_MAIN_SIZE_FOR_LOW_FAN_OUT, only the first child gets the priority: its jobs are long. dataset-config-names lists the default config first, and the splits are ordered as the
# Hub orders them (order_split_names in orchestrator.py), so the Hub gets the preview of the config and the split it
# shows.
# The Hub shows a preview once both split-first-rows and dataset-split-names (its /splits?dataset= call) exist.
PREVIEW_PATH = {
    ("dataset-init", DATASET_CONFIG_NAMES_KIND),
    (DATASET_CONFIG_NAMES_KIND, CONFIG_SPLIT_NAMES_KIND),
    (CONFIG_SPLIT_NAMES_KIND, SPLIT_HAS_PREVIEW_KIND),
    (CONFIG_SPLIT_NAMES_KIND, "dataset-split-names"),
}
PREVIEW_JOB_TYPES = sorted({step for pair in PREVIEW_PATH for step in pair})

ROW_IDX_COLUMN = "__hf_index_id"
HF_FTS_SCORE = "__hf_fts_score"
CROISSANT_MAX_CONFIGS = 100
LOADING_METHODS_MAX_CONFIGS = 100
MAX_NUM_ROWS_PER_PAGE = 100
MAX_COLUMN_NAME_LENGTH = 500

LONG_DURATION_PROMETHEUS_HISTOGRAM_BUCKETS = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.075,
    0.1,
    0.25,
    0.5,
    0.75,
    1.0,
    2.5,
    5.0,
    7.5,
    10.0,
    25.0,
    50.0,
    75.0,
    100.0,
    250.0,
    500.0,
    750.0,
    1000.0,
    2500.0,
    5000.0,
    float("inf"),
)
TIME_TO_FIRST_PREVIEW_PROMETHEUS_HISTOGRAM_BUCKETS = (
    10.0,
    30.0,
    60.0,
    90.0,
    120.0,
    180.0,
    300.0,
    600.0,
    900.0,
    1800.0,
    3600.0,
    7200.0,
    21600.0,
    86400.0,
    float("inf"),
)

YAML_FIELDS_TO_CHECK = ["dataset_info", "configs", "viewer", "language"]
