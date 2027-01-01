import logging
import os
import tempfile
from pathlib import Path
from textwrap import dedent
from typing import Any, Literal, Optional

import duckdb
import polars as pl
import pyarrow.parquet as pq
from datasets.features.features import (
    Features,
    FeatureType,
    Json,
    Translation,
    TranslationVariableLanguages,
    Value,
    _visit,
)
from huggingface_hub.repocard_data import DatasetCardData

from libcommon.constants import ROW_IDX_COLUMN
from libcommon.parquet_utils import is_list_pa_type
from libcommon.statistics_utils import (
    STRING_DTYPES,
    AudioColumn,
    ImageColumn,
    ListColumn,
    StringColumn,
    VideoColumn,
)
from libcommon.utils import thread_map

DISABLED_DUCKDB_REF_BRANCH_DATASET_NAME_PATTERNS = ["*"]  # all datasets
DISABLED_DUCKDB_REF_BRANCH_USER_OR_ORG_NAME_MIN_LENGTH = 10  # TODO: remove since enabled for "*"

DATASET_TYPE = "dataset"
DEFAULT_STEMMER = "none"  # Exact word matches
DUCKDB_DEFAULT_INDEX_FILENAME = "index.duckdb"
DUCKDB_DEFAULT_PARTIAL_INDEX_FILENAME = "partial-index.duckdb"

ATTACH_DATABASE = "ATTACH {database} as db; USE db;"
ATTACH_READ_ONLY_DATABASE = "ATTACH IF NOT EXISTS {database} as db (READ_ONLY); USE db;"
ATTACH_JOB_AGGREGATION_DATABASE = "ATTACH {database} as tmp;"
ATTACH_READ_ONLY_JOB_AGGREGATION_DATABASE = "ATTACH IF NOT EXISTS {database} as tmp (READ_ONLY);"
ATTACH_SUBPROCESS_JOB_DATABASE = "ATTACH {database} as tmp_{rank}_{field_id};"
ATTACH_READ_ONLY_SUBPROCESS_JOB_DATABASE = "ATTACH IF NOT EXISTS {database} as tmp_{rank}_{field_id} (READ_ONLY);"
LOAD_FTS_COMMAND = "LOAD 'fts';"
DISABLE_EXTERNAL_ACCESS_COMMAND = "SET enable_external_access=false;"
SET_ALLOWED_PATHS_COMMAND = "SET allowed_paths={allowed_paths};"
LOCK_CONFIG_COMMAND = "SET lock_configuration=true;"
# By default each DuckDB connection takes one thread per CPU and 80% of the memory, and the search service opens many at
# once: cap them, and let DuckDB spill to disk past the memory cap (the tokenize jobs already run in parallel)
# async_threads (the I/O threads) is 4 per CPU by default, whatever the threads setting: 256 per connection on a search pod
DUCKDB_BUILD_CONFIG = {"threads": 8, "async_threads": 8, "memory_limit": "16GB"}
DUCKDB_TOKENIZE_CONFIG = {"threads": 1, "async_threads": 1, "memory_limit": "2GB"}
DUCKDB_TOKENIZE_JOBS = 8  # tokenize jobs run at once: 8 x 2GB keeps a build within its 16GB, like the other phases
# the queries run in the threads of the request limiter, 40 per worker: with 64 threads each, 8 of them took 1,000 threads
# and were slower than with 4. The memory cap only stops the outliers: a search that returns big rows cannot spill, and
# needs about 6 GB on some datasets
DUCKDB_QUERY_CONFIG = {"threads": 4, "async_threads": 4, "memory_limit": "16GB"}
SET_EXTENSIONS_DIRECTORY_COMMAND = "SET extension_directory={directory};"

CREATE_INDEX_COMMAND = (
    f"PRAGMA create_fts_index('data', '{ROW_IDX_COLUMN}', {{columns}}, stemmer='{{stemmer}}', overwrite=1);"
)
# union_by_name: the parquet files of a split can have different schemas (a column missing from one file, a string column
# that is all null in another), which DuckDB refuses when it reads them by position
CREATE_TABLE_COMMAND_FROM_LIST_OF_PARQUET_FILES = (
    "CREATE OR REPLACE TABLE data AS SELECT {columns} FROM read_parquet({source}, union_by_name=true);"
)
CREATE_TRANSFORMED_DF_TABLE_COMMAND = "CREATE TABLE transformed_df_table AS (SELECT * FROM transformed_df);"
CREATE_TABLE_JOIN_WITH_TRANSFORMED_DATA_COMMAND_FROM_LIST_OF_PARQUET_FILES = """
    CREATE OR REPLACE TABLE data AS
    SELECT {columns}, transformed_df_table.* FROM read_parquet({source}, union_by_name=true)
    POSITIONAL JOIN transformed_df_table;
"""
CREATE_SEQUENCE_COMMAND = "CREATE OR REPLACE SEQUENCE serial START 0 MINVALUE 0;"
ALTER_TABLE_BY_ADDING_SEQUENCE_COLUMN = (
    f"ALTER TABLE data ADD COLUMN {ROW_IDX_COLUMN} BIGINT DEFAULT nextval('serial');"
)
CREATE_INDEX_ID_COLUMN_COMMANDS = CREATE_SEQUENCE_COMMAND + ALTER_TABLE_BY_ADDING_SEQUENCE_COLUMN
REPO_TYPE = "dataset"
# Only some languages are supported, see: https://duckdb.org/docs/extensions/full_text_search.html#pragma-create_fts_index
STEMMER_MAPPING = {
    # Stemmer : ["value ISO 639-1", "value ISO 639-2/3"]
    "arabic": ["ar", "ara"],
    "basque": ["eu", "eus"],
    "catalan": ["ca", "cat"],
    "danish": ["da", "dan"],
    "dutch": ["nl", "nld"],
    "english": ["en", "eng"],
    "finnish": ["fi", "fin"],
    "french": ["fr", "fra"],
    "german": ["de", "deu"],
    "greek": ["el", "ell"],
    "hindi": ["hi", "hin"],
    "hungarian": ["hu", "hun"],
    "indonesian": ["id", "ind"],
    "irish": ["ga", "gle"],
    "italian": ["it", "ita"],
    "lithuanian": ["lt", "lit"],
    "nepali": ["ne", "nep"],
    "norwegian": ["no", "nor"],
    "portuguese": ["pt", "por"],
    "romanian": ["ro", "ron"],
    "russian": ["ru", "rus"],
    "serbian": ["sr", "srp"],
    "spanish": ["es", "spa"],
    "swedish": ["sv", "swe"],
    "tamil": ["ta", "tam"],
    "turkish": ["tr", "tur"],
}

LengthDtype = Literal["string", "list"]


def get_indexable_columns(features: Features) -> list[str]:
    indexable_columns: list[str] = []
    for column, feature in features.items():
        indexable = False

        def check_indexable(feature: FeatureType) -> None:
            nonlocal indexable
            if isinstance(feature, Value) and feature.dtype in STRING_DTYPES:
                indexable = True
            elif isinstance(feature, (Translation, TranslationVariableLanguages, Json)):
                indexable = True

        _visit(feature, check_indexable)
        if indexable:
            indexable_columns.append(column)
    return indexable_columns


def get_monolingual_stemmer(card_data: Optional[DatasetCardData]) -> str:
    if card_data is None:
        return DEFAULT_STEMMER
    all_languages = card_data["language"]
    if isinstance(all_languages, list) and len(all_languages) == 1:
        first_language = all_languages[0]
    elif isinstance(all_languages, str):
        first_language = all_languages
    else:
        return DEFAULT_STEMMER

    return next((language for language, codes in STEMMER_MAPPING.items() if first_language in codes), DEFAULT_STEMMER)


def compute_length_column(
    parquet_paths: list[Path],
    column_name: str,
    target_df: Optional[pl.DataFrame],
    dtype: LengthDtype,
) -> pl.DataFrame:
    column_class = ListColumn if dtype == "list" else StringColumn
    df = pl.read_parquet(parquet_paths, columns=[column_name], missing_columns="insert")
    lengths_column_name = f"{column_name}.length"
    lengths_df: pl.DataFrame = column_class(feature_name=column_name).compute_transformed_data(df)
    if target_df is None:
        return lengths_df.select(pl.col(lengths_column_name))

    target_df.insert_column(target_df.shape[1], lengths_df[lengths_column_name])
    return target_df


def compute_audio_duration_column(
    parquet_paths: list[Path],
    column_name: str,
    target_df: Optional[pl.DataFrame],
    hf_token: Optional[str],
    repo_id: str,
    hash: str,
) -> pl.DataFrame:
    duration_column_name = f"{column_name}.duration"
    column = AudioColumn(feature_name=column_name, hf_token=hf_token, repo_id=repo_id, hash=hash)
    durations = column.compute_transformed_data(parquet_paths, column.get_duration)
    duration_df = pl.from_dict({duration_column_name: durations})
    if target_df is None:
        return duration_df
    target_df.insert_column(target_df.shape[1], duration_df[duration_column_name])
    return target_df


def compute_video_duration_column(
    parquet_paths: list[Path],
    column_name: str,
    target_df: Optional[pl.DataFrame],
    hf_token: Optional[str],
    repo_id: str,
    hash: str,
) -> pl.DataFrame:
    duration_column_name = f"{column_name}.duration"
    column = VideoColumn(feature_name=column_name, hf_token=hf_token, repo_id=repo_id, hash=hash)
    durations = column.compute_transformed_data(parquet_paths, column.get_duration)
    duration_df = pl.from_dict({duration_column_name: durations})
    if target_df is None:
        return duration_df
    target_df.insert_column(target_df.shape[1], duration_df[duration_column_name])
    return target_df


def compute_image_width_height_column(
    parquet_paths: list[Path],
    column_name: str,
    target_df: Optional[pl.DataFrame],
    hf_token: Optional[str],
    repo_id: str,
    hash: str,
) -> pl.DataFrame:
    column = ImageColumn(feature_name=column_name, hf_token=hf_token, repo_id=repo_id, hash=hash)
    shapes = column.compute_transformed_data(parquet_paths, column.get_shape)
    widths, heights = list(zip(*shapes))
    width_column_name, height_column_name = f"{column_name}.width", f"{column_name}.height"
    shapes_df = pl.from_dict({width_column_name: widths, height_column_name: heights})
    if target_df is None:
        return shapes_df
    target_df.insert_column(target_df.shape[1], shapes_df[width_column_name])
    target_df.insert_column(target_df.shape[1], shapes_df[height_column_name])
    return target_df


def compute_transformed_data(
    parquet_paths: list[Path],
    features: dict[str, Any],
    hf_token: Optional[str],
    repo_id: str,
    hash: str,
) -> Optional[pl.DataFrame]:
    transformed_df = None
    first_parquet_schema = pq.read_schema(parquet_paths[0])
    for feature_name, feature in features.items():
        if isinstance(feature, list) or (
            isinstance(feature, dict) and feature.get("_type") in ("LargeList", "List", "Sequence")
        ):
            if is_list_pa_type(first_parquet_schema, feature_name):
                transformed_df = compute_length_column(parquet_paths, feature_name, transformed_df, dtype="list")

        elif isinstance(feature, dict):
            if feature.get("_type") == "Value" and feature.get("dtype") in STRING_DTYPES:
                transformed_df = compute_length_column(parquet_paths, feature_name, transformed_df, dtype="string")

            elif feature.get("_type") == "Audio":
                transformed_df = compute_audio_duration_column(
                    parquet_paths, feature_name, transformed_df, hf_token=hf_token, repo_id=repo_id, hash=hash
                )

            elif feature.get("_type") == "Video":
                transformed_df = compute_video_duration_column(
                    parquet_paths, feature_name, transformed_df, hf_token=hf_token, repo_id=repo_id, hash=hash
                )

            elif feature.get("_type") == "Image":
                transformed_df = compute_image_width_height_column(
                    parquet_paths, feature_name, transformed_df, hf_token=hf_token, repo_id=repo_id, hash=hash
                )

    return transformed_df


def create_index(
    database: str,
    input_table: str,
    columns: list[str],
    stemmer: str,
    input_id: str,
    fts_schema: str,
    extensions_directory: Optional[str] = None,
) -> None:
    # the sql commands comes from the fts extension that uses placeholders
    placeholders: dict[str, str] = {
        "input_table": input_table,
        "stemmer": stemmer,
        "input_id": input_id,
        "fts_schema": fts_schema,
    }

    def _sql(con: duckdb.DuckDBPyConnection, query: str) -> duckdb.DuckDBPyRelation:
        query = dedent(query)
        for key, value in placeholders.items():
            query = query.replace(f"%{key}%", value)
        out = con.sql(query)
        return out

    # next to the database: a build killed with its process leaves this directory, and the cleaning of the index cache
    # only removes what is in the cache
    with tempfile.TemporaryDirectory(
        prefix=f"{os.path.basename(database)}.fts-", dir=os.path.dirname(os.path.abspath(database))
    ) as tmp_dir:
        build_config = {**DUCKDB_BUILD_CONFIG, "temp_directory": f"{tmp_dir}/spill"}
        with duckdb_connect(database=database, extensions_directory=extensions_directory, config=build_config) as con:
            # check input_table and get number of rows
            _count = _sql(con, "SELECT count(*) FROM %input_table%;").fetchall()
            if _count and isinstance(_count[0][0], int):
                count = _count[0][0]
            else:
                raise RuntimeError(f"failed to count rows from {input_table}")

            # create fts schema
            _sql(con, "DROP SCHEMA IF EXISTS %fts_schema% CASCADE;")
            _sql(con, "CREATE SCHEMA %fts_schema%;")

            # define stopwords
            _sql(con, "CREATE TABLE %fts_schema%.stopwords (sw VARCHAR);")
            _sql(
                con,
                "INSERT INTO %fts_schema%.stopwords VALUES ('a'), ('a''s'), ('able'), ('about'), ('above'), ('according'), ('accordingly'), ('across'), ('actually'), ('after'), ('afterwards'), ('again'), ('against'), ('ain''t'), ('all'), ('allow'), ('allows'), ('almost'), ('alone'), ('along'), ('already'), ('also'), ('although'), ('always'), ('am'), ('among'), ('amongst'), ('an'), ('and'), ('another'), ('any'), ('anybody'), ('anyhow'), ('anyone'), ('anything'), ('anyway'), ('anyways'), ('anywhere'), ('apart'), ('appear'), ('appreciate'), ('appropriate'), ('are'), ('aren''t'), ('around'), ('as'), ('aside'), ('ask'), ('asking'), ('associated'), ('at'), ('available'), ('away'), ('awfully'), ('b'), ('be'), ('became'), ('because'), ('become'), ('becomes'), ('becoming'), ('been'), ('before'), ('beforehand'), ('behind'), ('being'), ('believe'), ('below'), ('beside'), ('besides'), ('best'), ('better'), ('between'), ('beyond'), ('both'), ('brief'), ('but'), ('by'), ('c'), ('c''mon'), ('c''s'), ('came'), ('can'), ('can''t'), ('cannot'), ('cant'), ('cause'), ('causes'), ('certain'), ('certainly'), ('changes'), ('clearly'), ('co'), ('com'), ('come'), ('comes'), ('concerning'), ('consequently'), ('consider'), ('considering'), ('contain'), ('containing'), ('contains'), ('corresponding'), ('could'), ('couldn''t'), ('course'), ('currently'), ('d'), ('definitely'), ('described'), ('despite'), ('did'), ('didn''t'), ('different'), ('do'), ('does'), ('doesn''t'), ('doing'), ('don''t'), ('done'), ('down'), ('downwards'), ('during'), ('e'), ('each'), ('edu'), ('eg'), ('eight'), ('either'), ('else'), ('elsewhere'), ('enough'), ('entirely'), ('especially'), ('et'), ('etc'), ('even'), ('ever'), ('every'), ('everybody'), ('everyone'), ('everything'), ('everywhere'), ('ex'), ('exactly'), ('example'), ('except'), ('f'), ('far'), ('few'), ('fifth'), ('first'), ('five'), ('followed'), ('following'), ('follows'), ('for'), ('former'), ('formerly'), ('forth'), ('four'), ('from'), ('further'), ('furthermore'), ('g'), ('get'), ('gets'), ('getting'), ('given'), ('gives'), ('go'), ('goes'), ('going'), ('gone'), ('got'), ('gotten'), ('greetings'), ('h'), ('had'), ('hadn''t'), ('happens'), ('hardly'), ('has'), ('hasn''t'), ('have'), ('haven''t'), ('having'), ('he'), ('he''s'), ('hello'), ('help'), ('hence'), ('her'), ('here'), ('here''s'), ('hereafter'), ('hereby'), ('herein'), ('hereupon'), ('hers'), ('herself'), ('hi'), ('him'), ('himself'), ('his'), ('hither'), ('hopefully'), ('how'), ('howbeit'), ('however'), ('i'), ('i''d'), ('i''ll'), ('i''m'), ('i''ve'), ('ie'), ('if'), ('ignored'), ('immediate'), ('in'), ('inasmuch'), ('inc'), ('indeed'), ('indicate'), ('indicated'), ('indicates'), ('inner'), ('insofar'), ('instead'), ('into'), ('inward'), ('is'), ('isn''t'), ('it'), ('it''d'), ('it''ll'), ('it''s'), ('its'), ('itself'), ('j'), ('just'), ('k'), ('keep'), ('keeps'), ('kept'), ('know'), ('knows'), ('known'), ('l'), ('last'), ('lately'), ('later'), ('latter'), ('latterly'), ('least'), ('less'), ('lest'), ('let'), ('let''s'), ('like'), ('liked'), ('likely'), ('little'), ('look'), ('looking'), ('looks'), ('ltd'), ('m'), ('mainly'), ('many'), ('may'), ('maybe'), ('me'), ('mean'), ('meanwhile'), ('merely'), ('might'), ('more'), ('moreover'), ('most'), ('mostly'), ('much'), ('must'), ('my'), ('myself'), ('n'), ('name'), ('namely'), ('nd'), ('near'), ('nearly'), ('necessary'), ('need'), ('needs'), ('neither'), ('never'), ('nevertheless'), ('new'), ('next'), ('nine'), ('no'), ('nobody'), ('non'), ('none'), ('noone'), ('nor'), ('normally'), ('not'), ('nothing'), ('novel'), ('now'), ('nowhere'), ('o'), ('obviously'), ('of'), ('off'), ('often'), ('oh'), ('ok'), ('okay'), ('old'), ('on'), ('once'), ('one'), ('ones'), ('only'), ('onto'), ('or'), ('other'), ('others'), ('otherwise'), ('ought'), ('our'), ('ours'), ('ourselves'), ('out'), ('outside'), ('over'), ('overall'), ('own');",
            )
            _sql(
                con,
                "INSERT INTO %fts_schema%.stopwords VALUES ('p'), ('particular'), ('particularly'), ('per'), ('perhaps'), ('placed'), ('please'), ('plus'), ('possible'), ('presumably'), ('probably'), ('provides'), ('q'), ('que'), ('quite'), ('qv'), ('r'), ('rather'), ('rd'), ('re'), ('really'), ('reasonably'), ('regarding'), ('regardless'), ('regards'), ('relatively'), ('respectively'), ('right'), ('s'), ('said'), ('same'), ('saw'), ('say'), ('saying'), ('says'), ('second'), ('secondly'), ('see'), ('seeing'), ('seem'), ('seemed'), ('seeming'), ('seems'), ('seen'), ('self'), ('selves'), ('sensible'), ('sent'), ('serious'), ('seriously'), ('seven'), ('several'), ('shall'), ('she'), ('should'), ('shouldn''t'), ('since'), ('six'), ('so'), ('some'), ('somebody'), ('somehow'), ('someone'), ('something'), ('sometime'), ('sometimes'), ('somewhat'), ('somewhere'), ('soon'), ('sorry'), ('specified'), ('specify'), ('specifying'), ('still'), ('sub'), ('such'), ('sup'), ('sure'), ('t'), ('t''s'), ('take'), ('taken'), ('tell'), ('tends'), ('th'), ('than'), ('thank'), ('thanks'), ('thanx'), ('that'), ('that''s'), ('thats'), ('the'), ('their'), ('theirs'), ('them'), ('themselves'), ('then'), ('thence'), ('there'), ('there''s'), ('thereafter'), ('thereby'), ('therefore'), ('therein'), ('theres'), ('thereupon'), ('these'), ('they'), ('they''d'), ('they''ll'), ('they''re'), ('they''ve'), ('think'), ('third'), ('this'), ('thorough'), ('thoroughly'), ('those'), ('though'), ('three'), ('through'), ('throughout'), ('thru'), ('thus'), ('to'), ('together'), ('too'), ('took'), ('toward'), ('towards'), ('tried'), ('tries'), ('truly'), ('try'), ('trying'), ('twice'), ('two'), ('u'), ('un'), ('under'), ('unfortunately'), ('unless'), ('unlikely'), ('until'), ('unto'), ('up'), ('upon'), ('us'), ('use'), ('used'), ('useful'), ('uses'), ('using'), ('usually'), ('uucp'), ('v'), ('value'), ('various'), ('very'), ('via'), ('viz'), ('vs'), ('w'), ('want'), ('wants'), ('was'), ('wasn''t'), ('way'), ('we'), ('we''d'), ('we''ll'), ('we''re'), ('we''ve'), ('welcome'), ('well'), ('went'), ('were'), ('weren''t'), ('what'), ('what''s'), ('whatever'), ('when'), ('whence'), ('whenever'), ('where'), ('where''s'), ('whereafter'), ('whereas'), ('whereby'), ('wherein'), ('whereupon'), ('wherever'), ('whether'), ('which'), ('while'), ('whither'), ('who'), ('who''s'), ('whoever'), ('whole'), ('whom'), ('whose'), ('why'), ('will'), ('willing'), ('wish'), ('with'), ('within'), ('without'), ('won''t'), ('wonder'), ('would'), ('would'), ('wouldn''t'), ('x'), ('y'), ('yes'), ('yet'), ('you'), ('you''d'), ('you''ll'), ('you''re'), ('you''ve'), ('your'), ('yours'), ('yourself'), ('yourselves'), ('z'), ('zero');",
            )

            # define tokenize macro
            _sql(
                con,
                r"CREATE MACRO %fts_schema%.tokenize(s) AS string_split_regex(regexp_replace(lower(strip_accents(s::VARCHAR)), '[^a-z]', ' ', 'g'), '\s+');",
            )

            # create fields table

            field_values = ", ".join(f"({i}, {varchar_sql(field)})" for i, field in enumerate(columns))
            _sql(
                con,
                """
                CREATE TABLE %fts_schema%.docs AS (
                    SELECT rowid AS docid,
                        "%input_id%" AS name
                    FROM %input_table%
                );
            """,
            )
            _sql(con, "CREATE TABLE %fts_schema%.fields (fieldid BIGINT, field VARCHAR);")
            _sql(
                con,
                f"INSERT INTO %fts_schema%.fields VALUES {field_values};",  # nosec - field_values is safe
            )
            _sql(con, "CHECKPOINT;")

        # tokenize in parallel (see https://github.com/duckdb/duckdb-fts/issues/7)
        num_jobs = min(16, max(1, count // 4))
        batch_size = 1 + count // num_jobs
        commands = [
            (
                f"""
                CREATE TABLE tmp_{rank}_{field_id}.tokenized AS (
                    SELECT unnest(%fts_schema%.tokenize(fts_ii.{key_sql(column)})) AS w,
                        fts_ii.rowid AS docid,
                        {field_id} AS fieldid
                    FROM %input_table% AS fts_ii
                    WHERE fts_ii.rowid >= {rank * batch_size} AND fts_ii.rowid < {(rank + 1) * batch_size}
                );
                CHECKPOINT;
                """  # nosec - rank, batch_size and field_id are safe
            )
            for rank in range(num_jobs)
            for field_id, column in enumerate(columns)
        ]
        job_databases = [
            f"{tmp_dir}/tmp_{rank}_{field_id}.duckdb"  # nosec - usage of tmp_dir is safe
            for rank in range(num_jobs)
            for field_id, column in enumerate(columns)
        ]  # nosec - tmp_dir usage is safe
        ranks = [rank for rank in range(num_jobs) for field_id, column in enumerate(columns)]
        field_ids = [field_id for rank in range(num_jobs) for field_id, column in enumerate(columns)]

        def _tokenize(command: str, job_database: str, rank: int, field_id: int, config: dict[str, Any]) -> None:
            with duckdb_connect(
                database=database,
                extensions_directory=extensions_directory,
                read_only=True,
                tmp_subprocess_job_databases=[job_database],
                tmp_subprocess_job_database_ranks=[rank],
                tmp_subprocess_job_database_field_ids=[field_id],
                config={**config, "temp_directory": f"{job_database}.spill"},
            ) as rank_con:
                _sql(rank_con, command)

        def _parallel_sql(command: str, job_database: str, rank: int, field_id: int) -> bool:
            try:
                _tokenize(command, job_database, rank, field_id, DUCKDB_TOKENIZE_CONFIG)
            except duckdb.OutOfMemoryException:
                return False
            return True

        jobs = list(zip(commands, job_databases, ranks, field_ids))
        succeeded = thread_map(
            _parallel_sql, commands, job_databases, ranks, field_ids, max_workers=DUCKDB_TOKENIZE_JOBS
        )
        # Very long documents can make one batch outgrow its share of memory: run those batches again one at a time,
        # once the parallel jobs are done, with the memory of the whole build.
        for job, ok in zip(jobs, succeeded):
            if not ok:
                logging.info(f"tokenize batch {job[2]} of {database} ran out of memory, running it again alone")
                _tokenize(*job, DUCKDB_BUILD_CONFIG)

        # # NON-PARALEL VERSION HERE FOR DOCUMENTATION:
        #
        # for i, column in enumerate(columns):
        #     _sql(con, f"""
        #         CREATE TABLE tmp.tokenized_{i} AS (
        #             SELECT unnest(%fts_schema%.tokenize(fts_ii."{column}")) AS w,
        #                 rowid AS docid,
        #                 {i} AS fieldid
        #             FROM %input_table% AS fts_ii
        #         )
        #     """)
        # union_fields_query = " UNION ALL ".join(f"SELECT * FROM tmp.tokenized_{i}" for i in range(len(columns)))

        with duckdb_connect(
            database=database,
            extensions_directory=extensions_directory,
            tmp_job_aggregation_database=f"{tmp_dir}/tmp.duckdb",  # nosec - tmp_dir usage is safe
            tmp_subprocess_job_databases=job_databases,
            tmp_subprocess_job_database_ranks=ranks,
            tmp_subprocess_job_database_field_ids=field_ids,
            tmp_subprocess_job_databases_read_only=True,
            config=build_config,
        ) as con:
            # merge tokenizations
            union_fields_query = " UNION ALL ".join(
                f"SELECT * FROM tmp_{rank}_{field_id}.tokenized"  # nosec - rank and i are safe
                for rank in range(num_jobs)
                for field_id in range(len(columns))
            )
            _sql(con, f"CREATE TABLE tmp.tokenized AS {union_fields_query}")

            # step and stop
            _sql(
                con,
                """
                CREATE TABLE tmp.stemmed_stopped AS (
                    SELECT stem(t.w, '%stemmer%') AS term,
                        t.docid AS docid,
                        t.fieldid AS fieldid
                    FROM tmp.tokenized AS t
                    WHERE t.w NOT NULL
                    AND len(t.w) > 0
                    AND t.w NOT IN (SELECT sw FROM %fts_schema%.stopwords)
                )
            """,
            )

            # create terms table
            _sql(
                con,
                """
                CREATE TABLE %fts_schema%.terms AS (
                    SELECT ss.term,
                        ss.docid,
                        ss.fieldid
                    FROM tmp.stemmed_stopped AS ss
                )
            """,
            )

            # add doc lengths
            _sql(con, "ALTER TABLE %fts_schema%.docs ADD len BIGINT;")
            _sql(
                con,
                """
                UPDATE %fts_schema%.docs d
                SET len = (
                    SELECT count(term)
                    FROM %fts_schema%.terms AS t
                    WHERE t.docid = d.docid
                );
            """,
            )

            # create dictionary
            _sql(
                con,
                """
                CREATE TABLE tmp.distinct_terms AS (
                    SELECT DISTINCT term
                    FROM %fts_schema%.terms
                    ORDER BY docid, term
                )
            """,
            )
            _sql(
                con,
                """
                CREATE TABLE %fts_schema%.dict AS (
                    SELECT row_number() OVER () - 1 AS termid,
                    dt.term
                    FROM tmp.distinct_terms AS dt
                )
            """,
            )
            _sql(con, "ALTER TABLE %fts_schema%.terms ADD termid BIGINT;")
            _sql(
                con,
                """
                UPDATE %fts_schema%.terms t
                SET termid = (
                    SELECT termid
                    FROM %fts_schema%.dict d
                    WHERE t.term = d.term
                );
            """,
            )
            _sql(con, "ALTER TABLE %fts_schema%.terms DROP term;")

            # compute df
            _sql(con, "ALTER TABLE %fts_schema%.dict ADD df BIGINT;")
            _sql(
                con,
                """
                UPDATE %fts_schema%.dict d
                SET df = (
                    SELECT count(distinct docid)
                    FROM %fts_schema%.terms t
                    WHERE d.termid = t.termid
                    GROUP BY termid
                );
            """,
            )

            # compute stats
            _sql(
                con,
                """
                CREATE TABLE %fts_schema%.stats AS (
                    SELECT COUNT(docs.docid) AS num_docs,
                        SUM(docs.len) / COUNT(docs.len) AS avgdl
                    FROM %fts_schema%.docs AS docs
                );
            """,
            )

            # define match_bm25
            _sql(
                con,
                """
                CREATE MACRO %fts_schema%.match_bm25(docname, query_string, fields := NULL, k := 1.2, b := 0.75, conjunctive := false) AS (
                    WITH tokens AS (
                        SELECT DISTINCT stem(unnest(%fts_schema%.tokenize(query_string)), '%stemmer%') AS t
                    ),
                    fieldids AS (
                        SELECT fieldid
                        FROM %fts_schema%.fields
                        WHERE CASE WHEN fields IS NULL THEN 1 ELSE field IN (SELECT * FROM (SELECT UNNEST(string_split(fields, ','))) AS fsq) END
                    ),
                    qtermids AS (
                        SELECT termid
                        FROM %fts_schema%.dict AS dict,
                            tokens
                        WHERE dict.term = tokens.t
                    ),
                    qterms AS (
                        SELECT termid,
                            docid
                        FROM %fts_schema%.terms AS terms
                        WHERE CASE WHEN fields IS NULL THEN 1 ELSE fieldid IN (SELECT * FROM fieldids) END
                        AND termid IN (SELECT qtermids.termid FROM qtermids)
                    ),
                    term_tf AS (
                        SELECT termid,
                                docid,
                            COUNT(*) AS tf
                        FROM qterms
                        GROUP BY docid,
                                termid
                    ),
                    cdocs AS (
                        SELECT docid
                        FROM qterms
                        GROUP BY docid
                        HAVING CASE WHEN conjunctive THEN COUNT(DISTINCT termid) = (SELECT COUNT(*) FROM tokens) ELSE 1 END
                    ),
                    subscores AS (
                        SELECT docs.docid,
                            len,
                            term_tf.termid,
                            tf,
                            df,
                            (log(((SELECT num_docs FROM %fts_schema%.stats) - df + 0.5) / (df + 0.5) + 1) * ((tf * (k + 1)/(tf + k * (1 - b + b * (len / (SELECT avgdl FROM %fts_schema%.stats))))))) AS subscore
                        FROM term_tf,
                            cdocs,
                            %fts_schema%.docs AS docs,
                            %fts_schema%.dict AS dict
                        WHERE term_tf.docid = cdocs.docid
                        AND term_tf.docid = docs.docid
                        AND term_tf.termid = dict.termid
                    ),
                    scores AS (
                        SELECT docid,
                            sum(subscore) AS score
                        FROM subscores
                        GROUP BY docid
                    )
                    SELECT score
                    FROM scores,
                        %fts_schema%.docs AS docs
                    WHERE scores.docid = docs.docid
                    AND docs.name = docname
                );
            """,
            )
            _sql(con, "CHECKPOINT;")


def varchar_sql(value: str) -> str:
    """escape the value and return the varchar `'{value}'`"""
    return "'" + value.replace("'", "''") + "'"


def key_sql(value: str) -> str:
    """escape the value and return the key `"{value}"`"""
    return '"' + value.replace('"', '""') + '"'


DUCKDB_MAGIC_NUMBER = b"DUCK"
"""DuckDB file format magic number, found at bytes 8-11."""
DUCKDB_MIN_FILE_SIZE = 16
"""Minimum file size for a DuckDB database (header + at least some data pages)."""


def validate_duckdb_file(database: str) -> bool:
    """Check if a file is a valid DuckDB database.

    Uses magic number check (bytes 8-11 must be 'DUCK') and a minimal size check.
    This is a fast pre-flight check that doesn't require opening the database.

    Args:
        database: Path to the DuckDB database file.

    Returns:
        True if the file appears to be a valid DuckDB database, False otherwise.
    """
    try:
        path = Path(database)
        if not path.exists():
            return False
        file_size = path.stat().st_size
        if file_size < DUCKDB_MIN_FILE_SIZE:
            return False
        with open(path, "rb") as f:
            f.seek(8)  # Magic number is at bytes 8-11
            magic = f.read(4)
        return magic == DUCKDB_MAGIC_NUMBER
    except (OSError, IOError):
        return False


def duckdb_connect(
    database: Optional[str] = None,
    extensions_directory: Optional[str] = None,
    read_only: bool = False,
    allowed_paths: Optional[list[Path]] = None,
    transformed_df: Optional[pl.DataFrame] = None,  # used for search and filter
    tmp_job_aggregation_database: Optional[str] = None,  # used for parallel sql for tokenization
    tmp_job_aggregation_database_read_only: bool = False,
    tmp_subprocess_job_databases: Optional[list[str]] = None,
    tmp_subprocess_job_databases_read_only: bool = False,
    tmp_subprocess_job_database_ranks: Optional[list[int]] = None,
    tmp_subprocess_job_database_field_ids: Optional[list[int]] = None,
    load_fts: bool = True,
    **kwargs: Any,
) -> duckdb.DuckDBPyConnection:
    """In-memory session with the current database attached and optional full-text search support

    For read-only connections, the database file is validated before attachment.
    If validation fails, the file is removed and an OSError is raised.
    """
    con = duckdb.connect(":memory:", **kwargs)
    if database is not None:
        if read_only:
            # Validate the file before attempting to attach it.
            # This prevents the "not a valid DuckDB database file" IO Error
            # when the file exists but is corrupted (e.g., from an interrupted index build).
            if not validate_duckdb_file(database):
                # Clean up the corrupted file so it can be rebuilt
                try:
                    Path(database).unlink(missing_ok=True)
                except OSError:
                    pass
                raise OSError(
                    f"The DuckDB database file is invalid or corrupted: {database}. "
                    "It has been removed and will need to be rebuilt."
                )
        try:
            con.execute(
                (ATTACH_READ_ONLY_DATABASE if read_only else ATTACH_DATABASE).format(database=varchar_sql(database))
            )
        except duckdb.IOException as err:
            # Even after magic check, DuckDB may reject a corrupted file.
            # Clean it up and raise so the caller can trigger a rebuild.
            if read_only:
                try:
                    Path(database).unlink(missing_ok=True)
                except OSError:
                    pass
                raise OSError(
                    f"The DuckDB database file is invalid or corrupted: {database}. "
                    "It has been removed and will need to be rebuilt."
                ) from err
            raise
        allowed_paths = [Path(database), *(allowed_paths or [])]
    if tmp_job_aggregation_database is not None:
        con.execute(
            (
                ATTACH_READ_ONLY_JOB_AGGREGATION_DATABASE
                if tmp_job_aggregation_database_read_only
                else ATTACH_JOB_AGGREGATION_DATABASE
            ).format(database=varchar_sql(tmp_job_aggregation_database))
        )
        allowed_paths = [Path(tmp_job_aggregation_database), *(allowed_paths or [])]
    if tmp_subprocess_job_databases is not None:
        if tmp_subprocess_job_database_ranks is None or tmp_subprocess_job_database_field_ids is None:
            raise ValueError(
                "tmp_subprocess_job_database_field_ids and tmp_subprocess_job_database_field_ids should not be None when tmp_subprocess_job_databases are specified"
            )
        for tmp_subprocess_job_database, tmp_subprocess_job_database_rank, tmp_subprocess_job_database_field_id in zip(
            tmp_subprocess_job_databases, tmp_subprocess_job_database_ranks, tmp_subprocess_job_database_field_ids
        ):
            con.execute(
                (
                    ATTACH_READ_ONLY_SUBPROCESS_JOB_DATABASE
                    if tmp_subprocess_job_databases_read_only
                    else ATTACH_SUBPROCESS_JOB_DATABASE
                ).format(
                    database=varchar_sql(tmp_subprocess_job_database),
                    rank=tmp_subprocess_job_database_rank,
                    field_id=tmp_subprocess_job_database_field_id,
                )
            )
            allowed_paths = [Path(tmp_subprocess_job_database), *(allowed_paths or [])]
    if extensions_directory is not None:
        con.execute(SET_EXTENSIONS_DIRECTORY_COMMAND.format(directory=varchar_sql(extensions_directory)))
    if allowed_paths:
        con.execute(
            SET_ALLOWED_PATHS_COMMAND.format(
                allowed_paths="[" + ",".join(varchar_sql(str(p)) for p in allowed_paths) + "]"
            )
        )
    if transformed_df is not None:
        con.sql(CREATE_TRANSFORMED_DF_TABLE_COMMAND)
    if load_fts:
        con.sql(LOAD_FTS_COMMAND)
    con.sql(DISABLE_EXTERNAL_ACCESS_COMMAND)
    con.sql(LOCK_CONFIG_COMMAND)
    return con
