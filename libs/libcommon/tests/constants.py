# SPDX-License-Identifier: Apache-2.0
# Copyright 2022 The HuggingFace Authors.

# see https://github.com/huggingface/moon-landing/blob/main/server/scripts/staging-seed-db.ts
CI_APP_TOKEN = "hf_app_datasets-server_token"
CI_HUB_ENDPOINT = "https://hub-ci.huggingface.co"
PROD_HUB_ENDPOINT = "https://huggingface.co"
#
NORMAL_USER = "DVUser"
NORMAL_USER_TOKEN = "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"
NORMAL_ORG = "DVNormalOrg"
PRO_USER = "DVProUser"
PRO_USER_TOKEN = "hf_pro_user_token"
ENTERPRISE_ORG = "DVEnterpriseOrg"
ENTERPRISE_USER = "DVEnterpriseUser"
ENTERPRISE_USER_TOKEN = "hf_enterprise_user_token"

DEFAULT_CONFIG = "default"
DEFAULT_SPLIT = "train"
DEFAULT_REVISION = "some-revision"
ASSETS_BASE_URL = "https://baseurl/assets"
DEFAULT_SAMPLING_RATE = 16_000
DEFAULT_ROW_IDX = 0  # <- we cannot change this, because the fixtures only have one row
DEFAULT_COLUMN_NAME = "col"

# the name of the dataset fixture of a 3D mesh cell: the tests which use it render a thumbnail, and
# they are skipped if the platform cannot render it (see tests/mesh_rendering.py)
MESH_DATASET_NAME = "mesh"

DATASETS_NAMES = [
    "null",
    "bool",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float16",
    "float32",
    "float64",
    "time",
    "timestamp_1",
    "timestamp_2",
    "timestamp_3",
    "timestamp_tz",
    "string",
    "class_label",
    "dict",
    "list",
    "sequence_implicit",
    "sequence_list",
    "sequence_dict",
    "array2d",
    "array3d",
    "array4d",
    "array5d",
    "translation",
    "translation_variable_languages",
    "audio",
    "audio_ogg",
    "image",
    "images_list",
    "audios_list",
    "images_sequence",
    "images_sequence_dict",
    "audios_sequence",
    "dict_of_audios_and_images",
    "sequence_of_dicts",
    "none_value",
    "pdf",
    MESH_DATASET_NAME,
]

TEN_CHARS_TEXT = "a" * 10
DEFAULT_MIN_CELL_BYTES = 7
DEFAULT_ROWS_MAX_BYTES = 5_000
DEFAULT_CELL_BYTES = 91
DEFAULT_NUM_ROWS = 13
DEFAULT_NUM_CELLS = 1
DEFAULT_ROWS_MIN_NUMBER = 5
DEFAULT_ROWS_MAX_NUMBER = 73
DEFAULT_COLUMNS_MAX_NUMBER = 57
SOME_BYTES = 100

# benign streaming manifests: FFmpeg probes them as DASH and HLS, then tries to open the segments they list
DASH_MANIFEST = b"""<?xml version="1.0" encoding="UTF-8"?>
<MPD xmlns="urn:mpeg:dash:schema:mpd:2011" type="static" profiles="urn:mpeg:dash:profile:isoff-on-demand:2011">
  <Period duration="PT10S">
    <AdaptationSet mimeType="audio/mp4" contentType="audio">
      <Representation id="a0" bandwidth="64000">
        <SegmentList duration="10" timescale="1">
          <Initialization sourceURL="init.mp4" range="0-99"/>
        </SegmentList>
      </Representation>
    </AdaptationSet>
  </Period>
</MPD>
"""
HLS_PLAYLIST = b"#EXTM3U\n#EXT-X-TARGETDURATION:10\n#EXTINF:10.0,\nseg0.ts\n#EXT-X-ENDLIST\n"
# FFmpeg also selects this profile URN as DASH, and it does not contain the "dash:profile" substring
DASH_MANIFEST_3GPP = DASH_MANIFEST.replace(
    b"urn:mpeg:dash:profile:isoff-on-demand:2011", b"urn:3GPP:PSS:profile:DASH1"
)
