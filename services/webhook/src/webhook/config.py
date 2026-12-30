# SPDX-License-Identifier: Apache-2.0
# Copyright 2022 The HuggingFace Authors.

from dataclasses import dataclass, field
from typing import Optional

from environs import Env
from libapi.config import ApiConfig
from libcommon.config import (
    AssetsConfig,
    CacheConfig,
    CachedAssetsConfig,
    CloudFrontConfig,
    CommitterConfig,
    CommonConfig,
    LogConfig,
    QueueConfig,
    S3Config,
)

WEBHOOK_ENDPOINT_ID: Optional[str] = None


@dataclass(frozen=True)
class WebhookConfig:
    endpoint_id: Optional[str] = WEBHOOK_ENDPOINT_ID

    @classmethod
    def from_env(cls) -> "WebhookConfig":
        env = Env(expand_vars=True)
        with env.prefixed("WEBHOOK_"):
            raw_endpoint_id = env.str(name="ENDPOINT_ID", default=WEBHOOK_ENDPOINT_ID)
            endpoint_id = raw_endpoint_id.strip() if isinstance(raw_endpoint_id, str) else None
            return cls(endpoint_id=endpoint_id or None)


@dataclass(frozen=True)
class AppConfig:
    api: ApiConfig = field(default_factory=ApiConfig)
    assets: AssetsConfig = field(default_factory=AssetsConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    cached_assets: CachedAssetsConfig = field(default_factory=CachedAssetsConfig)
    cloudfront: CloudFrontConfig = field(default_factory=CloudFrontConfig)
    common: CommonConfig = field(default_factory=CommonConfig)
    log: LogConfig = field(default_factory=LogConfig)
    queue: QueueConfig = field(default_factory=QueueConfig)
    s3: S3Config = field(default_factory=S3Config)
    committer: CommitterConfig = field(default_factory=CommitterConfig)
    webhook: WebhookConfig = field(default_factory=WebhookConfig)

    @classmethod
    def from_env(cls) -> "AppConfig":
        common_config = CommonConfig.from_env()
        return cls(
            common=common_config,
            assets=AssetsConfig.from_env(),
            cache=CacheConfig.from_env(),
            cached_assets=CachedAssetsConfig.from_env(),
            cloudfront=CloudFrontConfig.from_env(),
            log=LogConfig.from_env(),
            queue=QueueConfig.from_env(),
            api=ApiConfig.from_env(hf_endpoint=common_config.hf_endpoint),
            s3=S3Config.from_env(),
            committer=CommitterConfig.from_env(),
            webhook=WebhookConfig.from_env(),
        )
