# SPDX-License-Identifier: Apache-2.0
# Copyright 2022 The HuggingFace Authors.

import logging
from http import HTTPStatus
from typing import Literal, Optional

from libcommon.exceptions import CustomError

ApiErrorCode = Literal[
    "AuthCheckHubRequestError",
    "DownloadIndexError",
    "ExternalAuthenticatedError",
    "ExternalUnauthenticatedError",
    "InvalidParameter",
    "JobNotFound",
    "JWTExpiredSignature",
    "JWTInvalidClaimIss",
    "JWTInvalidClaimRead",
    "JWTInvalidClaimSub",
    "JWTInvalidKeyOrAlgorithm",
    "JWTInvalidSignature",
    "JWTKeysError",
    "JWTMissingRequiredClaim",
    "MissingProcessingStepsError",
    "MissingRequiredParameter",
    "ParquetSchemaMismatchError",
    "RenamedDatasetError",
    "ResponseNotFound",
    "ResponseNotReady",
    "SearchFeatureNotAvailableError",
    "TooBigContentError",
    "TooManyIndexBuilds",
    "TransformRowsProcessingError",
    "UnexpectedApiError",
    "UnprocessableIndexError",
    "UnreadableParquetFileError",
]


class ApiError(CustomError):
    """Base class for exceptions raised by an API service."""

    def __init__(
        self,
        message: str,
        status_code: HTTPStatus,
        code: ApiErrorCode,
        cause: Optional[BaseException] = None,
        disclose_cause: bool = False,
    ):
        super().__init__(
            message=message, status_code=status_code, code=code, cause=cause, disclose_cause=disclose_cause
        )
        self.headers: dict[str, str] = {}


class AuthCheckHubRequestError(ApiError):
    """The external authentication check failed or timed out."""

    def __init__(self, message: str, cause: Optional[BaseException] = None):
        super().__init__(
            message, HTTPStatus.INTERNAL_SERVER_ERROR, "AuthCheckHubRequestError", cause=cause, disclose_cause=False
        )


class DownloadIndexError(ApiError):
    """The index download failed."""

    def __init__(self, message: str, cause: Optional[BaseException] = None):
        super().__init__(
            message, HTTPStatus.INTERNAL_SERVER_ERROR, "DownloadIndexError", cause=cause, disclose_cause=True
        )


class ExternalAuthenticatedError(ApiError):
    """The external authentication check failed while the user was authenticated.

    Even if the external authentication server returns 403 in that case, we return 404 because
    we don't know if the dataset exist or not. It's also coherent with how the Hugging Face Hub works.

    TODO: should we return DatasetNotFoundError instead? maybe the error code is leaking existence of private datasets.
    """

    def __init__(self, message: str):
        super().__init__(message, HTTPStatus.NOT_FOUND, "ExternalAuthenticatedError")


class ExternalUnauthenticatedError(ApiError):
    """The external authentication check failed while the user was unauthenticated."""

    def __init__(self, message: str):
        super().__init__(message, HTTPStatus.UNAUTHORIZED, "ExternalUnauthenticatedError")


class InvalidParameterError(ApiError):
    """A parameter has an invalid value."""

    def __init__(self, message: str):
        super().__init__(message, HTTPStatus.UNPROCESSABLE_ENTITY, "InvalidParameter")


class JobNotFoundError(ApiError):
    """The job has not been found in the queue."""

    def __init__(self, message: str, cause: Optional[BaseException] = None):
        super().__init__(message, HTTPStatus.NOT_FOUND, "JobNotFound", cause=cause, disclose_cause=False)


class JWTKeysError(ApiError):
    """The public keys for decoding JWT could not be created."""

    def __init__(self, message: str, cause: Optional[BaseException] = None):
        super().__init__(message, HTTPStatus.INTERNAL_SERVER_ERROR, "JWTKeysError", cause=cause, disclose_cause=False)


class MissingRequiredParameterError(ApiError):
    """A required parameter is missing."""

    def __init__(self, message: str):
        super().__init__(message, HTTPStatus.UNPROCESSABLE_ENTITY, "MissingRequiredParameter")


class ParquetSchemaMismatchError(ApiError):
    """The parquet files of the split do not match the features of the split."""

    def __init__(self, message: str, cause: Optional[BaseException] = None):
        super().__init__(message, HTTPStatus.NOT_IMPLEMENTED, "ParquetSchemaMismatchError", cause, True)


class ResponseNotFoundError(ApiError):
    """The response has not been found."""

    def __init__(self, message: str):
        super().__init__(message, HTTPStatus.NOT_FOUND, "ResponseNotFound")


class RenamedDatasetError(ApiError):
    """The dataset had been renamed. The current name is not found."""

    def __init__(self, message: str):
        super().__init__(message, HTTPStatus.NOT_FOUND, "RenamedDatasetError")


class ResponseNotReadyError(ApiError):
    """The response has not been processed yet: the client can retry later."""

    def __init__(self, message: str):
        super().__init__(message, HTTPStatus.SERVICE_UNAVAILABLE, "ResponseNotReady")
        self.headers = {"Retry-After": "10"}


class SearchFeatureNotAvailableError(ApiError):
    """The split does not have search feature enabled."""

    def __init__(self, message: str, cause: Optional[BaseException] = None):
        super().__init__(message, HTTPStatus.BAD_REQUEST, "SearchFeatureNotAvailableError", cause, True)


class TooBigContentError(ApiError):
    """The content size in bytes is bigger than the supported value."""

    def __init__(self, message: str, cause: Optional[BaseException] = None):
        super().__init__(
            message, HTTPStatus.UNPROCESSABLE_ENTITY, "TooBigContentError", cause=cause, disclose_cause=True
        )


class TooManyIndexBuildsError(ApiError):
    """The caller, or the service, already waits for too many index builds: the client can retry later."""

    def __init__(self, message: str):
        super().__init__(message, HTTPStatus.TOO_MANY_REQUESTS, "TooManyIndexBuilds")
        self.headers = {"Retry-After": "10"}


class TransformRowsProcessingError(ApiError):
    """There was an error when transforming rows to list."""

    def __init__(self, message: str, cause: Optional[BaseException] = None):
        super().__init__(message, HTTPStatus.INTERNAL_SERVER_ERROR, "TransformRowsProcessingError", cause, True)


class JWTExpiredSignature(ApiError):
    """The JWT signature has expired."""

    def __init__(self, message: str, cause: Optional[BaseException] = None):
        super().__init__(message, HTTPStatus.UNAUTHORIZED, "JWTExpiredSignature", cause, True)


class JWTInvalidClaimIss(ApiError):
    """The 'iss' claim in the JWT payload is not one of the trusted issuers."""

    def __init__(self, message: str, cause: Optional[BaseException] = None):
        super().__init__(message, HTTPStatus.UNAUTHORIZED, "JWTInvalidClaimIss", cause, True)


class JWTInvalidClaimRead(ApiError):
    """The 'read' claim in the JWT payload is invalid."""

    def __init__(self, message: str, cause: Optional[BaseException] = None):
        super().__init__(message, HTTPStatus.UNAUTHORIZED, "JWTInvalidClaimRead", cause, True)


class JWTInvalidClaimSub(ApiError):
    """The 'sub' claim in the JWT payload is invalid."""

    def __init__(self, message: str, cause: Optional[BaseException] = None):
        super().__init__(message, HTTPStatus.UNAUTHORIZED, "JWTInvalidClaimSub", cause, True)


class JWTInvalidKeyOrAlgorithm(ApiError):
    """The key and the algorithm used to verify the JWT signature are not compatible."""

    def __init__(self, message: str, cause: Optional[BaseException] = None):
        super().__init__(message, HTTPStatus.UNAUTHORIZED, "JWTInvalidKeyOrAlgorithm", cause, True)


class JWTInvalidSignature(ApiError):
    """The JWT signature verification failed."""

    def __init__(self, message: str, cause: Optional[BaseException] = None):
        super().__init__(message, HTTPStatus.UNAUTHORIZED, "JWTInvalidSignature", cause, True)


class JWTMissingRequiredClaim(ApiError):
    """A claim is missing in the JWT payload."""

    def __init__(self, message: str, cause: Optional[BaseException] = None):
        super().__init__(message, HTTPStatus.UNAUTHORIZED, "JWTMissingRequiredClaim", cause, True)


class UnexpectedApiError(ApiError):
    """The server raised an unexpected error."""

    def __init__(self, message: str, cause: Optional[BaseException] = None):
        logging.error(message, exc_info=cause)
        super().__init__(message, HTTPStatus.INTERNAL_SERVER_ERROR, "UnexpectedApiError", cause)


class UnreadableParquetFileError(ApiError):
    """A parquet file of the split is corrupt, or uses a feature that the viewer does not support."""

    def __init__(self, message: str, cause: Optional[BaseException] = None):
        super().__init__(message, HTTPStatus.NOT_IMPLEMENTED, "UnreadableParquetFileError", cause, True)


class UnprocessableIndexError(ApiError):
    """The DuckDB index file is corrupted or invalid and needs to be rebuilt.

    This is raised when an index file exists but is not a valid DuckDB database,
    typically due to an interrupted index build operation. The index file is
    automatically cleaned up and will be rebuilt on the next request.
    """

    def __init__(self, message: str, cause: Optional[BaseException] = None):
        super().__init__(
            message, HTTPStatus.INTERNAL_SERVER_ERROR, "UnprocessableIndexError", cause=cause, disclose_cause=True
        )
