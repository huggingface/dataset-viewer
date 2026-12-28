mod dataset;
mod hub;
mod parquet;

use arrow::pyarrow::IntoPyArrow;
use pyo3::create_exception;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::dataset::{Dataset, DatasetError};
use crate::parquet::{
    is_content_defined_chunked, is_content_defined_chunked_from_bytes, read_metadata_from_hub,
};

const DEFAULT_SCAN_SIZE_LIMIT: u64 = 1024 * 1024 * 1024; // 1 GiB

create_exception!(libviewer, PyDatasetError, pyo3::exceptions::PyException);
create_exception!(libviewer, PyUnreadableParquetError, PyDatasetError);
create_exception!(libviewer, PyScanSizeExceededError, PyDatasetError);

impl From<DatasetError> for PyErr {
    fn from(err: DatasetError) -> Self {
        let message = hub::error_chain(&err);
        if err.is_unreadable_parquet() {
            PyUnreadableParquetError::new_err(message)
        } else if err.is_scan_size_exceeded() {
            PyScanSizeExceededError::new_err(message)
        } else {
            PyDatasetError::new_err(message)
        }
    }
}

/// Check if a parquet file has content-defined chunking.
///
/// This detects files written with use_content_defined_chunking=True in pyarrow
/// or equivalent content-defined chunking in parquet-rs by checking:
/// 1. Presence of column index metadata
/// 2. Variable page sizes across columns
#[pyfunction]
fn is_content_defined_chunked_parquet(metadata_bytes: &Bound<'_, PyBytes>) -> PyResult<bool> {
    // Use our existing detection logic
    is_content_defined_chunked_from_bytes(metadata_bytes.as_bytes())
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
}

#[pyfunction]
fn is_optimized_parquet_from_hub(
    hf_path: &str,
    hf_token: Option<String>,
    hf_endpoint: Option<String>,
) -> PyResult<bool> {
    // Use opendal to read only the parquet footer via range requests
    // This is much more efficient than downloading the full file
    pyo3_async_runtimes::tokio::get_runtime().block_on(async {
        read_metadata_from_hub(hf_path, hf_token.as_deref(), hf_endpoint.as_deref())
            .await
            .map(|metadata| is_content_defined_chunked(&metadata))
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    })
}

#[derive(Debug, Clone, IntoPyObject, FromPyObject)]
pub struct IndexedFile {
    #[pyo3(item)]
    pub path: String,
    #[pyo3(item)]
    pub size: u64,
    #[pyo3(item)]
    pub num_rows: Option<u64>,
    #[pyo3(item)]
    pub metadata_path: String,
}

#[pyclass(subclass, from_py_object)]
#[derive(Debug, Clone)]
struct PyDataset {
    /// The wrapped dataset object
    dataset: Dataset,
}

#[pymethods]
impl PyDataset {
    #[new]
    #[pyo3(signature = (name, files, metadata_store, data_store = None, hf_token=None, hf_endpoint = None, revision = None))]
    fn new(
        name: &str,
        files: Vec<IndexedFile>,
        metadata_store: &str,
        data_store: Option<&str>,
        hf_token: Option<&str>,
        hf_endpoint: Option<&str>,
        revision: Option<&str>,
    ) -> PyResult<Self> {
        let dataset = if let Some(data_store) = data_store {
            Dataset::from_uri(name, files, data_store, metadata_store)?
        } else {
            Dataset::from_hub(name, files, metadata_store, revision, hf_token, hf_endpoint)?
        };
        Ok(PyDataset { dataset })
    }

    fn __str__(&self) -> PyResult<String> {
        Ok(format!("{:?}", self.dataset))
    }

    #[getter]
    fn name(&self) -> PyResult<&str> {
        Ok(&self.dataset.name)
    }

    #[getter]
    fn files(&self) -> PyResult<Vec<IndexedFile>> {
        Ok(self.dataset.files.clone())
    }

    #[pyo3(signature = (limit=None, offset=None, scan_size_limit=DEFAULT_SCAN_SIZE_LIMIT))]
    fn scan<'py>(
        &self,
        py: Python<'py>,
        limit: Option<u64>,
        offset: Option<u64>,
        scan_size_limit: u64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let this = self.clone();

        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let (record_batches, files_to_index) =
                this.dataset.scan(limit, offset, scan_size_limit).await?;

            let pyarrow_batches = Python::attach(|py| {
                record_batches
                    .into_iter()
                    .map(|batch| Ok(batch.into_pyarrow(py)?.unbind()))
                    .collect::<PyResult<Vec<_>>>()
            })?;

            Ok((pyarrow_batches, files_to_index))
        })
    }

    #[pyo3(signature = (limit=None, offset=None))]
    fn scan_size<'py>(
        &self,
        py: Python<'py>,
        limit: Option<u64>,
        offset: Option<u64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let this = self.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            Ok(this.dataset.scan_size(limit, offset).await?)
        })
    }

    #[pyo3(signature = (files=None, max_parallelism=16))]
    fn index<'py>(
        &self,
        py: Python<'py>,
        files: Option<Vec<IndexedFile>>,
        max_parallelism: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        let this = self.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let indexed_files = this
                .dataset
                .index(files.as_deref(), max_parallelism)
                .await?;
            Ok(indexed_files)
        })
    }
}

#[pymodule]
#[pyo3(name = "_internal")]
fn dv(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Bridge the Rust log crate with the Python logging module
    // pyo3_log::init();
    env_logger::init();

    m.add_class::<PyDataset>()?;
    m.add("PyDatasetError", m.py().get_type::<PyDatasetError>())?;
    m.add(
        "PyUnreadableParquetError",
        m.py().get_type::<PyUnreadableParquetError>(),
    )?;
    m.add(
        "PyScanSizeExceededError",
        m.py().get_type::<PyScanSizeExceededError>(),
    )?;
    m.add_function(wrap_pyfunction!(is_content_defined_chunked_parquet, m)?)?;
    m.add_function(wrap_pyfunction!(is_optimized_parquet_from_hub, m)?)?;
    Ok(())
}
