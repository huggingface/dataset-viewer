use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use arrow::array::RecordBatch;
use futures::future;
use futures::stream;
use futures::stream::{StreamExt, TryStreamExt};
use object_store::prefix::PrefixStore;
use object_store::ObjectStore;
use object_store_opendal::OpendalStore;
use opendal::services::Huggingface;
use parquet::errors::ParquetError;
use thiserror::Error;
use tokio::task;
use url::Url;

use crate::hub::hub_operator;
use crate::parquet::{
    read_batch_stream, read_metadata, scan_size, scan_size_exceeded, write_metadata,
    ScanSizeExceeded,
};
use crate::IndexedFile;

#[derive(Error, Debug)]
pub enum DatasetError {
    #[error("Failed to parse URL: {0}")]
    Url(#[from] url::ParseError),

    #[error("Failed to parse object store URL: {0}")]
    Opendal(#[from] opendal::Error),

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Arrow error: {0}")]
    Arrow(#[from] arrow::error::ArrowError),

    #[error("{0}")]
    Parquet(#[from] ::parquet::errors::ParquetError),

    #[error("Object store error: {0}")]
    ObjectStore(#[from] object_store::Error),

    #[error("Object store path error: {0}")]
    ObjectStorePath(#[from] object_store::path::Error),

    #[error("Join error: {0}")]
    JoinError(#[from] tokio::task::JoinError),
}

impl DatasetError {
    /// The parquet file itself cannot be read: its footer, a page header or a page is corrupt, or it
    /// uses a feature the reader does not support. Retrying gives the same error.
    ///
    /// The parquet crate returns the errors of the store and of the scan size limit as
    /// `ParquetError::External`, and the errors of decoding the fetched bytes as the other variants.
    pub fn is_unreadable_parquet(&self) -> bool {
        matches!(
            self,
            DatasetError::Parquet(
                ParquetError::General(_)
                    | ParquetError::NYI(_)
                    | ParquetError::EOF(_)
                    | ParquetError::ArrowError(_)
                    | ParquetError::IndexOutOfBound(_, _)
            )
        )
    }

    pub fn is_scan_size_exceeded(&self) -> bool {
        matches!(self, DatasetError::Parquet(ParquetError::External(err)) if err.is::<ScanSizeExceeded>())
    }
}

type Result<T> = std::result::Result<T, DatasetError>;

fn plan_size(plan: &[ParquetScan]) -> u64 {
    plan.iter()
        .map(|scan| scan_size(&scan.metadata, scan.offset, scan.limit))
        .sum()
}

#[derive(Debug)]
struct ParquetScan {
    file: IndexedFile,
    limit: u64,
    offset: u64,
    metadata: Arc<parquet::file::metadata::ParquetMetaData>,
}

impl ParquetScan {
    async fn execute(
        &self,
        data_store: Arc<dyn ObjectStore>,
        scan_size_limit: u64,
        arrow_bytes: Arc<AtomicU64>,
    ) -> Result<Vec<RecordBatch>> {
        let mut stream = std::pin::pin!(read_batch_stream(
            data_store,
            self.file.path.clone(),
            self.metadata.clone(),
            self.offset,
            self.limit,
            scan_size_limit,
            self.file.size,
        )?);
        let mut batches = Vec::new();
        while let Some(batch) = stream.try_next().await? {
            // nested lists of structs and dictionary strings can decode to tens of times their parquet
            // size, which no metadata tells: the decoded batches are counted as they arrive
            let batch_bytes = batch.get_array_memory_size() as u64;
            let total = arrow_bytes.fetch_add(batch_bytes, Ordering::Relaxed) + batch_bytes;
            if total > scan_size_limit {
                return Err(scan_size_exceeded(total, scan_size_limit).into());
            }
            batches.push(batch);
        }
        Ok(batches)
    }
}

fn store_from_uri(uri: &str) -> Result<Arc<dyn ObjectStore>> {
    let url = Url::parse(uri)?;
    let (store, prefix) = object_store::parse_url(&url)?;
    let store = PrefixStore::new(store, prefix);
    Ok(Arc::new(store))
}

#[derive(Clone, Debug)]
pub struct Dataset {
    /// The name of the dataset
    pub name: String,
    /// The parquet files in the dataset
    pub files: Vec<IndexedFile>,
    /// The underlying object store for the dataset
    data_store: Arc<dyn ObjectStore>,
    /// The local metadata store for the dataset
    metadata_store: Arc<dyn ObjectStore>,
}

impl Dataset {
    pub fn from_hub(
        name: &str,
        files: Vec<IndexedFile>,
        metadata_uri: &str,
        revision: Option<&str>,
        hf_token: Option<&str>,
        hf_endpoint: Option<&str>,
    ) -> Result<Self> {
        // Initialize the data store (Huggingface in this case)
        // upstream opendal defaults to xet downloads; keep the plain HTTP path the fork used
        let mut builder = Huggingface::default()
            .download_mode("http")
            .repo_type("dataset")
            .repo_id(name);
        if let Some(token) = hf_token {
            builder = builder.token(token);
        }
        if let Some(rev) = revision {
            builder = builder.revision(rev);
        }
        if let Some(endpoint) = hf_endpoint {
            builder = builder.endpoint(endpoint);
        }
        let operator = hub_operator(builder)?;
        let data_store = Arc::new(OpendalStore::new(operator));

        // Initialize the metadata store from the given URI, usually a local directory
        let metadata_store = store_from_uri(metadata_uri)?;

        Ok(Self {
            name: name.to_string(),
            files,
            data_store,
            metadata_store,
        })
    }

    pub fn from_uri(
        name: &str,
        files: Vec<IndexedFile>,
        data_uri: &str,
        metadata_uri: &str,
    ) -> Result<Self> {
        let data_store = store_from_uri(data_uri)?;
        let metadata_store = store_from_uri(metadata_uri)?;

        Ok(Self {
            name: name.to_string(),
            files,
            data_store,
            metadata_store,
        })
    }

    async fn plan(&self, limit: Option<u64>, offset: Option<u64>) -> Result<Vec<ParquetScan>> {
        // collect the list of files which must be scanned depending on the number of rows in each file
        // and have a list of (file, offset, limit) tuples which produce the final result after concatenation
        let mut scans = Vec::<ParquetScan>::new();
        let mut current_offset: u64 = 0;

        let offset = offset.unwrap_or(0);
        let mut remaining_limit = limit.unwrap_or(u64::MAX);

        for file in &self.files {
            let (metadata, num_rows) = match file.num_rows {
                Some(rows) => (None, rows),
                None => {
                    let metadata = read_metadata(
                        self.metadata_store.clone(),
                        file.metadata_path.as_ref(),
                        None,
                    )
                    .await?;
                    let num_rows = metadata.file_metadata().num_rows() as u64;
                    (Some(metadata), num_rows)
                }
            };

            // here we handle file pruning based on the offset and limit
            if current_offset + num_rows > offset {
                // this file must be scanned, calculate the offset within the file
                let file_offset = offset.saturating_sub(current_offset);

                // calculate the limit for this file
                let file_limit = remaining_limit.min(num_rows - file_offset);
                remaining_limit -= file_limit;

                let metadata = match metadata {
                    Some(meta) => meta,
                    None => {
                        read_metadata(
                            self.metadata_store.clone(),
                            file.metadata_path.as_ref(),
                            None,
                        )
                        .await?
                    }
                };
                scans.push(ParquetScan {
                    file: file.clone(),
                    limit: file_limit,
                    offset: file_offset,
                    metadata,
                });

                if remaining_limit == 0 {
                    break;
                }
            }

            current_offset += num_rows;
        }
        Ok(scans)
    }

    pub async fn index(
        &self,
        files: Option<&[IndexedFile]>,
        max_parallelism: usize,
    ) -> Result<Vec<IndexedFile>> {
        let files_to_index = files.unwrap_or(&self.files).to_vec();

        let indexed_files = stream::iter(files_to_index)
            .map(|file| {
                let data_store = self.data_store.clone();
                let metadata_store = self.metadata_store.clone();

                async move {
                    log::info!("Indexing file: {:?}", file.path);
                    let metadata = read_metadata(data_store, file.path.as_ref(), None).await?;
                    let num_rows = metadata.file_metadata().num_rows() as u64;
                    write_metadata(metadata, metadata_store, file.metadata_path.as_ref()).await?;

                    // return the indexed file with updated num_rows
                    let mut indexed_file = file.clone();
                    indexed_file.num_rows = Some(num_rows);
                    Ok::<IndexedFile, DatasetError>(indexed_file)
                }
            })
            .buffered(max_parallelism)
            .try_collect::<Vec<_>>()
            .await?;

        log::info!(
            "Indexing completed for dataset {} with {} files",
            self.name,
            indexed_files.len()
        );

        Ok(indexed_files)
    }

    /// Returns the number of bytes a scan decodes, from the metadata only: see `scan_size`.
    pub async fn scan_size(&self, limit: Option<u64>, offset: Option<u64>) -> Result<u64> {
        Ok(plan_size(&self.plan(limit, offset).await?))
    }

    pub async fn scan(
        &self,
        limit: Option<u64>,
        offset: Option<u64>,
        scan_size_limit: u64,
    ) -> Result<(Vec<RecordBatch>, Vec<IndexedFile>)> {
        // 1. create an object reader for each file in the access plan
        // 2. generate a stream of record batches from each reader
        // 3. flatten the streams into a single stream
        // 4. collect the record batches into a single vector

        let plan = self.plan(limit, offset).await?;
        // each file is read in parallel with its own reader: the limit is checked on the whole scan
        // before reading anything, or many files just under the limit add up to many times the limit
        let num_bytes = plan_size(&plan);
        if num_bytes > scan_size_limit {
            return Err(scan_size_exceeded(num_bytes, scan_size_limit).into());
        }
        let files_to_index = plan
            .iter()
            .filter_map(|scan| {
                if scan.metadata.offset_index().is_none() {
                    Some(scan.file.clone())
                } else {
                    None
                }
            })
            .collect();

        // shared by the files of the scan, which are read in parallel
        let arrow_bytes = Arc::new(AtomicU64::new(0));
        let tasks = plan.into_iter().map(|scan| {
            let data_store = self.data_store.clone();
            let arrow_bytes = arrow_bytes.clone();
            task::spawn(async move { scan.execute(data_store, scan_size_limit, arrow_bytes).await })
        });
        let results = future::try_join_all(tasks).await?;
        let batches = results
            .into_iter()
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();

        Ok((batches, files_to_index))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{ArrayRef, StringArray};
    use parquet::arrow::ArrowWriter;
    use parquet::basic::Compression;
    use parquet::file::properties::WriterProperties;
    use std::path::Path;

    /// Writes `data.parquet` in `data/` and its metadata in `metadata/`, and returns the dataset
    /// and the path of the data file
    fn dataset(dir: &Path) -> (Dataset, std::path::PathBuf) {
        let batch = RecordBatch::try_from_iter([(
            "text",
            Arc::new(StringArray::from_iter_values(
                (0..1000).map(|r| format!("row {r}")),
            )) as ArrayRef,
        )])
        .unwrap();
        let properties = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .set_dictionary_enabled(false)
            .build();
        let mut buffer = Vec::new();
        let mut writer =
            ArrowWriter::try_new(&mut buffer, batch.schema(), Some(properties)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();

        for subdir in ["data", "metadata"] {
            std::fs::create_dir(dir.join(subdir)).unwrap();
            std::fs::write(dir.join(subdir).join("data.parquet"), &buffer).unwrap();
        }
        let file = IndexedFile {
            path: "data.parquet".to_string(),
            size: buffer.len() as u64,
            num_rows: Some(1000),
            metadata_path: "data.parquet".to_string(),
        };
        let dataset = Dataset::from_uri(
            "test",
            vec![file],
            &format!("file://{}/data", dir.display()),
            &format!("file://{}/metadata", dir.display()),
        )
        .unwrap();
        (dataset, dir.join("data").join("data.parquet"))
    }

    async fn scan_error(dataset: &Dataset, scan_size_limit: u64) -> DatasetError {
        dataset
            .scan(Some(10), Some(0), scan_size_limit)
            .await
            .expect_err("the scan should fail")
    }

    #[tokio::test]
    async fn a_corrupt_page_header_is_an_unreadable_parquet() {
        let dir = tempfile::tempdir().unwrap();
        let (dataset, data_path) = dataset(dir.path());
        let mut bytes = std::fs::read(&data_path).unwrap();
        // the page header of the column chunk follows the 4 bytes of the "PAR1" magic
        bytes[4..20].fill(0xFF);
        std::fs::write(&data_path, bytes).unwrap();

        let err = scan_error(&dataset, u64::MAX).await;
        assert!(
            err.to_string().contains("Unexpected struct field type"),
            "{err}"
        );
        assert!(err.is_unreadable_parquet(), "{err}");
    }

    #[tokio::test]
    async fn a_corrupt_compressed_page_is_an_unreadable_parquet() {
        let dir = tempfile::tempdir().unwrap();
        let (dataset, data_path) = dataset(dir.path());
        let mut bytes = std::fs::read(&data_path).unwrap();
        // the snappy-compressed values of the page, after its header
        let footer_start = bytes.len() - 8 - 300;
        bytes[60..footer_start].fill(0xFF);
        std::fs::write(&data_path, bytes).unwrap();

        let err = scan_error(&dataset, u64::MAX).await;
        assert!(err.to_string().contains("snappy: corrupt input"), "{err}");
        assert!(err.is_unreadable_parquet(), "{err}");
    }

    #[tokio::test]
    async fn a_missing_file_is_not_an_unreadable_parquet() {
        let dir = tempfile::tempdir().unwrap();
        let (dataset, data_path) = dataset(dir.path());
        std::fs::remove_file(data_path).unwrap();

        let err = scan_error(&dataset, u64::MAX).await;
        assert!(
            matches!(err, DatasetError::Parquet(ParquetError::External(_))),
            "{err}"
        );
        assert!(!err.is_unreadable_parquet(), "{err}");
        assert!(!err.is_scan_size_exceeded(), "{err}");
    }

    #[tokio::test]
    async fn a_scan_over_the_size_limit_is_not_an_unreadable_parquet() {
        let dir = tempfile::tempdir().unwrap();
        let (dataset, _) = dataset(dir.path());

        let err = scan_error(&dataset, 1).await;
        assert!(err.is_scan_size_exceeded(), "{err}");
        assert!(!err.is_unreadable_parquet(), "{err}");
    }

    /// A Hub that answers every request with `response`
    async fn hub(response: &'static [u8]) -> String {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move {
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                tokio::spawn(async move {
                    let mut request = Vec::new();
                    let mut buf = [0u8; 1024];
                    while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                        match socket.read(&mut buf).await {
                            Ok(0) | Err(_) => return,
                            Ok(n) => request.extend_from_slice(&buf[..n]),
                        }
                    }
                    let _ = socket.write_all(response).await;
                });
            }
        });
        endpoint
    }

    #[tokio::test]
    async fn a_failed_or_short_hub_read_is_not_an_unreadable_parquet() {
        let failed = b"HTTP/1.1 500 Internal Server Error\r\ncontent-length: 0\r\n\r\n";
        // the range of the column chunk is longer than 4 bytes
        let short =
            b"HTTP/1.1 206 Partial Content\r\ncontent-length: 4\r\ncontent-range: bytes 4-7/4448\r\n\r\nPAR1";
        for response in [&failed[..], &short[..]] {
            let dir = tempfile::tempdir().unwrap();
            let (local, _) = dataset(dir.path());
            let dataset = Dataset::from_hub(
                "user/dataset",
                local.files,
                &format!("file://{}/metadata", dir.path().display()),
                None,
                None,
                Some(&hub(response).await),
            )
            .unwrap();

            let err = scan_error(&dataset, u64::MAX).await;
            assert!(
                matches!(err, DatasetError::Parquet(ParquetError::External(_))),
                "{err}"
            );
            assert!(!err.is_unreadable_parquet(), "{err}");
            assert!(!err.is_scan_size_exceeded(), "{err}");
        }
    }
}
