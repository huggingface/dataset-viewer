use bytes::Bytes;
use futures::future::BoxFuture;
use futures::Stream;
use std::ops::Range;
use std::sync::Arc;

use arrow::record_batch::RecordBatch;
use object_store::path::Path;
use object_store::{ObjectStore, ObjectStoreExt, OBJECT_STORE_COALESCE_DEFAULT};
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, RowSelection, RowSelector,
};
// ParquetObjectReader is deprecated in parquet 59 in favor of implementing AsyncFileReader
// directly (https://github.com/apache/arrow-rs/issues/10308); migrating is out of scope for
// this security bump.
#[allow(deprecated)]
use parquet::arrow::async_reader::{AsyncFileReader, ParquetObjectReader};
use parquet::arrow::ParquetRecordBatchStreamBuilder;
use parquet::arrow::ProjectionMask;
use parquet::errors::ParquetError;
use parquet::file::metadata::{
    PageIndexPolicy, ParquetMetaData, ParquetMetaDataReader, ParquetMetaDataWriter,
};

type Result<T, E = ParquetError> = std::result::Result<T, E>;

#[derive(Debug, thiserror::Error)]
#[error("Scan size limit exceeded: attempted to read {num_bytes} bytes, limit is {limit} bytes")]
pub struct ScanSizeExceeded {
    num_bytes: u64,
    limit: u64,
}

/// An external error, so that it is not taken for an error of the parquet file (see
/// `DatasetError::is_unreadable_parquet`)
pub fn scan_size_exceeded(num_bytes: u64, limit: u64) -> ParquetError {
    ParquetError::External(Box::new(ScanSizeExceeded { num_bytes, limit }))
}

struct LimitedAsyncReader<T: AsyncFileReader> {
    inner: T,
    scan_size_limit: u64,
}

impl<T: AsyncFileReader> LimitedAsyncReader<T> {
    pub fn new(inner: T, scan_size_limit: u64) -> Self {
        Self {
            inner,
            scan_size_limit,
        }
    }
}

impl<T: AsyncFileReader> AsyncFileReader for LimitedAsyncReader<T> {
    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, Result<Bytes>> {
        let num_bytes = range.end - range.start;
        if num_bytes > self.scan_size_limit {
            let limit = self.scan_size_limit;
            Box::pin(async move { Err(scan_size_exceeded(num_bytes, limit)) })
        } else {
            self.inner.get_bytes(range)
        }
    }

    fn get_byte_ranges(&mut self, ranges: Vec<Range<u64>>) -> BoxFuture<'_, Result<Vec<Bytes>>>
    where
        Self: Send,
    {
        let num_bytes: u64 = ranges.iter().map(|r| r.end - r.start).sum();
        if num_bytes > self.scan_size_limit {
            let limit = self.scan_size_limit;
            Box::pin(async move { Err(scan_size_exceeded(num_bytes, limit)) })
        } else {
            // The opendal object store issues one HTTP request per range, so a wide schema turns
            // into hundreds of requests per row group unless nearby ranges are merged first.
            let mut fetch_ranges = merge_ranges(&ranges, OBJECT_STORE_COALESCE_DEFAULT);
            let fetch_bytes: u64 = fetch_ranges.iter().map(|r| r.end - r.start).sum();
            if fetch_bytes > self.scan_size_limit {
                // the gaps do not fit in the limit: only merge ranges that touch, which adds no bytes
                fetch_ranges = merge_ranges(&ranges, 0);
            }
            if fetch_ranges.len() == ranges.len() {
                return self.inner.get_byte_ranges(ranges);
            }
            Box::pin(async move {
                let fetched = self.inner.get_byte_ranges(fetch_ranges.clone()).await?;
                Ok(slice_merged_ranges(&ranges, &fetch_ranges, &fetched))
            })
        }
    }

    fn get_metadata<'a>(
        &'a mut self,
        options: Option<&'a ArrowReaderOptions>,
    ) -> BoxFuture<'a, Result<Arc<ParquetMetaData>>> {
        self.inner.get_metadata(options)
    }
}

/// The store fetches several ranges in parallel: past this size, a merged range would turn
/// parallel downloads into one serial stream
const MAX_MERGED_RANGE_BYTES: u64 = 16 * 1024 * 1024;

/// Returns the sorted, non-overlapping ranges that cover `ranges`. Overlapping ranges are always
/// merged; ranges at most `coalesce` bytes apart are merged while the result stays under
/// `MAX_MERGED_RANGE_BYTES`
fn merge_ranges(ranges: &[Range<u64>], coalesce: u64) -> Vec<Range<u64>> {
    let mut sorted = ranges.to_vec();
    sorted.sort_unstable_by_key(|range| range.start);

    let mut merged: Vec<Range<u64>> = Vec::with_capacity(sorted.len());
    for range in sorted {
        match merged.last_mut() {
            Some(last)
                if range.start < last.end
                    || (range.start <= last.end.saturating_add(coalesce)
                        && range.end.max(last.end) - last.start <= MAX_MERGED_RANGE_BYTES) =>
            {
                last.end = last.end.max(range.end);
            }
            _ => merged.push(range),
        }
    }
    merged
}

/// Cuts each of `ranges` out of the bytes fetched for the merged `fetch_ranges`
fn slice_merged_ranges(
    ranges: &[Range<u64>],
    fetch_ranges: &[Range<u64>],
    fetched: &[Bytes],
) -> Vec<Bytes> {
    ranges
        .iter()
        .map(|range| {
            let idx = fetch_ranges.partition_point(|fetch| fetch.start <= range.start) - 1;
            let fetch_start = fetch_ranges[idx].start;
            let bytes = &fetched[idx];
            let end = ((range.end - fetch_start) as usize).min(bytes.len());
            let start = ((range.start - fetch_start) as usize).min(end);
            bytes.slice(start..end)
        })
        .collect()
}

pub async fn read_metadata(
    store: Arc<dyn ObjectStore>,
    path: impl Into<Path>,
    prefetch_hint: Option<usize>,
) -> Result<Arc<ParquetMetaData>> {
    let path = path.into();

    // configure the metadata reader with optionally reading the offset index if present
    #[allow(deprecated)]
    let mut object_reader = ParquetObjectReader::new(store.clone(), path.clone());
    let metadata_reader = ParquetMetaDataReader::new()
        .with_column_index_policy(PageIndexPolicy::Skip)
        .with_offset_index_policy(PageIndexPolicy::Optional)
        .with_prefetch_hint(prefetch_hint);

    Ok(Arc::new(
        load_metadata(metadata_reader, &mut object_reader).await?,
    ))
}

/// Reads the metadata with the offset index, and reads it again without the offset index if that fails.
#[allow(deprecated)]
async fn load_metadata(
    mut metadata_reader: ParquetMetaDataReader,
    object_reader: &mut ParquetObjectReader,
) -> Result<ParquetMetaData> {
    // pyarrow writes metadata only parquet files without adjusting offset_index_offset to
    // correspond to the actual location in the newly written metadata only file
    if let Err(err) = metadata_reader
        .try_load_via_suffix(&mut *object_reader)
        .await
    {
        // expecting a External(Generic { source: InvalidRange { source: StartTooLarge { .. } } })
        // error here if the offset index is corrupted; retry without reading the offset index
        if is_hub_read_error(&err) {
            return Err(err);
        }
        metadata_reader = metadata_reader.with_offset_index_policy(PageIndexPolicy::Skip);
        metadata_reader
            .try_load_via_suffix(&mut *object_reader)
            .await?;
    }
    metadata_reader.finish()
}

/// Whether a metadata read failed on a request to the Hub (a timeout, a reset connection, a 5xx after the
/// retries), not on a corrupt offset index: reading the file again without the offset index would succeed and
/// keep metadata without the page index, so the scans of the file would count whole row groups.
fn is_hub_read_error(err: &ParquetError) -> bool {
    let mut source: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(cause) = source {
        if cause.is::<opendal::Error>() {
            return true;
        }
        // the source() of an io::Error skips the error it wraps
        source = match cause
            .downcast_ref::<std::io::Error>()
            .and_then(|io_err| io_err.get_ref())
        {
            Some(inner) => Some(inner),
            None => cause.source(),
        };
    }
    false
}

// TODO(kszucs): consider to return with the PutResult's ETag
pub async fn write_metadata(
    metadata: Arc<ParquetMetaData>,
    store: Arc<dyn ObjectStore>,
    path: impl Into<Path>,
) -> Result<()> {
    // Use ParquetMetaDataWriter to serialize the metadata into in-memory buffer
    let mut buffer = Vec::new();
    let writer = ParquetMetaDataWriter::new(&mut buffer, &metadata);
    writer.finish()?;

    // Upload the metadata buffer to the metadata store
    store.put(&path.into(), buffer.into()).await?;
    Ok(())
}

/// Returns the number of bytes a scan of `limit` rows from `offset` decodes from a file: the column
/// chunks of the row groups holding these rows, or only their pages holding them when the file has
/// a page index, as the reader selects them. The bytes are uncompressed: a page that compresses
/// well downloads little but takes its uncompressed size in memory once decoded.
pub fn scan_size(metadata: &ParquetMetaData, offset: u64, limit: u64) -> u64 {
    let end = offset.saturating_add(limit);
    let mut row_group_start = 0u64;
    let mut num_bytes = 0u64;
    for (row_group_idx, row_group) in metadata.row_groups().iter().enumerate() {
        if row_group_start >= end {
            break;
        }
        let row_group_end = row_group_start + row_group.num_rows() as u64;
        if row_group_end > offset {
            let skip = offset.saturating_sub(row_group_start) as usize;
            let select = (end.min(row_group_end) - row_group_start) as usize - skip;
            let selection =
                RowSelection::from(vec![RowSelector::skip(skip), RowSelector::select(select)]);
            let offset_index = metadata.offset_index().map(|index| &index[row_group_idx]);
            for (column_idx, column) in row_group.columns().iter().enumerate() {
                let (chunk_start, chunk_size) = column.byte_range();
                let pages = offset_index
                    .map(|columns| columns[column_idx].page_locations().as_slice())
                    .unwrap_or_default();
                let compressed_bytes = match pages.first() {
                    None => chunk_size,
                    Some(first) => {
                        // the dictionary page is before the first data page, and is read with any page
                        let dictionary_bytes = first.offset as u64 - chunk_start;
                        let page_bytes: u64 = selection
                            .scan_ranges(pages)
                            .iter()
                            .map(|range| range.end - range.start)
                            .sum();
                        dictionary_bytes + page_bytes
                    }
                };
                // the pages of a column chunk compress alike: its ratio gives their decoded size
                let compressed = column.compressed_size().max(1);
                let uncompressed = column.uncompressed_size().max(compressed);
                num_bytes +=
                    (compressed_bytes as u128 * uncompressed as u128 / compressed as u128) as u64;
            }
        }
        row_group_start = row_group_end;
    }
    num_bytes
}

pub fn read_batch_stream(
    store: Arc<dyn ObjectStore>,
    path: impl Into<Path>,
    metadata: Arc<ParquetMetaData>,
    offset: u64,
    limit: u64,
    scan_size_limit: u64,
    file_size: u64,
) -> Result<impl Stream<Item = Result<RecordBatch>>> {
    let path = path.into();
    #[allow(deprecated)]
    let mut reader = ParquetObjectReader::new(store, path.clone())
        .with_preload_offset_index(false)
        .with_preload_column_index(false);

    // use file_size to ensure that only bounded range requests are used
    reader = reader.with_file_size(file_size);
    let limited_reader = LimitedAsyncReader::new(reader, scan_size_limit);
    // the page index configuration here shouldn't matter since the metadata is already
    // read and stored in the ParquetFile struct
    let reader_options =
        ArrowReaderOptions::default().with_page_index_policy(PageIndexPolicy::Optional);
    let reader_metadata = ArrowReaderMetadata::try_new(metadata, reader_options)?;

    // TODO(kszucs): projection pushdown can be handled here if needed
    // let parquet_schema = reader_metadata.metadata().file_metadata().schema_descr();
    // let parquet_fields = ProjectionMask::leaves(parquet_schema, [0]);
    let parquet_fields = ProjectionMask::all();
    let batch_stream =
        ParquetRecordBatchStreamBuilder::new_with_metadata(limited_reader, reader_metadata)
            .with_projection(parquet_fields)
            .with_offset(offset as usize)
            .with_limit(limit as usize)
            .build()?;
    Ok(batch_stream)
}

/// Checks if a parquet file is written with content-defined chunking (CDC).
///
/// CDC parquet files have variable-sized pages (not fixed 1MB blocks),
/// which enables more efficient data transfers and storage.
///
/// Detection criteria (checked in order):
/// 1. Check for pyarrow-specific `use_content_defined_chunking` metadata key
/// 2. Page index must be present (offset_index available)
/// 3. At least one column must have multiple pages with variable sizes
/// 4. Page sizes must vary significantly (not all the same within ~5% tolerance)
pub fn is_content_defined_chunked(metadata: &ParquetMetaData) -> bool {
    // First, check for pyarrow-specific metadata marker
    if let Some(file_metadata) = metadata.file_metadata().key_value_metadata() {
        for kv in file_metadata.iter() {
            if kv.key == "use_content_defined_chunking" {
                return true;
            }
        }
    }

    // Check if offset index is present (indicates page index was written)
    let offset_index = match metadata.offset_index() {
        Some(idx) => idx,
        None => return false,
    };

    let mut variable_size_columns = 0;

    // Iterate through row groups and columns
    for row_group_offset_index in offset_index.iter() {
        for column_offset_index in row_group_offset_index.iter() {
            let page_locations = column_offset_index.page_locations();

            if page_locations.is_empty() {
                continue;
            }

            // Check if page sizes vary within this column
            if is_variable_page_size(page_locations) {
                variable_size_columns += 1;
            }
        }
    }

    // A file is considered content-defined chunked if:
    // - It has at least one column with variable page sizes
    // - AND at least 50% of columns have variable sizes (to handle edge cases)
    if metadata.num_row_groups() == 0 {
        return false;
    }
    let num_columns = metadata.row_group(0).num_columns();

    if num_columns == 0 {
        return false;
    }

    let ratio = variable_size_columns as f64 / num_columns as f64;
    ratio >= 0.5
}

/// Checks if page sizes vary within a column chunk.
/// Returns true if there's significant variation (> 5% coefficient of variation).
fn is_variable_page_size(
    page_locations: &[parquet::file::page_index::offset_index::PageLocation],
) -> bool {
    if page_locations.len() <= 1 {
        // Single page - can't determine variation
        return false;
    }

    let sizes: Vec<i32> = page_locations
        .iter()
        .map(|pl| pl.compressed_page_size)
        .collect();

    // Calculate average size
    let avg_size = sizes.iter().sum::<i32>() as f64 / sizes.len() as f64;

    if avg_size == 0.0 {
        return false;
    }

    // Calculate coefficient of variation
    let variance = sizes
        .iter()
        .map(|s| ((*s as f64) - avg_size).powi(2))
        .sum::<f64>()
        / sizes.len() as f64;
    let std_dev = variance.sqrt();
    let cv = std_dev / avg_size;

    // If coefficient of variation > 5%, consider it variable
    cv > 0.05
}

/// Checks if a parquet file has content-defined chunking from raw bytes.
///
/// This is a wrapper around `is_content_defined_chunked` that parses the metadata from bytes.
pub fn is_content_defined_chunked_from_bytes(
    metadata_bytes: &[u8],
) -> std::result::Result<bool, ParquetError> {
    // Parse the Parquet metadata using the parquet crate's ParquetMetaDataReader
    let metadata = ParquetMetaDataReader::new()
        .with_offset_index_policy(PageIndexPolicy::Optional)
        .parse_and_finish(&Bytes::from(metadata_bytes.to_vec()))?;

    // Use our existing detection logic
    Ok(is_content_defined_chunked(&metadata))
}

/// Reads parquet metadata from an hf:// URL using opendal's Huggingface backend (XET).
/// Only reads the parquet footer (~8KB) instead of downloading the full file.
pub async fn read_metadata_from_hub(
    path: &str,
    hf_token: Option<&str>,
    hf_endpoint: Option<&str>,
) -> std::result::Result<Arc<ParquetMetaData>, ParquetError> {
    if !path.starts_with("hf://datasets/") {
        return Err(ParquetError::General("Invalid hf:// URL".to_string()));
    }

    let rest = &path["hf://datasets/".len()..];

    // Parse hf://datasets/<repo_id>[@<revision>]/<file_path>
    // where repo_id = <username>/<dataset_name>
    let (repo_id, revision, file_path) = if let Some(at_idx) = rest.find('@') {
        // Has revision: <repo_id>@<revision>/<file_path>
        let repo_id_candidate = &rest[..at_idx];
        if !repo_id_candidate.contains('/') {
            return Err(ParquetError::General(
                "repo_id must be in 'username/dataset_name' format".to_string(),
            ));
        }

        let after_at = &rest[at_idx + 1..];
        let slash_idx = after_at.find('/').ok_or_else(|| {
            ParquetError::General(
                "missing '/' after revision (expected format: <repo_id>@<revision>/<file_path>)"
                    .to_string(),
            )
        })?;

        let rev = &after_at[..slash_idx];
        let fpath = &after_at[slash_idx + 1..];

        if rev.is_empty() || fpath.is_empty() {
            return Err(ParquetError::General(
                "revision and file_path must not be empty".to_string(),
            ));
        }

        (repo_id_candidate, rev, fpath)
    } else {
        // No revision: <repo_id>/<file_path>
        // repo_id contains one '/' so we need the SECOND slash
        let first_slash = rest
            .find('/')
            .ok_or_else(|| ParquetError::General("repo_id is missing".to_string()))?;

        let second_slash = rest[first_slash + 1..]
            .find('/')
            .map(|i| i + first_slash + 1)
            .ok_or_else(|| ParquetError::General("file_path is missing".to_string()))?;

        let repo_id = &rest[..second_slash];
        let file_path = &rest[second_slash + 1..];

        if file_path.is_empty() {
            return Err(ParquetError::General(
                "file_path must not be empty".to_string(),
            ));
        }

        (repo_id, "main", file_path)
    };

    let endpoint = hf_endpoint.unwrap_or("https://huggingface.co");
    let mut builder = opendal::services::Huggingface::default()
        // upstream opendal defaults to xet downloads; keep the plain HTTP path the fork used
        .download_mode("http")
        .repo_type("dataset")
        .repo_id(repo_id)
        .revision(revision)
        .endpoint(endpoint);

    if let Some(token) = hf_token {
        builder = builder.token(token);
    }

    let operator = crate::hub::hub_operator(builder)
        .map_err(|e| ParquetError::General(format!("opendal: {}", e)))?;
    let store = Arc::new(object_store_opendal::OpendalStore::new(operator));

    let obj: Path = file_path.into();

    // Use ParquetObjectReader from the parquet crate to handle footer reading via range requests
    let file_size = store
        .head(&obj)
        .await
        .map_err(|e| ParquetError::General(format!("head: {}", crate::hub::error_chain(&e))))?
        .size as u64;
    #[allow(deprecated)]
    let mut object_reader = ParquetObjectReader::new(store, obj)
        .with_file_size(file_size)
        .with_preload_offset_index(true);

    let metadata_reader = ParquetMetaDataReader::new()
        .with_column_index_policy(PageIndexPolicy::Skip)
        .with_offset_index_policy(PageIndexPolicy::Optional);

    Ok(Arc::new(
        load_metadata(metadata_reader, &mut object_reader).await?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{ArrayRef, Int64Array, StringArray};
    use futures::TryStreamExt;
    use parquet::arrow::ArrowWriter;
    use std::sync::Mutex;

    /// In-memory parquet file recording every range it is asked for
    struct CountingReader {
        data: Bytes,
        requested: Arc<Mutex<Vec<Range<u64>>>>,
    }

    impl AsyncFileReader for CountingReader {
        fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, Result<Bytes>> {
            self.requested.lock().unwrap().push(range.clone());
            let bytes = self.data.slice(range.start as usize..range.end as usize);
            Box::pin(async move { Ok(bytes) })
        }

        fn get_metadata<'a>(
            &'a mut self,
            _options: Option<&'a ArrowReaderOptions>,
        ) -> BoxFuture<'a, Result<Arc<ParquetMetaData>>> {
            unimplemented!("the tests pass the metadata to the stream builder")
        }
    }

    fn wide_parquet(num_columns: usize, num_rows: i64) -> (Bytes, RecordBatch) {
        let columns: Vec<(String, ArrayRef)> = (0..num_columns)
            .map(|i| {
                let array: ArrayRef = if i % 2 == 0 {
                    Arc::new(Int64Array::from_iter_values(0..num_rows))
                } else {
                    Arc::new(StringArray::from_iter_values(
                        (0..num_rows).map(|r| format!("row {r} column {i}")),
                    ))
                };
                (format!("c{i}"), array)
            })
            .collect();
        let batch = RecordBatch::try_from_iter(columns).unwrap();
        let mut buffer = Vec::new();
        let mut writer = ArrowWriter::try_new(&mut buffer, batch.schema(), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        (Bytes::from(buffer), batch)
    }

    async fn read(
        data: Bytes,
        even_columns_only: bool,
        scan_size_limit: u64,
    ) -> (Vec<RecordBatch>, Vec<Range<u64>>) {
        let metadata = Arc::new(
            ParquetMetaDataReader::new()
                .parse_and_finish(&data)
                .unwrap(),
        );
        let requested = Arc::new(Mutex::new(Vec::new()));
        let reader = CountingReader {
            data,
            requested: requested.clone(),
        };

        let reader_metadata =
            ArrowReaderMetadata::try_new(metadata, ArrowReaderOptions::default()).unwrap();
        let schema = reader_metadata.metadata().file_metadata().schema_descr();
        let projection = if even_columns_only {
            ProjectionMask::roots(schema, (0..schema.num_columns()).step_by(2))
        } else {
            ProjectionMask::all()
        };
        let limited_reader = LimitedAsyncReader::new(reader, scan_size_limit);
        let batches =
            ParquetRecordBatchStreamBuilder::new_with_metadata(limited_reader, reader_metadata)
                .with_projection(projection)
                .build()
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
        let requested = requested.lock().unwrap().clone();
        (batches, requested)
    }

    #[test]
    fn merge_ranges_merges_close_ranges_only() {
        assert_eq!(merge_ranges(&[], 10), Vec::<Range<u64>>::new());
        assert_eq!(
            merge_ranges(&[30..40, 0..10, 15..20], 5),
            vec![0..20, 30..40]
        );
        assert_eq!(merge_ranges(&[0..10, 5..8, 8..30], 0), vec![0..30]);
        assert_eq!(merge_ranges(&[0..10, 11..20], 0), vec![0..10, 11..20]);

        let mib = 1024 * 1024;
        assert_eq!(
            merge_ranges(&[0..10 * mib, 10 * mib..20 * mib, 20 * mib..21 * mib], 0),
            vec![0..10 * mib, 10 * mib..21 * mib],
            "merged ranges stay under MAX_MERGED_RANGE_BYTES"
        );
        assert_eq!(
            merge_ranges(&[0..mib, 0..20 * mib, mib..2 * mib], 0),
            vec![0..20 * mib],
            "overlapping ranges are merged past the cap"
        );
    }

    #[test]
    fn slice_merged_ranges_handles_ranges_sharing_a_start_past_the_cap() {
        let mib: u64 = 1024 * 1024;
        let ranges = vec![0..20 * mib, 0..mib, mib..2 * mib, 30 * mib..30 * mib];
        let fetch_ranges = merge_ranges(&ranges, 0);
        let data = Bytes::from((0..31 * mib).map(|i| i as u8).collect::<Vec<_>>());
        let fetched: Vec<Bytes> = fetch_ranges
            .iter()
            .map(|r| data.slice(r.start as usize..r.end as usize))
            .collect();
        let sliced = slice_merged_ranges(&ranges, &fetch_ranges, &fetched);
        for (range, bytes) in ranges.iter().zip(sliced) {
            assert_eq!(bytes, data.slice(range.start as usize..range.end as usize));
        }
    }

    #[test]
    fn slice_merged_ranges_returns_the_requested_bytes() {
        let ranges = vec![30..40, 0..10, 15..20, 5..8];
        let fetch_ranges = merge_ranges(&ranges, 5);
        let data = Bytes::from((0..50u8).collect::<Vec<_>>());
        let fetched: Vec<Bytes> = fetch_ranges
            .iter()
            .map(|r| data.slice(r.start as usize..r.end as usize))
            .collect();
        let sliced = slice_merged_ranges(&ranges, &fetch_ranges, &fetched);
        for (range, bytes) in ranges.iter().zip(sliced) {
            assert_eq!(bytes, data.slice(range.start as usize..range.end as usize));
        }
    }

    #[tokio::test]
    async fn wide_row_group_is_read_in_one_request() {
        let (data, expected) = wide_parquet(200, 10);
        let (batches, requested) = read(data, false, u64::MAX).await;

        assert_eq!(
            requested.len(),
            1,
            "column chunks should be fetched in one range"
        );
        let batch = arrow::compute::concat_batches(&expected.schema(), &batches).unwrap();
        assert_eq!(batch, expected);
    }

    #[tokio::test]
    async fn only_touching_ranges_are_merged_when_gaps_exceed_the_scan_size_limit() {
        // reading every other column leaves gaps that merging would download too
        let (data, _) = wide_parquet(200, 10);
        let (_, merged) = read(data.clone(), true, u64::MAX).await;
        assert_eq!(merged.len(), 1);
        let merged_bytes = merged[0].end - merged[0].start;

        let (batches, requested) = read(data, true, merged_bytes - 1).await;
        assert_eq!(requested.len(), 100);
        let requested_bytes: u64 = requested.iter().map(|r| r.end - r.start).sum();
        assert!(requested_bytes < merged_bytes);
        assert_eq!(batches.iter().map(|b| b.num_columns()).max(), Some(100));
    }

    /// 400 rows in 4 row groups of 100 rows, in pages of 10 rows
    fn paged_parquet() -> Bytes {
        let batch = RecordBatch::try_from_iter([(
            "text",
            Arc::new(StringArray::from_iter_values(
                (0..400).map(|r| format!("{r:>1000}")),
            )) as ArrayRef,
        )])
        .unwrap();
        let properties = parquet::file::properties::WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_data_page_row_count_limit(10)
            .set_write_batch_size(10)
            .set_max_row_group_row_count(Some(100))
            .build();
        let mut buffer = Vec::new();
        let mut writer =
            ArrowWriter::try_new(&mut buffer, batch.schema(), Some(properties)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        Bytes::from(buffer)
    }

    fn metadata_of(data: &Bytes, policy: PageIndexPolicy) -> ParquetMetaData {
        ParquetMetaDataReader::new()
            .with_offset_index_policy(policy)
            .parse_and_finish(data)
            .unwrap()
    }

    #[test]
    fn scan_size_counts_the_row_groups_holding_the_rows() {
        let metadata = metadata_of(&paged_parquet(), PageIndexPolicy::Skip);
        let row_group = |i: usize| metadata.row_group(i).compressed_size() as u64;
        assert_eq!(scan_size(&metadata, 0, 10), row_group(0));
        assert_eq!(scan_size(&metadata, 90, 20), row_group(0) + row_group(1));
        assert_eq!(
            scan_size(&metadata, 0, 400),
            (0..4).map(row_group).sum::<u64>()
        );
        assert_eq!(scan_size(&metadata, 400, 10), 0);
    }

    #[test]
    fn scan_size_counts_only_the_pages_holding_the_rows() {
        let metadata = metadata_of(&paged_parquet(), PageIndexPolicy::Required);
        let pages = metadata.offset_index().unwrap()[0][0].page_locations();
        assert_eq!(pages.len(), 10);
        let page = |i: usize| pages[i].compressed_page_size as u64;
        assert_eq!(scan_size(&metadata, 0, 10), page(0));
        assert_eq!(scan_size(&metadata, 15, 10), page(1) + page(2));
    }

    #[test]
    fn scan_size_counts_the_decoded_bytes_of_compressed_pages() {
        // one row group of 100 rows of 10 kB that compress to almost nothing
        let batch = RecordBatch::try_from_iter([(
            "text",
            Arc::new(StringArray::from_iter_values(
                (0..100).map(|_| "a".repeat(10_000)),
            )) as ArrayRef,
        )])
        .unwrap();
        let properties = parquet::file::properties::WriterProperties::builder()
            .set_dictionary_enabled(false)
            .set_compression(parquet::basic::Compression::SNAPPY)
            .build();
        let mut buffer = Vec::new();
        let mut writer =
            ArrowWriter::try_new(&mut buffer, batch.schema(), Some(properties)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        let metadata = metadata_of(&Bytes::from(buffer), PageIndexPolicy::Skip);
        let column = metadata.row_group(0).column(0);
        assert!(column.uncompressed_size() > 10 * column.compressed_size());
        assert!(
            scan_size(&metadata, 0, 100) >= 1_000_000,
            "the decoded rows take 1 MB"
        );
    }

    /// An in-memory store whose bounded range reads (the offset index, after the footer read
    /// by suffix) fail as a body read from the Hub fails after its retries.
    #[derive(Debug)]
    struct FailingRangeStore(object_store::memory::InMemory);

    impl std::fmt::Display for FailingRangeStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("FailingRangeStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for FailingRangeStore {
        async fn put_opts(
            &self,
            location: &Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.0.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.0.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            if let Some(object_store::GetRange::Bounded(_)) = options.range {
                let err = opendal::Error::new(opendal::ErrorKind::Unexpected, "send http request")
                    .set_persistent();
                // the error OpendalStore gives when a chunk of the body fails
                return Err(object_store::Error::Generic {
                    store: "IoError",
                    source: Box::new(std::io::Error::other(err)),
                });
            }
            self.0.get_opts(location, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<'static, object_store::Result<Path>>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<Path>> {
            self.0.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.0.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.0.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &Path,
            to: &Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.0.copy_opts(from, to, options).await
        }
    }

    #[tokio::test]
    async fn read_metadata_fails_when_the_offset_index_read_fails() {
        let store = FailingRangeStore(object_store::memory::InMemory::new());
        store
            .put(&Path::from("file.parquet"), paged_parquet().into())
            .await
            .unwrap();

        let result = read_metadata(Arc::new(store), "file.parquet", None).await;

        let err = result.expect_err("the metadata must not be kept without the page index");
        assert!(is_hub_read_error(&err), "{err}");
    }

    #[tokio::test]
    async fn read_metadata_skips_an_offset_index_beyond_the_file() {
        // a footer written without its offset index, which points at the offsets of the
        // original file, like the metadata only files of pyarrow
        let metadata = metadata_of(&paged_parquet(), PageIndexPolicy::Skip);
        let mut buffer = Vec::new();
        ParquetMetaDataWriter::new(&mut buffer, &metadata)
            .finish()
            .unwrap();
        let store = object_store::memory::InMemory::new();
        store
            .put(&Path::from("file.parquet"), Bytes::from(buffer).into())
            .await
            .unwrap();

        let metadata = read_metadata(Arc::new(store), "file.parquet", None)
            .await
            .unwrap();

        assert_eq!(metadata.file_metadata().num_rows(), 400);
        assert!(metadata.offset_index().is_none());
    }
}
