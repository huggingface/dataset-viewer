use std::sync::LazyLock;
use std::time::Duration;

use opendal::layers::RetryLayer;
use opendal::services::Huggingface;
use opendal::{HttpTransporter, OperationContext, Operator};
use opendal_http_transport_reqwest::ReqwestTransport;

/// A connection to the Hub or its CDN takes milliseconds: a connection that is not up after this is lost.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// The longest wait for the response headers or for the next chunk of the body. The ranges are page or column
/// chunk reads of a few MB, which the CDN serves in less than a second: without a bound, a stuck connection holds
/// the query, its memory and its slot of the rows budget for minutes, until something else drops the connection.
const READ_TIMEOUT: Duration = Duration::from_secs(15);
/// Retries of the temporary errors (connection errors, read timeouts, 5xx): the first after 0.5 to 1 s, the second
/// after 1 to 1.5 s. A request stuck on every attempt fails after about 50 s, under the 60 s idle timeout of the
/// load balancer, so the query frees its slot before the client gets a 504. A retry gets another connection of the
/// pool, as the stuck one is still busy. Each chunk of a body gets its own retries, so a body that stalls again and
/// again can take longer.
const RETRY_MAX_TIMES: usize = 2;
const RETRY_MIN_DELAY: Duration = Duration::from_millis(500);
const RETRY_MAX_DELAY: Duration = Duration::from_secs(4);

// one client for all the datasets, to reuse the connections across the queries
static HUB_TRANSPORT: LazyLock<HttpTransporter> = LazyLock::new(|| hub_transport(READ_TIMEOUT));

fn hub_transport(read_timeout: Duration) -> HttpTransporter {
    let client = reqwest::Client::builder()
        .connect_timeout(CONNECT_TIMEOUT)
        .read_timeout(read_timeout)
        .build()
        .expect("the reqwest client must build with these options");
    HttpTransporter::new(ReqwestTransport::new(client))
}

fn retry_layer() -> RetryLayer {
    RetryLayer::new()
        .with_jitter()
        .with_max_times(RETRY_MAX_TIMES)
        .with_min_delay(RETRY_MIN_DELAY)
        .with_max_delay(RETRY_MAX_DELAY)
}

/// The operator that reads the files of a repository on the Hub, with the timeouts and the retries above.
pub fn hub_operator(builder: Huggingface) -> opendal::Result<Operator> {
    Ok(with_transport_and_retries(
        Operator::new(builder)?,
        HUB_TRANSPORT.clone(),
        retry_layer(),
    ))
}

fn with_transport_and_retries(
    operator: Operator,
    transport: HttpTransporter,
    retry: RetryLayer,
) -> Operator {
    operator
        .with_context(OperationContext::new().with_http_transport(transport))
        .layer(retry)
}

/// The message of an error and of all its sources: the top message of a failed read, such as "error sending
/// request", does not tell the cause (a timeout, a reset connection, a DNS failure).
pub fn error_chain(err: &dyn std::error::Error) -> String {
    let mut message = err.to_string();
    let mut source = err.source();
    while let Some(cause) = source {
        let cause_message = cause.to_string();
        // most errors already repeat the message of their source
        if !message.contains(&cause_message) {
            message.push_str(": ");
            message.push_str(&cause_message);
        }
        source = cause.source();
    }
    message
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    const BODY: &[u8] = b"0123456789";

    /// A Hub that never answers the first `stuck` requests, and serves the file to the others.
    async fn flaky_hub(stuck: usize) -> (String, Arc<AtomicUsize>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let requests = Arc::new(AtomicUsize::new(0));
        let counter = requests.clone();
        tokio::spawn(async move {
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                let counter = counter.clone();
                tokio::spawn(async move {
                    let mut request = Vec::new();
                    let mut buf = [0u8; 1024];
                    while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                        match socket.read(&mut buf).await {
                            Ok(0) | Err(_) => return,
                            Ok(n) => request.extend_from_slice(&buf[..n]),
                        }
                    }
                    if counter.fetch_add(1, Ordering::SeqCst) < stuck {
                        // keep the connection open without a response, like the stuck requests in production
                        tokio::time::sleep(Duration::from_secs(3600)).await;
                        return;
                    }
                    let head = format!(
                        "HTTP/1.1 200 OK\r\ncontent-length: {}\r\ncontent-type: application/octet-stream\r\n\r\n",
                        BODY.len()
                    );
                    let _ = socket.write_all(head.as_bytes()).await;
                    let _ = socket.write_all(BODY).await;
                });
            }
        });
        (endpoint, requests)
    }

    fn operator(endpoint: &str, read_timeout: Duration) -> Operator {
        let builder = Huggingface::default()
            .download_mode("http")
            .repo_type("dataset")
            .repo_id("user/dataset")
            .endpoint(endpoint);
        with_transport_and_retries(
            Operator::new(builder).unwrap(),
            hub_transport(read_timeout),
            retry_layer()
                .with_min_delay(Duration::from_millis(10))
                .with_max_delay(Duration::from_millis(20)),
        )
    }

    #[tokio::test]
    async fn a_stuck_request_times_out_and_is_retried() {
        let (endpoint, requests) = flaky_hub(2).await;
        let op = operator(&endpoint, Duration::from_millis(200));

        let data = tokio::time::timeout(Duration::from_secs(10), op.read("file.parquet"))
            .await
            .expect("the stuck requests must time out")
            .unwrap();

        assert_eq!(data.to_vec(), BODY);
        assert_eq!(requests.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn a_read_fails_after_the_last_retry_with_the_cause() {
        let (endpoint, requests) = flaky_hub(usize::MAX).await;
        let op = operator(&endpoint, Duration::from_millis(200));

        let err = tokio::time::timeout(Duration::from_secs(10), op.read("file.parquet"))
            .await
            .expect("the stuck requests must time out")
            .unwrap_err();

        assert_eq!(requests.load(Ordering::SeqCst), RETRY_MAX_TIMES + 1);
        assert!(!err.is_temporary(), "the retries ended: {err}");
        let message = error_chain(&err);
        assert!(message.contains("operation timed out"), "{message}");
    }

    #[test]
    fn the_hub_operator_builds() {
        let builder = Huggingface::default()
            .download_mode("http")
            .repo_type("dataset")
            .repo_id("user/dataset");
        hub_operator(builder).unwrap();
    }

    #[test]
    fn error_chain_adds_the_sources_once() {
        #[derive(Debug)]
        struct Outer(std::io::Error, &'static str);
        impl std::fmt::Display for Outer {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(self.1)
            }
        }
        impl std::error::Error for Outer {
            fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
                Some(&self.0)
            }
        }
        let cause = || std::io::Error::new(std::io::ErrorKind::TimedOut, "operation timed out");

        let err = Outer(cause(), "error sending request");
        assert_eq!(
            error_chain(&err),
            "error sending request: operation timed out"
        );

        let err = Outer(cause(), "error sending request: operation timed out");
        assert_eq!(
            error_chain(&err),
            "error sending request: operation timed out"
        );
    }
}
