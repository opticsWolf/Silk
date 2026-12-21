// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The HTTP half of a host: `/health`, the token-guarded `/admin/*` routes,
//! bobine's `/v1/convert` and `/v1/models`, and the announcement line a host
//! prints on its stdout when it is up.

use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::AsyncBufReadExt;

use super::supervisor::{Pin, Sidecar};
use super::{
    ConvertRequest, ConvertResponse, OnnxConverterLease, OnnxError, OnnxModelRequest, CONVERT_TIMEOUT,
    HEALTH_TIMEOUT, TAIL_LINES,
};

impl OnnxConverterLease {
    /// Convert one document: `POST {convert_url}`, and the final NDJSON line.
    ///
    /// The answer is a stream — one `{page, total}` line per page as bobine
    /// works, then the result or an `{error, path}` — so it is read whole and
    /// its lines are told apart here. A progress line is not a result, an
    /// `error` line is the host's refusal in its own words, and the last line
    /// that is neither is the document.
    pub async fn convert(&self, req: &ConvertRequest) -> Result<ConvertResponse, OnnxError> {
        let call = format!("POST {}", self.convert_url);
        let answer =
            self.client.post(&self.convert_url).json(req).timeout(CONVERT_TIMEOUT).send().await.map_err(
                |err| OnnxError::Admin { call: call.clone(), status: None, detail: err.to_string() },
            )?;
        let status = answer.status();
        let body = answer.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(OnnxError::Admin {
                call,
                status: Some(status.as_u16()),
                detail: first_answer_line(&body),
            });
        }
        let mut converted: Option<ConvertResponse> = None;
        for line in body.lines().map(str::trim).filter(|line| !line.is_empty()) {
            let Ok(value) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            if let Some(error) = value.get("error").and_then(Value::as_str) {
                return Err(OnnxError::Admin {
                    call,
                    status: Some(status.as_u16()),
                    detail: error.to_string(),
                });
            }
            // `{page, total}` is progress, not an answer.
            if value.get("page").is_some() {
                continue;
            }
            match serde_json::from_value::<ConvertResponse>(value) {
                Ok(parsed) => converted = Some(parsed),
                Err(err) => {
                    return Err(OnnxError::Admin {
                        call,
                        status: Some(status.as_u16()),
                        detail: format!("the answer is not a conversion: {err}"),
                    })
                }
            }
        }
        converted.ok_or_else(|| OnnxError::Admin {
            call,
            status: Some(status.as_u16()),
            detail: format!("the answer carried no document: {}", first_answer_line(&body)),
        })
    }

    /// The converter host's `/health`: `engine`, versions, device, ORT state
    /// and `warm_converters[]` (its own shape — bobine has no model section).
    pub async fn health(&self) -> Result<Value, OnnxError> {
        let call = format!("GET {}/health", self.base_url);
        let answer = self
            .client
            .get(format!("{}/health", self.base_url))
            .timeout(HEALTH_TIMEOUT)
            .send()
            .await
            .map_err(|err| OnnxError::Admin { call: call.clone(), status: None, detail: err.to_string() })?;
        let status = answer.status();
        let body: Value = answer.json().await.unwrap_or(Value::Null);
        if !status.is_success() {
            return Err(OnnxError::Admin {
                call,
                status: Some(status.as_u16()),
                detail: error_detail(&body),
            });
        }
        Ok(body)
    }

    /// The models an **embroider** host can serve: `GET {base_url}/v1/models`.
    ///
    /// The `embroider` plugin lists what it was started with and what a
    /// request has opened since, without opening one. The bobine converter
    /// host does not serve this route; use [`health`](Self::health) for its
    /// `warm_converters` rows.
    pub async fn list_models(&self) -> Result<Vec<Value>, OnnxError> {
        let call = format!("GET {}/v1/models", self.base_url);
        let answer = self
            .client
            .get(format!("{}/v1/models", self.base_url))
            .timeout(HEALTH_TIMEOUT)
            .send()
            .await
            .map_err(|err| OnnxError::Admin { call: call.clone(), status: None, detail: err.to_string() })?;
        let status = answer.status();
        let body: Value = answer.json().await.unwrap_or(Value::Null);
        if !status.is_success() {
            return Err(OnnxError::Admin {
                call,
                status: Some(status.as_u16()),
                detail: error_detail(&body),
            });
        }
        Ok(body.get("data").and_then(Value::as_array).cloned().unwrap_or_default())
    }
}

/// The HTTP client every host call goes through, and the bound `/admin/load`
/// gets. Cheap to clone: `reqwest::Client` is a handle.
#[derive(Clone)]
pub(crate) struct SidecarClient {
    pub(super) http: reqwest::Client,
    load_timeout: Duration,
}

impl SidecarClient {
    pub(super) fn new(load_timeout: Duration) -> SidecarClient {
        SidecarClient {
            http: reqwest::Client::builder()
                .connect_timeout(Duration::from_secs(5))
                .build()
                .unwrap_or_default(),
            load_timeout,
        }
    }

    /// One `/health` call, bounded: it never opens a model, so it answers at
    /// once or not at all.
    pub(super) async fn health(&self, base_url: &str) -> Result<Value, OnnxError> {
        let answer =
            self.http.get(format!("{base_url}/health")).timeout(HEALTH_TIMEOUT).send().await.map_err(
                |err| OnnxError::Admin {
                    call: format!("GET {base_url}/health"),
                    status: None,
                    detail: err.to_string(),
                },
            )?;
        let status = answer.status();
        let body: Value = answer.json().await.unwrap_or(Value::Null);
        if !status.is_success() {
            return Err(OnnxError::Admin {
                call: format!("GET {base_url}/health"),
                status: Some(status.as_u16()),
                detail: error_detail(&body),
            });
        }
        Ok(body)
    }

    /// One admin call: `POST {base_url}{route}` with the host's token.
    pub(super) async fn admin(
        &self,
        sidecar: &Sidecar,
        route: &str,
        body: Value,
        timeout: Duration,
    ) -> Result<Value, OnnxError> {
        let call = format!("POST {}{route}", sidecar.base_url);
        let mut request = self.http.post(format!("{}{route}", sidecar.base_url)).json(&body).timeout(timeout);
        // A joined external host was not started by Silk and carries no token
        // of ours: only send Authorization when this manager minted one.
        if !sidecar.token.is_empty() {
            request = request.bearer_auth(&sidecar.token);
        }
        let answer = request.send().await.map_err(|err| OnnxError::Admin {
            call: call.clone(),
            status: None,
            detail: err.to_string(),
        })?;
        let status = answer.status();
        let value: Value = answer.json().await.unwrap_or(Value::Null);
        if !status.is_success() {
            return Err(OnnxError::Admin {
                call,
                status: Some(status.as_u16()),
                detail: error_detail(&value),
            });
        }
        Ok(value)
    }

    /// `POST /admin/load`: pin one model (or one width) on the host and answer
    /// its handle.
    ///
    /// The pin is recorded with what it asked for, because the next vision
    /// lease on this host may have to align to it (`Pin`).
    pub(super) async fn load(&self, sidecar: &Sidecar, req: &OnnxModelRequest) -> Result<Value, OnnxError> {
        let mut body = json!({ "model_id": req.model_id });
        let fields = [
            ("revision", req.revision.as_ref().map(|value| json!(value))),
            ("precision", req.precision.as_ref().map(|value| json!(value))),
            ("dim", req.dim.map(|value| json!(value))),
            ("max_length", req.max_length.map(|value| json!(value))),
            // A vision slot's text-partner ceiling: the `max_length` of the text
            // lease its image vectors are compared with, which the host
            // publishes as `text_partner_space`. Absent for a caller that names
            // none, which leaves the body exactly as it was.
            ("partner_max_length", req.partner_max_length.map(|value| json!(value))),
        ];
        for (key, value) in fields {
            if let Some(value) = value {
                body[key] = value;
            }
        }
        let answer = self.admin(sidecar, "/admin/load", body, self.load_timeout).await?;
        let handle_id = text(&answer, "handle_id");
        if handle_id.is_empty() {
            return Err(OnnxError::Admin {
                call: format!("POST {}/admin/load", sidecar.base_url),
                status: None,
                detail: format!("the answer carries no handle_id: {answer}"),
            });
        }
        sidecar.pins.insert(Pin {
            handle_id,
            model_id: req.model_id.clone(),
            pinned: req.max_length,
            max_length: number(&answer, "max_length"),
        });
        Ok(answer)
    }
}

/// The last [`TAIL_LINES`] of what a host printed, so a start that dies says
/// why.
#[derive(Clone, Default)]
pub(super) struct Tail(Arc<std::sync::Mutex<Vec<String>>>);

impl Tail {
    /// Drain `stream` in the background: a piped stream nobody reads fills up
    /// and blocks the child, and a parent that closed it instead leaves the
    /// child writing into a broken pipe (SIGPIPE on Unix, `ERROR_BROKEN_PIPE`
    /// on Windows).
    pub(super) fn drain<S>(stream: Option<S>) -> Tail
    where
        S: tokio::io::AsyncRead + Unpin + Send + 'static,
    {
        let tail = Tail::default();
        let Some(stream) = stream else { return tail };
        let sink = tail.clone();
        tokio::spawn(async move {
            let mut lines = tokio::io::BufReader::new(stream).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let mut kept = sink.0.lock().unwrap_or_else(|e| e.into_inner());
                kept.push(line);
                if kept.len() > TAIL_LINES {
                    kept.remove(0);
                }
            }
        });
        tail
    }

    pub(super) fn text(&self) -> String {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).join("\n")
    }
}

/// A JSON string field, or the empty string.
pub(super) fn text(body: &Value, field: &str) -> String {
    body.get(field).and_then(Value::as_str).unwrap_or_default().to_string()
}

/// A JSON integer field, or zero.
pub(super) fn number(body: &Value, field: &str) -> usize {
    body.get(field).and_then(Value::as_u64).unwrap_or(0) as usize
}

/// The first meaningful line of a raw answer, for an error message.
///
/// A conversion answers NDJSON, so a failed one may carry progress lines before
/// the refusal; the first non-empty line is what a person can read.
pub(super) fn first_answer_line(body: &str) -> String {
    body.lines().map(str::trim).find(|line| !line.is_empty()).unwrap_or("<empty answer>").to_string()
}

/// The reason an answer carries, for an error message.
pub(super) fn error_detail(body: &Value) -> String {
    match body.get("error").and_then(Value::as_str) {
        Some(error) => error.to_string(),
        None => body.to_string(),
    }
}

/// One line of a child's stdout, and a drainer for everything after it.
///
/// The second half is not an option: a host that logs is writing into this
/// pipe, and a parent that stopped reading at the first line would break it
/// under the child (SIGPIPE on Unix, `ERROR_BROKEN_PIPE` on Windows) and could
/// take a healthy sidecar down with it.
pub(super) async fn read_announcement(
    stream: Option<tokio::process::ChildStdout>,
) -> Result<(String, Tail), String> {
    let stream = stream.ok_or_else(|| "its stdout is not piped".to_string())?;
    let mut reader = tokio::io::BufReader::new(stream);
    let mut line = String::new();
    let read = reader
        .read_line(&mut line)
        .await
        .map_err(|err| format!("cannot read its announcement line: {err}"))?;
    if read == 0 {
        return Err("it exited before announcing a url".to_string());
    }
    Ok((line, Tail::drain(Some(reader))))
}
