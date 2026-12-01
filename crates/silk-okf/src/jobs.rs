// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Long ops as jobs, with live progress and cancel (OKF-5, §12.3).
//!
//! `reembed`, `import_files`, `import_bundle`, `sync`, `produce`, `reindex` and
//! `export_bundle` can run for minutes or hours. Silk does not hold a request
//! open for them: it submits the op as a **job**
//! (`POST /jobs/<op>`), then reads `GET /jobs/<id>/events` — Server-Sent
//! Events, `progress` on each change and one final `done`, `failed` or
//! `cancelled`. That is what the Knowledge Graph node's progress bar reads,
//! without polling, and `POST /jobs/<id>/cancel` stops a `reembed` or an
//! `import_files` at its next batch boundary:
//!
//! * one job at a time: a second job, or a write op while one runs, answers
//!   `JOB_IN_PROGRESS` with `fields.job`; reads keep working;
//! * a cancelled re-embed reports what it finished; a cancelled import reports
//!   `imported { files, total }` and `resumable: true`, and rerunning it
//!   finishes the work;
//! * the graph is left consistent: finished batches stay committed, and the
//!   indexes are rebuilt before the job reports.

use okfgraph::client::{JobEvents, OkfClient};
use okfgraph::meta::contract::{
    ExportBundleParams, ImportFilesParams, JobEvent, JobId, JobOp, JobProgress, JobState, JobStatus,
    JobTicket, ReembedParams, ReindexParams,
};

use crate::error::{Error, Result};
use crate::ops::Ops;

/// A job Silk is watching: one id, one op, one event stream.
///
/// The stream is opened on the first [`next`](Watch::next) so a `done` job that
/// nobody watches costs no connection. Dropping the watch drops the stream; the
/// job keeps running on the daemon.
pub struct Watch {
    client: OkfClient,
    id: JobId,
    op: String,
    stream: Stream,
    last: Option<JobStatus>,
}

enum Stream {
    /// Not opened yet.
    Idle,
    Open(Box<JobEvents>),
    /// The events ended, or the daemon refused them: nothing more to read.
    Closed,
}

impl Watch {
    /// A watch on `ticket`, which `POST /jobs/<op>` just returned.
    pub fn new(client: OkfClient, ticket: &JobTicket) -> Watch {
        Watch { client, id: ticket.job.clone(), op: ticket.op.clone(), stream: Stream::Idle, last: None }
    }

    /// A watch on a job that already exists; the op is read from its view.
    pub fn at(client: OkfClient, status: &JobStatus) -> Watch {
        Watch {
            client,
            id: status.id.clone(),
            op: status.op.clone(),
            stream: Stream::Idle,
            last: Some(status.clone()),
        }
    }

    pub fn id(&self) -> &JobId {
        &self.id
    }

    pub fn op(&self) -> &str {
        &self.op
    }

    /// The most recent view of the job, as the last event carried it.
    pub fn last(&self) -> Option<&JobStatus> {
        self.last.as_ref()
    }

    /// The job's progress, as a bar reads it (`fraction`, `done`, `total`,
    /// `message`).
    pub fn progress(&self) -> Option<JobProgress> {
        let status = self.last.as_ref()?;
        status.progress.clone().or_else(|| {
            Some(JobProgress {
                fraction: status.fraction(),
                done: status.done,
                total: status.total,
                message: status.phase.clone(),
            })
        })
    }

    /// Whether the last event was the final one.
    pub fn finished(&self) -> bool {
        self.last.as_ref().is_some_and(|status| status.status.is_terminal())
    }

    /// The next event, `None` once the stream is over.
    ///
    /// The first call opens `GET /jobs/<id>/events`. A daemon that refuses the
    /// stream (an old owner, a dead one) answers with one error and then closes,
    /// so a caller looping on this cannot spin.
    pub async fn next(&mut self) -> Option<Result<JobEvent>> {
        loop {
            match &mut self.stream {
                Stream::Idle => match self.client.job_events(&self.id).await {
                    Ok(events) => self.stream = Stream::Open(Box::new(events)),
                    Err(err) => {
                        self.stream = Stream::Closed;
                        return Some(Err(err.into()));
                    }
                },
                Stream::Open(events) => match events.next().await {
                    Some(Ok(event)) => {
                        let final_event = event.is_final();
                        self.last = Some(event.job.clone());
                        if final_event {
                            self.stream = Stream::Closed;
                        }
                        return Some(Ok(event));
                    }
                    Some(Err(err)) => {
                        self.stream = Stream::Closed;
                        return Some(Err(err.into()));
                    }
                    None => {
                        self.stream = Stream::Closed;
                        return None;
                    }
                },
                Stream::Closed => return None,
            }
        }
    }

    /// Read events until the job is over, then answer its final view.
    ///
    /// A stream that ends without a final event (a daemon that exited, a
    /// dropped connection) is resolved with `GET /jobs/<id>`: the job's own
    /// record is the truth, not the stream.
    pub async fn wait(&mut self) -> Result<JobStatus> {
        while let Some(event) = self.next().await {
            let event = event?;
            if event.is_final() {
                return Ok(event.job);
            }
        }
        self.status().await
    }

    /// The job as `GET /jobs/<id>` reports it now.
    pub async fn status(&self) -> Result<JobStatus> {
        Ok(self.client.job(&self.id).await?)
    }

    /// Ask the daemon to stop the job at its next checkpoint (OKF-5).
    pub async fn cancel(&self) -> Result<JobStatus> {
        Ok(self.client.cancel_job(&self.id).await?)
    }
}

impl Ops {
    /// `POST /jobs/<op>`: start a long op as a job (OKF-5).
    pub async fn submit<P: JobOp>(&self, params: &P) -> Result<Watch> {
        let ticket = self.client().submit_job(params).await?;
        Ok(Watch::new(self.client().clone(), &ticket))
    }

    /// `GET /jobs/<id>`: a job's state and progress.
    pub async fn job(&self, id: &JobId) -> Result<JobStatus> {
        Ok(self.client().job(id).await?)
    }

    /// `GET /jobs`: every job this owner knows, newest last.
    pub async fn jobs(&self) -> Result<Vec<JobStatus>> {
        Ok(self.client().jobs().await?)
    }

    /// `POST /jobs/<id>/cancel`: stop at the next checkpoint.
    pub async fn cancel_job(&self, id: &JobId) -> Result<JobStatus> {
        Ok(self.client().cancel_job(id).await?)
    }

    /// A watch on a job that already exists.
    pub async fn watch(&self, id: &JobId) -> Result<Watch> {
        let status = self.job(id).await?;
        Ok(Watch::at(self.client().clone(), &status))
    }

    /// The *Re-embed* button (§12.3): `POST /jobs/reembed`.
    ///
    /// `dry_run` counts what would be re-embedded without writing, which is what
    /// the node shows before a person presses it for real.
    pub async fn reembed_job(&self, dry_run: bool) -> Result<Watch> {
        let params = ReembedParams { dry_run: Some(dry_run), ..ReembedParams::default() };
        self.submit(&params).await
    }

    /// `POST /jobs/import_files`: a big import, batched by the daemon (16 files
    /// a batch), cancellable and resumable.
    pub async fn import_files_job(&self, params: &ImportFilesParams) -> Result<Watch> {
        self.submit(params).await
    }

    /// `POST /jobs/reindex`: rebuild the indexes without holding a request open.
    pub async fn reindex_job(&self, if_dirty: bool) -> Result<Watch> {
        let params = ReindexParams { if_dirty: Some(if_dirty), ..ReindexParams::default() };
        self.submit(&params).await
    }

    /// `POST /jobs/export_bundle`: a large export as a job.
    pub async fn export_bundle_job(&self, params: &ExportBundleParams) -> Result<Watch> {
        self.submit(params).await
    }

    /// The running job, if there is one: a second job would answer
    /// `JOB_IN_PROGRESS`, so the node disables its buttons instead.
    pub async fn running_job(&self) -> Result<Option<JobStatus>> {
        let jobs = self.jobs().await?;
        Ok(jobs.into_iter().find(|job| !job.status.is_terminal()))
    }

    /// Wait for a job, `timeout` included, without an event stream (a watcher
    /// thread that cannot hold an SSE connection).
    pub async fn wait_job(&self, id: &JobId, timeout: std::time::Duration) -> Result<JobStatus> {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let status = self.job(id).await?;
            if status.status.is_terminal() {
                return Ok(status);
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(Error::Okf(Box::new(
                    okfgraph::error::OkfError::new(
                        "WRITE_LOCK_TIMEOUT",
                        format!(
                            "job {id} was still {} after {:.0}s",
                            state_word(status.status),
                            timeout.as_secs_f64()
                        ),
                    )
                    .op("jobs")
                    .remedy("read GET /jobs/{id} for its progress, or POST /jobs/{id}/cancel"),
                )));
            }
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        }
    }
}

fn state_word(state: JobState) -> &'static str {
    match state {
        JobState::Queued => "queued",
        JobState::Running => "running",
        JobState::Cancelling => "cancelling",
        JobState::Done => "done",
        JobState::Failed => "failed",
        JobState::Cancelled => "cancelled",
        JobState::Unknown => "in an unknown state",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fake::{FakeOwner, State};
    use okfgraph::meta::contract::{ReembedParams, SearchParams};

    fn frame(event: &str, view: serde_json::Value) -> String {
        format!("event: {event}\ndata: {view}\n\n")
    }

    fn view(status: &str, done: u64, total: u64, fraction: Option<f64>) -> serde_json::Value {
        serde_json::json!({
            "id": "job-1", "op": "reembed", "status": status, "kwargs": {},
            "phase": "chunks", "done": done, "total": total, "submitted": 1,
            "started": 2, "finished": null, "result": null, "error": null, "elapsed": 1.0,
            "progress": {"fraction": fraction, "done": done, "total": total, "message": "chunks"},
            "cancellable": true
        })
    }

    fn ops_at(url: &str) -> Ops {
        Ops::new(OkfClient::at(url).unwrap())
    }

    #[tokio::test]
    async fn a_job_streams_progress_then_the_final_view() {
        let dir = tempfile::TempDir::new().unwrap();
        let db = dir.path().join("okfgraph.db");
        let owner = FakeOwner::start(State::for_db(&db));
        owner.push_event(frame("progress", view("running", 0, 8, Some(0.0))));
        owner.push_event(frame("progress", view("running", 4, 8, Some(0.5))));
        owner.push_event(frame("done", view("done", 8, 8, Some(1.0))));

        let mut watch = ops_at(owner.url()).reembed_job(false).await.unwrap();
        assert_eq!(watch.op(), "reembed");

        let mut seen = 0;
        let mut final_view = None;
        while let Some(event) = watch.next().await {
            let event = event.unwrap();
            seen += 1;
            if event.is_final() {
                final_view = Some(event.job);
                break;
            }
        }
        assert_eq!(seen, 3, "two progress events, then done");
        let final_view = final_view.expect("a final event");
        assert_eq!(final_view.status, JobState::Done);
        assert!(watch.finished());
        assert_eq!(watch.progress().unwrap().fraction, Some(1.0));
        // The stream is closed after the final event: a second read costs nothing.
        assert!(watch.next().await.is_none());
    }

    #[tokio::test]
    async fn waiting_resolves_from_the_jobs_own_record_when_the_stream_ends_early() {
        let dir = tempfile::TempDir::new().unwrap();
        let db = dir.path().join("okfgraph.db");
        let owner = FakeOwner::start(State::for_db(&db));
        // No frames at all: the connection closes, and the job's record answers.
        owner.push_job(view("done", 8, 8, Some(1.0)));
        let ops = ops_at(owner.url());
        let mut watch = ops.watch(&JobId("job-1".into())).await.unwrap();
        let status = watch.wait().await.unwrap();
        assert_eq!(status.status, JobState::Done);
        assert_eq!(status.id.0, "job-1");
    }

    #[tokio::test]
    async fn cancel_asks_the_daemon_to_stop_at_the_next_batch() {
        let dir = tempfile::TempDir::new().unwrap();
        let db = dir.path().join("okfgraph.db");
        let owner = FakeOwner::start(State::for_db(&db));
        owner.push_job(view("running", 16, 64, Some(0.25)));
        let ops = ops_at(owner.url());
        let watch = ops.watch(&JobId("job-1".into())).await.unwrap();
        let cancelled = watch.cancel().await.unwrap();
        assert_eq!(cancelled.status, JobState::Cancelled);
        assert!(ops.running_job().await.unwrap().is_none());
        assert!(owner.seen().iter().any(|line| line == "POST /jobs/job-1/cancel"));
    }

    #[tokio::test]
    async fn a_busy_daemon_is_reported_as_busy_not_as_a_generic_failure() {
        let dir = tempfile::TempDir::new().unwrap();
        let db = dir.path().join("okfgraph.db");
        let owner = FakeOwner::start(State::for_db(&db));
        owner.set_op_error(
            "search",
            serde_json::json!({"code": "JOB_IN_PROGRESS", "message": "a reembed is running",
                               "fields": {"job": "job-1"}, "remedy": "wait for job job-1"}),
        );
        let params = SearchParams { query: "retrieval".into(), ..SearchParams::default() };
        let err = ops_at(owner.url()).search(&params).await.unwrap_err();
        assert_eq!(err.code(), Some("JOB_IN_PROGRESS"));
        assert_eq!(err.category(), Some(okfgraph::error::ErrorCategory::Busy));
        assert_eq!(err.fix(), "wait for job job-1");
    }

    #[tokio::test]
    async fn a_pin_refusal_from_an_op_arrives_as_a_lane_refusal() {
        let dir = tempfile::TempDir::new().unwrap();
        let db = dir.path().join("okfgraph.db");
        let owner = FakeOwner::start(State::for_db(&db));
        owner.set_op_error(
            "search",
            serde_json::json!({"code": "SPACE_PIN_MISMATCH", "message": "the graph is pinned elsewhere",
                               "fields": {"lane": "embed", "db_pin": "a@512", "engine_pin": "b@768"},
                               "remedy": "switch back to a@512 or re-embed into b@768 with okf reembed"}),
        );
        let ops = ops_at(owner.url());
        let params = SearchParams { query: "x".into(), ..SearchParams::default() };
        let err = ops.search(&params).await.unwrap_err();
        let refusal = err.refusal().expect("a pin refusal is typed");
        assert_eq!(refusal.db_pin.as_deref(), Some("a@512"));
        assert!(refusal.fix.contains("with okf reembed"));
        // The lane check reads the same pins without calling an op (this owner
        // reports none, so nothing is refused).
        assert!(ops.lane_refusal(&crate::lanes::LaneConfig::unwired()).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn a_typed_op_reads_its_own_output_shape() {
        let dir = tempfile::TempDir::new().unwrap();
        let db = dir.path().join("okfgraph.db");
        let owner = FakeOwner::start(State::for_db(&db));
        owner.set_op_data("list_directory", serde_json::json!([]));
        let listed = ops_at(owner.url()).list_directory(&Default::default()).await.unwrap();
        assert!(listed.is_empty());
    }

    #[tokio::test]
    async fn a_reembed_is_submitted_not_waited_for() {
        let dir = tempfile::TempDir::new().unwrap();
        let db = dir.path().join("okfgraph.db");
        let owner = FakeOwner::start(State::for_db(&db));
        let watch = ops_at(owner.url()).submit(&ReembedParams::default()).await.unwrap();
        assert_eq!(watch.op(), "reembed");
        assert!(owner.seen().iter().any(|line| line == "POST /jobs/reembed"));
    }

    #[test]
    fn a_ticket_names_the_job_and_its_op() {
        let ticket = JobTicket {
            job: JobId("6749a1b20001".into()),
            status: JobState::Queued,
            op: "reembed".into(),
            rest: Default::default(),
        };
        // A client is never called by this test: the watch is only built.
        let client = OkfClient::at("http://127.0.0.1:1").unwrap();
        let watch = Watch::new(client, &ticket);
        assert_eq!(watch.id().to_string(), "6749a1b20001");
        assert_eq!(watch.op(), "reembed");
        assert!(!watch.finished());
        assert!(watch.progress().is_none(), "nothing has happened yet");
    }

    #[test]
    fn progress_reads_the_view_either_way() {
        let client = OkfClient::at("http://127.0.0.1:1").unwrap();
        let mut status: JobStatus = serde_json::from_value(serde_json::json!({
            "id": "j1", "op": "import_files", "status": "running",
            "kwargs": {}, "phase": "files", "done": 16, "total": 64,
            "submitted": 1, "started": 2, "finished": null,
            "result": null, "error": null, "elapsed": 1.0,
            "progress": {"fraction": 0.25, "done": 16, "total": 64, "message": "files"},
            "cancellable": true
        }))
        .unwrap();
        let watch = Watch::at(client.clone(), &status);
        let progress = watch.progress().unwrap();
        assert_eq!(progress.done, 16);
        assert_eq!(progress.total, 64);
        assert_eq!(progress.fraction, Some(0.25));
        assert_eq!(progress.message.as_deref(), Some("files"));

        // An owner that sends no `progress` still answers a usable bar from
        // the flat fields 0.17 had.
        status.progress = None;
        let watch = Watch::at(client, &status);
        let progress = watch.progress().unwrap();
        assert_eq!(progress.fraction, Some(0.25));
        assert_eq!(progress.message.as_deref(), Some("files"));
    }

    #[test]
    fn a_terminal_view_reads_as_finished() {
        let client = OkfClient::at("http://127.0.0.1:1").unwrap();
        for (state, finished) in [
            ("done", true),
            ("failed", true),
            ("cancelled", true),
            ("running", false),
            ("queued", false),
            ("cancelling", false),
        ] {
            let status: JobStatus = serde_json::from_value(serde_json::json!({
                "id": "j1", "op": "reembed", "status": state, "kwargs": {},
                "done": 0, "total": 0, "submitted": 1, "elapsed": 0.0,
                "result": null, "error": null
            }))
            .unwrap();
            assert_eq!(Watch::at(client.clone(), &status).finished(), finished, "{state}");
        }
    }

    #[test]
    fn a_job_state_reads_as_a_word() {
        assert_eq!(state_word(JobState::Cancelling), "cancelling");
        assert_eq!(state_word(JobState::Unknown), "in an unknown state");
    }
}
