// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! # silk-core: the agent loop and what it needs
//!
//! Python Silk's `agent_loop`, `run_control`, `usage_limits`, `reflection`,
//! `output_schema`, `compaction`, `prefix_guard`, `model_errors`, `hooks`,
//! `decision_seam`, `tool_box`, `toolset`, `role`, `capabilities` and
//! `credentials`, behind the two traits the loop binds to
//! (SILK_RUST_PLAN §6):
//!
//! * [`AgentEngine`]: one model request, owning the history;
//! * [`ToolRegistry`]: one batch of tool calls, one result per call.
//!
//! `fake::FakeEngine` and `fake::FakeTools` drive every test, behind the
//! `testing` feature so a release build carries neither.
//!
//! [`secrets`] is the D22 rule in one place: a graph carries the *name* of a
//! credential, and the value is resolved at connect time. Model endpoints
//! and MCP servers both go through it; neither owns a copy.
//!
//! The invariants this crate holds are tested in `tests/invariants.rs`:
//! I1 one result per call, I2 `after_run` exactly once, I3 the loop never
//! executes tools, I4 a denied tool is invisible and its denial final, I9
//! compaction cuts only on round boundaries, I11 the prefix guard reports
//! a changed prefix, G13 the outcome is said outright, G22 a hook binding
//! never silences the run-level half.

pub mod agent_loop;
pub mod calling;
pub mod compaction;
pub mod control;
pub mod decision;
pub mod engine;
/// The scripted doubles (`FakeEngine`, `FakeTools`) that drive every test.
///
/// Gated (W6.5): unit tests get them through `cfg(test)`, an integration test
/// or another crate's tests through the `testing` feature. A release build
/// carries neither, so a fake engine cannot ship inside Silk.
#[cfg(any(test, feature = "testing"))]
pub mod fake;
pub mod hooks;
pub mod limits;
pub mod message;
pub mod model_errors;
pub mod outcome;
pub mod pictures;
pub mod prefix;
pub mod reflection;
pub mod role;
pub mod secrets;
pub mod toolbox;
pub mod tools;
pub mod validate;

pub use agent_loop::{
    AgentLoop, EventSink, FnSink, RetryPolicy, RunEvent, RunIds, RunInput, DEFAULT_MAX_ROUNDS,
};
pub use compaction::{CompactionReport, Compactor, Reason};
pub use control::{Mode, PendingItem, RunControl, StopLevel};
pub use decision::{
    Answerer, Decision, DecisionRequest, DecisionScope, QuestionAnswer, QuestionReply, QuestionRequest,
};
pub use engine::{AgentEngine, CancelToken, GenParams, HistoryObserver, ModelError, RequestStats};
pub use hooks::{Hook, HookChain, HookCtx, HookEvent, HookFlow, HookNote, HookOutcome};
pub use limits::{Caps, LimitExceeded, LimitKind, LimitScope, UsageLimits};
pub use message::{Message, Role};
pub use model_errors::{classify_model_error, ModelErrorClass, ModelErrorKind};
pub use outcome::RunOutcome;
pub use prefix::{BreakKind, PrefixBreak, PrefixGuard};
pub use reflection::ReflectionConfig;
pub use role::{RoleGate, RoleSpec};
pub use secrets::{missing_credential, SecretResolver, Secrets};
pub use toolbox::{
    ApprovalPolicy, AutoPass, Capability, Floor, FnTool, Grant, GrantStore, MemoryGrantBackend, Risk,
    RunGrantGuard, StandingGrantBackend, Tool, ToolBox, ToolCtx, ToolSet,
};
pub use tools::{BatchCtx, Signals, ToolRegistry, ToolSchema};
pub use validate::OutputValidator;
