// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The kinds, one module each, and the pattern the rest of them copy.
//!
//! A kind module has three things:
//!
//! * `DECLARATION` — its `declarations/<kind>.json`, `include_str!`ed;
//! * `ENTRY` — the [`KindEntry`](crate::registry::KindEntry) the registry lists;
//! * the kernel — a `Send` struct implementing [`SilkKernel`](crate::kernel::SilkKernel).
//!
//! `silk.task` is the worked example (§15.1 row 10): a pure declaration whose
//! kernel makes one port value from two text inputs and reads one directory.
//!
//! Three modules here are not kinds: [`controls`] reads a control off an input
//! port, [`model_wire`] is a `model_handle` on a wire — `silk_models::ModelHandle`
//! itself, plus the chain rules D87/D89 state — and [`remote_model`] is what the
//! three endpoint kinds share. One home each, named in M-S9a's report.

use serde_json::Value;

/// What one evaluation of a descriptor node answers: the line to show, and the
/// value for its one port.
///
/// [`descriptor_node!`] spells this out so a rule's closure infers its return
/// type from it: `Ok((line, value))` to answer, `Ok((line, Value::Null))` for the
/// branches that are a node to wire rather than a failure.
pub type Described = (String, Value);

/// A node whose `compute` is "read the rows, show one status line, put one value
/// on one port" — and, in its second form, a node that shows its own lines and
/// assembles its own outputs.
///
/// Nine kinds were the same scaffold with a different constant in it: the four
/// that assemble one descriptor (`silk.endpoint`, `silk.mcp_aggregator`,
/// `silk.model`, `silk.model_endpoint`), the three that describe their rows
/// (`silk.converter_settings`, `silk.task`, `silk.worker`), and the two loaders
/// that show the lines they read as they go (`silk.gguf_loader`,
/// `silk.hf_download`). The macro writes the part that was identical; each
/// module keeps its own rule and nothing else.
///
/// The first form also displays the rule's status line and puts its value on
/// *port*, so a rule answers [`Described`]:
///
/// ```ignore
/// descriptor_node! {
///     /// The `silk.endpoint` kernel.
///     EndpointKernel = DECLARATION, "endpoint", |inputs: &PortValues, cx: &mut SilkCx<'_>| {
///         let spec = EndpointSpec::read(inputs)?;
///         let Some(value) = spec.value() else {
///             return Ok((spec.missing_url_note(), Value::Null));
///         };
///         Ok((spec.status_line(cx), value))
///     }
/// }
/// ```
///
/// The second is for a node that shows its own lines and builds its own outputs,
/// so its rule is the whole `compute` body and is handed the kernel itself; it
/// does not declare the struct, because that kind has state of its own. An
/// `, action |this, action, cx| …` clause adds the kind's one button to the same
/// `impl`, because a trait may only be implemented for a type once.
///
/// A rule is a closure, not a block, because `macro_rules!` hygiene gives a
/// binding the macro writes its own syntax context: `inputs` bound here would
/// not be the `inputs` a caller's tokens name, and `self` is not reachable from
/// them at all. Handing every rule its arguments — the kernel included, when it
/// needs one — keeps each name in the rule the caller's own.
macro_rules! descriptor_node {
    (
        $(#[$doc:meta])*
        $kernel:ident = $declaration:ident, $port:literal, $compute:expr $(, $(#[$adoc:meta])* action $action:expr)?
    ) => {
        $(#[$doc])*
        #[derive(Debug, Default)]
        pub struct $kernel;

        impl crate::kernel::SilkKernel for $kernel {
            fn declaration() -> serde_json::Value {
                $crate::kinds::parse_declaration($declaration)
            }

            fn compute(
                &mut self,
                inputs: &crate::kernel::PortValues,
                cx: &mut crate::kernel::SilkCx<'_>,
            ) -> Result<crate::kernel::Outputs, crate::kernel::NodeError> {
                let rule = $compute;
                let described: Result<$crate::kinds::Described, crate::kernel::NodeError> =
                    rule(inputs, &mut *cx);
                let (status, value) = described?;
                cx.display("status", serde_json::json!(status));
                Ok(crate::kernel::Outputs::new().with($port, value))
            }

            $(
                $(#[$adoc])*
                fn on_action(
                    &mut self,
                    action: &str,
                    cx: &mut crate::kernel::SilkCx<'_>,
                ) -> Result<crate::kernel::ActionOutcome, crate::kernel::NodeError> {
                    let rule = $action;
                    let acted: Result<crate::kernel::ActionOutcome, crate::kernel::NodeError> =
                        rule(self, action, &mut *cx);
                    acted
                }
            )?
        }
    };
    (
        $kernel:ident = $declaration:ident, $compute:expr $(, $(#[$adoc:meta])* action $action:expr)?
    ) => {
        impl crate::kernel::SilkKernel for $kernel {
            fn declaration() -> serde_json::Value {
                $crate::kinds::parse_declaration($declaration)
            }

            fn compute(
                &mut self,
                inputs: &crate::kernel::PortValues,
                cx: &mut crate::kernel::SilkCx<'_>,
            ) -> Result<crate::kernel::Outputs, crate::kernel::NodeError> {
                let rule = $compute;
                let computed: Result<crate::kernel::Outputs, crate::kernel::NodeError> =
                    rule(self, inputs, &mut *cx);
                computed
            }

            $(
                $(#[$adoc])*
                fn on_action(
                    &mut self,
                    action: &str,
                    cx: &mut crate::kernel::SilkCx<'_>,
                ) -> Result<crate::kernel::ActionOutcome, crate::kernel::NodeError> {
                    let rule = $action;
                    let acted: Result<crate::kernel::ActionOutcome, crate::kernel::NodeError> =
                        rule(self, action, &mut *cx);
                    acted
                }
            )?
        }
    };
}

pub mod acp_agent;
pub mod acp_options;
pub mod acp_presets;
pub mod acp_run;
pub mod acp_session;
pub mod acp_team;
pub mod acp_told;
pub mod acp_tools;
pub mod acp_worker;
pub mod agent;
pub mod chat_display;
pub mod chat_turn;
pub mod classifier;
pub mod classifier_loader;
pub mod clock;
pub mod contract_net;
pub mod controls;
pub mod converter_settings;
pub mod converters;
pub mod debate;
pub mod document_nodes;
pub mod embedder_loader;
pub mod endpoint;
pub mod ensemble;
pub mod file_path;
pub mod gguf_loader;
pub mod gguf_pool;
pub mod graph_invoke;
pub mod hf_cache;
pub mod hf_download;
pub mod hook_catalog;
pub mod hook_monitor;
pub mod human_gate;
pub mod inference_settings;
pub mod jev_loader;
pub mod loader;
pub mod map;
pub mod mcp_aggregator;
pub mod mcp_server;
pub mod memory;
pub mod model;
pub mod model_endpoint;
pub mod model_fallback;
pub mod model_router;
pub mod model_wire;
pub mod mount;
pub mod okf_tools;
pub mod onnx_loader;
pub mod onnx_roles;
pub mod opencode;
pub mod orchestrator;
pub mod plan_store;
pub mod plan_viewer;
pub mod pool_monitor;
pub mod prompt;
pub mod remote_model;
pub mod reranker_loader;
pub mod role;
pub mod sub_agent;
pub mod talk;
pub mod task;
pub mod task_hub;
pub mod tool_loader;
pub mod toolbox;
pub mod toolchain;
pub mod toolset;
pub mod verify_gate;
pub mod vram_manager;
pub mod wire_value;
pub mod worker;
pub mod workspace;

pub use endpoint::EndpointKernel;
pub use gguf_loader::GGUFLoaderKernel;
pub use hf_cache::HFCacheKernel;
pub use hf_download::HFDownloadKernel;
pub use inference_settings::InferenceSettingsKernel;
pub use model_endpoint::ModelEndpointKernel;
pub use model_fallback::ModelFallbackKernel;
pub use opencode::{OpenCodeGoKernel, OpenCodeZenKernel};
pub use pool_monitor::PoolMonitorKernel;

/// Parse a kind's declaration text.
///
/// Panics only on a mistake this crate's own tests catch first (every kind's
/// declaration is validated against the contract at build time of the test
/// suite), never on anything a user can cause: the text is `include_str!`ed.
pub fn parse_declaration(text: &str) -> Value {
    serde_json::from_str(text).expect("a kind's embedded declaration is JSON")
}

#[cfg(test)]
pub(crate) mod samples {
    //! What a kind's test module starts from: one evaluation of a kernel over a
    //! [`RecordingSink`], in the shape that kind answers in.
    //!
    //! Nine modules wrote the same runner in their own `mod tests` — twelve
    //! lines that differed by a uid, a port and a panic message: the four that
    //! assemble one descriptor ([`super::endpoint`],
    //! [`super::mcp_aggregator`], [`super::model`], [`super::model_endpoint`]),
    //! the three that describe their rows ([`super::converter_settings`],
    //! [`super::task`], [`super::worker`]), and the two loaders that show the
    //! lines they read as they go ([`super::gguf_loader`],
    //! [`super::hf_download`]).
    //!
    //! Each is one home for that body, so a test module keeps its cases and the
    //! two facts that are its own — which kernel, and which port.

    use super::*;
    use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
    use crate::sinks::RecordingSink;

    /// Run *kernel* on *inputs* in a detached context, and hand back what it put
    /// on *port* with the status line it displayed.
    ///
    /// The evaluate-and-read shape `descriptor_node!` gives every kind whose
    /// `compute` is "read the rows, show one line, put one value on one port":
    /// the port is always written, so a missing one is a broken macro rather
    /// than a case to assert about.
    pub(crate) fn described(
        kernel: &mut dyn SilkKernel,
        inputs: PortValues,
        uid: &str,
        port: &str,
    ) -> (Value, String) {
        let mut sink = RecordingSink::new();
        let value = {
            let mut cx = SilkCx::detached(uid, &mut sink);
            kernel
                .compute(&inputs, &mut cx)
                .expect("a descriptor kind reads its own ports")
                .get(port)
                .cloned()
                .expect("a descriptor kind always produces its port")
        };
        let status = sink.last_display("status").and_then(Value::as_str).unwrap_or("").to_string();
        (value, status)
    }

    /// The same run for a loader, whose `compute` answers the outcome itself —
    /// an `Err` here is a state the node reports, never a test failure — and
    /// shows every line it reads on the way, so a test reads the sequence.
    pub(crate) fn shown(
        kernel: &mut dyn SilkKernel,
        inputs: PortValues,
        uid: &str,
    ) -> (Result<Outputs, NodeError>, Vec<String>) {
        let mut sink = RecordingSink::new();
        let result = {
            let mut cx = SilkCx::detached(uid, &mut sink);
            kernel.compute(&inputs, &mut cx)
        };
        let lines = sink
            .displays("status")
            .into_iter()
            .filter_map(|value| value.as_str().map(str::to_string))
            .collect();
        (result, lines)
    }
}
