// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! # silk-weave: Silk as a Weave service plugin (OKFGRAPH plan §8.1)
//!
//! What was `weave-silk`'s non-UI half, re-hosted on the weave-node 2.0 guest
//! protocol: no `weave-core`, no `weave-control`, no GPUI. Silk runs in its own
//! process (`bins/silk-weave-plugin`), and everything that crosses to Weave is
//! a weave-node frame:
//!
//! * [`kinds`]: every bundled Silk kind's `weave-declaration-2`, served with
//!   `provider = "process"`;
//! * [`service`]: the frame loop — `describe`, resident `compute`s that may
//!   detach, `facts` / `structure`, `on_action` / `on_finished`, `rpc`, and
//!   the child-side control channel; it returns on `bye` or end of input so
//!   the runtime can shut its sidecars down;
//! * [`live`]: Silk's live effects as `display` / `stream` / `progress` /
//!   `pulse` / `detached` / `finished` frames, text coalesced to ≤ 30 Hz and
//!   byte-exact;
//! * [`channel`]: `control` frames back to the host — graph-authoring tools,
//!   `craie.*` and `brocart.*` (§7.3);
//! * [`control`]: the `silk.*` RPC namespace;
//! * [`agent_ui`]: the ten `weave-agent-ui/1` methods under `silk.*`, the
//!   §9.3 preview helper and bounded `blob.get`, and the `transcript` /
//!   `decisions` live view.

pub mod agent_ui;
pub mod blobs;
pub mod channel;
pub mod control;
pub mod kinds;
pub mod live;
pub mod nodes;
pub mod out;
pub mod rpc;
pub mod service;

pub use agent_ui::{AgentUi, AgentUiView};
pub use blobs::BlobStore;
pub use channel::{ChannelBrocart, ChannelError, ControlChannel};
pub use live::{CoalescingDetachedLive, FrameTarget, InlineFrames, LiveTarget, COALESCE_WINDOW};
pub use out::{protocol_out, Out};
pub use rpc::RpcError;
pub use service::{Ended, Service};

use std::sync::Arc;

use silk_runtime::{RuntimeBuilder, RuntimeError, SilkRuntime};

/// A runtime whose host calls go over *channel*: graph tools and `craie.*`
/// through a weave-control client on the channel, and `brocart.*` through
/// [`ChannelBrocart`]. *builder* carries everything else (root, config).
pub fn routed_runtime(
    builder: RuntimeBuilder,
    channel: &Arc<ControlChannel>,
) -> Result<Arc<SilkRuntime>, RuntimeError> {
    let mut builder =
        builder.brocart(silk_okf::Brocart::routed(Arc::new(ChannelBrocart(Arc::clone(channel)))));
    if let Ok(client) = channel.weave_client() {
        builder = builder.weave(client);
    }
    builder.build()
}
