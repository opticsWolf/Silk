// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Silk's two window docks (§16.2): the Decision Inbox (D59) and the Grant
//! Manager.
//!
//! A `DockExtension` in `weave-silk` registers these by the ids the plan
//! names -- `silk.decision_inbox` and `silk.grant_manager` -- and the plan's
//! `weave-view` dock draws them like any other panel.

pub mod decision_inbox;
pub mod grant_manager;

pub use decision_inbox::DecisionInboxDock;
pub use grant_manager::GrantManagerDock;
