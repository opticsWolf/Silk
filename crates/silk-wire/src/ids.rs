// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Ids. Each is a string on the wire (`#[serde(transparent)]`), as Python
//! writes them, and a distinct type in Rust so a run id is never passed
//! where a node uid is meant.

use std::fmt;

use serde::{Deserialize, Serialize};

macro_rules! id {
    ($(#[$doc:meta])* $name:ident) => {
        $(#[$doc])*
        #[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(pub String);

        impl $name {
            pub fn new(id: impl Into<String>) -> Self {
                Self(id.into())
            }
            pub fn as_str(&self) -> &str {
                &self.0
            }
            pub fn is_empty(&self) -> bool {
                self.0.is_empty()
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }

        impl From<&str> for $name {
            fn from(s: &str) -> Self {
                Self(s.to_string())
            }
        }

        impl From<String> for $name {
            fn from(s: String) -> Self {
                Self(s)
            }
        }
    };
}

id!(
    /// One run of an agent: the dedup key, with `seq`, across graph
    /// re-evaluations. Empty for an event outside any run.
    RunId
);
id!(
    /// A conversation that spans runs (a chat, an ACP session).
    SessionId
);
id!(
    /// The Weave node that owns something (its `unique_id`).
    NodeUid
);
id!(
    /// An agent as it names itself in messages and events.
    AgentId
);
