// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! How a run ended, said outright (SILK_RUST_PLAN §6.2, G13).
//!
//! Python inferred the ending from which events arrived, and a `max_rounds`
//! exhaustion read as a normal finish. Rust names it.

use serde::{Deserialize, Serialize};
use silk_wire::Outcome;

use crate::limits::LimitKind;
use crate::model_errors::ModelErrorKind;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "ending", rename_all = "snake_case")]
pub enum RunOutcome {
    Final {
        text: String,
    },
    /// Stopped by a person: soft (the step in progress finished) or force
    /// (it was cut).
    Stopped {
        soft: bool,
        text_so_far: String,
    },
    RoundsExhausted {
        text_so_far: String,
        rounds: u32,
    },
    UsageLimit {
        limit: LimitKind,
    },
    OutputInvalid {
        attempts: u32,
        last_error: String,
    },
    ModelError {
        kind: ModelErrorKind,
        message: String,
    },
    /// The agent ended its own run for sign-off.
    SignoffParked {
        plan: String,
    },
}

impl RunOutcome {
    /// The wire's four-way `outcome` on `run.result`.
    pub fn wire(&self) -> Outcome {
        match self {
            RunOutcome::Final { .. } | RunOutcome::SignoffParked { .. } => Outcome::Completed,
            RunOutcome::Stopped { .. } => Outcome::Stopped,
            RunOutcome::UsageLimit { .. } => Outcome::UsageLimited,
            RunOutcome::RoundsExhausted { .. }
            | RunOutcome::OutputInvalid { .. }
            | RunOutcome::ModelError { .. } => Outcome::Error,
        }
    }

    /// The text the run produced, whatever ended it.
    pub fn text(&self) -> &str {
        match self {
            RunOutcome::Final { text } => text,
            RunOutcome::Stopped { text_so_far, .. } | RunOutcome::RoundsExhausted { text_so_far, .. } => {
                text_so_far
            }
            _ => "",
        }
    }

    pub fn is_final(&self) -> bool {
        matches!(self, RunOutcome::Final { .. })
    }
}
