// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.okf_tools` (§20, M-S10): form **D** — a declaration and a kernel.
//!
//! The knowledge graph as an *agent* sees it: three tools, three toggles, one
//! approval floor, and a `silk_toolset` descriptor on the wire a toolbox and an
//! agent already accept. §15.1's rule holds here as everywhere — *agents accept
//! only toolsets, never the raw toolbox* — so this node never hands out a
//! registry, only a description of which calls are offered over which database.
//!
//! ## The one decision this kernel makes
//!
//! `allow_ingest` **raises the floor**. A search reads, a read reads, and an
//! ingest writes; a toolset that offered `okf_ingest` at a `read` floor would be
//! a descriptor whose own words contradict it, and the honest fix is not a
//! refusal at run time but a floor that says `write` from the moment the toggle
//! is on. So the node reports the floor it *emitted*, and its status line says
//! when it raised one a person set lower.
//!
//! `allow_ingest` is off by default for the same reason: a node that appears on a
//! canvas must not quietly give a model write access to a knowledge graph.
//!
//! ## Nothing here needs a process
//!
//! A toolset is data. This kernel asks no daemon, starts nothing and holds no
//! lease: it describes the graph the handle names and lets the toolbox decide who
//! may call it. That is why it answers in a context with no runtime at all.

use serde_json::{json, Value};

use crate::kernel::{NodeError, Outputs, PortValues, SilkCx, SilkKernel};
use crate::registry::KindEntry;

use super::controls;
use super::okf_ingest::{graph_db, NO_GRAPH, STATUS};
use super::parse_declaration;

/// The kind's declaration (`declarations/silk.okf_tools.json`).
pub const DECLARATION: &str = include_str!("../../declarations/silk.okf_tools.json");

/// The three toggles and the floor, as the declaration spells them.
pub const ALLOW_SEARCH: &str = "allow_search";
pub const ALLOW_READ: &str = "allow_read";
pub const ALLOW_INGEST: &str = "allow_ingest";
pub const FLOOR: &str = "approval_floor";

/// The two floors a person may set.
pub const READ: &str = "read";
pub const WRITE: &str = "write";

/// The tool names the emitted toolset offers, by the toggle that offers them.
///
/// `okf_` prefixed because a toolbox is one namespace: a bare `search` would
/// collide with the file tools' own, and a model reading two toolsets would have
/// to guess which `search` it is calling.
pub const TOOL_SEARCH: &str = "okf_search";
pub const TOOL_READ: &str = "okf_read";
pub const TOOL_INGEST: &str = "okf_ingest";

/// `silk.okf_tools`'s registry entry.
pub const ENTRY: KindEntry = KindEntry { id: "silk.okf_tools", declaration: DECLARATION, make: new_kernel };

/// A new `silk.okf_tools` kernel: what [`KindEntry::make`] hands a node.
pub fn new_kernel() -> Box<dyn SilkKernel> {
    Box::new(OkfToolsKernel)
}

/// The `silk.okf_tools` kernel. Stateless: the toggles are controls and the
/// descriptor is rebuilt from them on every evaluation.
#[derive(Debug, Default)]
pub struct OkfToolsKernel;

impl SilkKernel for OkfToolsKernel {
    fn declaration() -> Value {
        parse_declaration(DECLARATION)
    }

    fn compute(&mut self, inputs: &PortValues, cx: &mut SilkCx<'_>) -> Result<Outputs, NodeError> {
        let Some(db) = graph_db(inputs)? else {
            cx.display(STATUS, json!(NO_GRAPH));
            return Ok(Outputs::new().with("toolset", Value::Null).with("tools", json!([])));
        };
        let search = controls::flag(inputs, ALLOW_SEARCH, true)?;
        let read = controls::flag(inputs, ALLOW_READ, true)?;
        let ingest = controls::flag(inputs, ALLOW_INGEST, false)?;
        let asked = controls::text_trimmed(inputs, FLOOR, READ)?;
        let floor = floor_of(&asked)?;
        let (floor, raised) = raise_for_ingest(floor, ingest);

        let tools = offered(search, read, ingest);
        cx.display(STATUS, json!(status(&tools, floor, raised, &db)));
        let descriptor = toolset(&db, &tools, floor, search, read, ingest);
        Ok(Outputs::new().with("tools", json!(tools)).with("toolset", descriptor))
    }
}

/// The floor a control asked for, refused by name when it is neither.
pub fn floor_of(asked: &str) -> Result<&'static str, NodeError> {
    match asked.to_ascii_lowercase().as_str() {
        READ | "" => Ok(READ),
        WRITE => Ok(WRITE),
        _ => Err(NodeError::new(format!("'{FLOOR}' is '{READ}' or '{WRITE}', not '{asked}'"))),
    }
}

/// The floor the descriptor carries, and whether it had to be raised.
///
/// A floor a person set to `write` is never lowered, and an ingest offered at
/// `read` is the one case that has an answer other than "refuse": the floor
/// moves up to what the tool actually costs.
pub fn raise_for_ingest(floor: &'static str, ingest: bool) -> (&'static str, bool) {
    if ingest && floor == READ {
        return (WRITE, true);
    }
    (floor, false)
}

/// The tool names the toggles offer, in the order a model reads them.
pub fn offered(search: bool, read: bool, ingest: bool) -> Vec<&'static str> {
    let mut tools = Vec::new();
    if search {
        tools.push(TOOL_SEARCH);
    }
    if read {
        tools.push(TOOL_READ);
    }
    if ingest {
        tools.push(TOOL_INGEST);
    }
    tools
}

/// The `silk_toolset` descriptor this node emits.
///
/// A recipe entry style the toolbox already reads, one entry, plus the facts the
/// entry was built from — the same shape [`super::toolbox::descriptor`] and
/// [`super::toolset`] use, so a reader has one thing to parse rather than three.
pub fn toolset(
    db: &str,
    tools: &[&'static str],
    floor: &str,
    search: bool,
    read: bool,
    ingest: bool,
) -> Value {
    json!({
        "recipe": [{
            "source": "knowledge",
            "db_path": db,
            "tools": tools,
            "approval_floor": floor,
        }],
        "db_path": db,
        "tools": tools,
        "offered": tools,
        "approval_floor": floor,
        "toggles": {"search": search, "read": read, "ingest": ingest},
    })
}

/// The status line: what is offered, at which floor, over which graph.
pub fn status(tools: &[&'static str], floor: &str, raised: bool, db: &str) -> String {
    let offered = if tools.is_empty() {
        "no tools offered".to_string()
    } else {
        format!("{} tool(s): {}", tools.len(), tools.join(", "))
    };
    let raised =
        if raised { format!(" · floor raised to {floor} for ingest") } else { format!(" · {floor}") };
    format!("{offered}{raised} · {db}")
}
