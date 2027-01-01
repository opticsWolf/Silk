// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Graph authoring (§18, D69–D73): the fourteen tools an agent uses to find,
//! describe, preview, place, wire, configure, evaluate, press and read nodes in
//! a Weave graph.
//!
//! The port of Python's `graph_author.py` (the rules), `control_seam.py`
//! (the ops over the control API) and `tools/graph_authoring.py` (the
//! tools). The texts the model reads are Python's, word for word.
//!
//! The rules, checked in this order:
//!
//! 1. **Default-deny by class** (D71). The whitelist starts empty and only
//!    narrows (`Whitelist::narrowed`).
//! 2. **Editing a node needs access to it** (D73). The control API keeps no
//!    marks, so access is the run's own record (`RunScope`): a node this
//!    run placed is the agent's in full, anything else is nobody's.
//!    Reading and wiring *from* outputs need nothing; wiring into inputs
//!    needs connect, `set_node_value` configure, `remove_node` full.
//! 3. **No self-modification** (D73). Nothing touches the agent's node or
//!    anything upstream of it, and that path is never evaluated.
//!
//! Each edit is one `history.begin` / `history.end` macro labelled
//! "Agent: …" (D72), so the user undoes it with their own gesture.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex};

use serde_json::{json, Value as J};
use silk_core::{Floor, FnTool, Tool};

use crate::util::{self, boolean, object, string, strings, Args};
use crate::weave::{ControlError, WeaveControlClient};

pub const OP_LIST: &str = "list_placeable_nodes";
pub const OP_DESCRIBE: &str = "describe_graph";
pub const OP_PLACE: &str = "place_node";
pub const OP_CONNECT: &str = "connect";
pub const OP_DISCONNECT: &str = "disconnect";
pub const OP_REMOVE: &str = "remove_node";
pub const OP_SETTINGS: &str = "list_node_settings";
pub const OP_SET_VALUE: &str = "set_node_value";
pub const OP_EVALUATE: &str = "evaluate_graph";
pub const OP_READ: &str = "read_output";
pub const OP_FIND: &str = "find_kinds";
pub const OP_DESCRIBE_KIND: &str = "describe_kind";
pub const OP_PREVIEW_KIND: &str = "preview_kind";
pub const OP_PRESS: &str = "press_node_action";

/// The fourteen, in the order the model sees them (read, then write,
/// destructive, run and press).
pub const OPS: [&str; 14] = [
    OP_LIST,
    OP_DESCRIBE,
    OP_SETTINGS,
    OP_READ,
    OP_FIND,
    OP_DESCRIBE_KIND,
    OP_PREVIEW_KIND,
    OP_PLACE,
    OP_CONNECT,
    OP_SET_VALUE,
    OP_DISCONNECT,
    OP_REMOVE,
    OP_EVALUATE,
    OP_PRESS,
];

const SETTABLE_ROLES: [&str; 2] = ["INPUT", "BIDIRECTIONAL"];
const ROLE_INTERNAL: &str = "INTERNAL";

/// Output types whose node is authority the agent must not configure.
pub const AUTHORITY_TYPES: [&str; 13] = [
    "silk_toolbox",
    "silk_toolset",
    "silk_role",
    "silk_classifier",
    "silk_plan",
    "silk_workers",
    "model_handle",
    "file_permissions",
    "dirpath_list",
    "mcp_servers",
    "toolchains",
    "okf_graph",
    "silk_workspace",
];

/// Node-kind and action pairs that only the person at the window may press.
/// No agent tool path may press them, whatever its access or approval says.
pub const PERSON_ONLY_ACTIONS: [(&str, &str); 1] = [("silk.workspace", "btn_force_remove")];

/// Whether *kind*'s *action* is one only the person at the window may press.
pub fn is_person_only_action(kind: &str, action: &str) -> bool {
    PERSON_ONLY_ACTIONS.iter().any(|(node_kind, name)| *node_kind == kind && *name == action)
}

/// The module prefix of Silk's own nodes.
pub const SILK_MODULE: &str = "silk";

/// Whether a node's internal state is authority (a Silk node, or one that
/// emits an authority type).
pub fn grants_authority<'a>(output_types: impl IntoIterator<Item = &'a str>, module: &str) -> bool {
    if module == SILK_MODULE || module.starts_with("silk.") {
        return true;
    }
    output_types.into_iter().any(|t| AUTHORITY_TYPES.contains(&t.to_lowercase().as_str()))
}

#[derive(Clone, Copy, PartialEq)]
enum Want {
    Str,
    Int,
    Float,
    Bool,
}

fn settable_type(datatype: &str) -> Option<Want> {
    Some(match datatype.to_lowercase().as_str() {
        "string" | "str" | "text" | "filepath" | "dirpath" | "choice" | "enum" => Want::Str,
        "int" | "integer" => Want::Int,
        "float" | "number" => Want::Float,
        "bool" | "boolean" => Want::Bool,
        _ => return None,
    })
}

pub const ACCESS_LEVELS: [&str; 4] = ["none", "connect", "configure", "full"];

fn access_needed(op: &str) -> Option<&'static str> {
    match op {
        OP_CONNECT | OP_DISCONNECT => Some("connect"),
        OP_SET_VALUE | OP_PRESS => Some("configure"),
        OP_REMOVE => Some("full"),
        _ => None,
    }
}

fn access_words(op: &str, need: &str) -> &'static str {
    if op == OP_PRESS {
        return "press its actions";
    }
    match need {
        "connect" => "wire into its inputs",
        "configure" => "change its settings",
        _ => "remove it",
    }
}

/// Why an edit will not happen: a tool result, never an error.
#[derive(Clone, Debug, PartialEq)]
pub struct Refusal {
    pub reason: String,
    pub op: String,
    pub subject: String,
}

impl Refusal {
    fn new(reason: impl Into<String>, op: &str, subject: impl Into<String>) -> Self {
        Refusal { reason: reason.into(), op: op.into(), subject: subject.into() }
    }
}

/// Refuse *op* on a node the agent has *level* access to, if too low.
pub fn check_access(op: &str, node_uid: &str, level: &str) -> Option<Refusal> {
    let need = access_needed(op)?;
    let have = if ACCESS_LEVELS.contains(&level) { level } else { "none" };
    let rank = |l: &str| ACCESS_LEVELS.iter().position(|x| *x == l).unwrap_or(0);
    if rank(have) >= rank(need) {
        return None;
    }
    Some(Refusal::new(
        format!(
            "You may not {}: node '{node_uid}' gives you '{have}' access and this needs '{need}'. Nodes you placed are yours; any other node's access is set by the user (right-click the node, Agent access). Place your own node, or ask the user.",
            access_words(op, need)
        ),
        op,
        node_uid,
    ))
}

/// Which node kinds this agent may place. Empty means none (D71).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Whitelist(BTreeSet<String>);

impl Whitelist {
    pub fn new<I: IntoIterator<Item = S>, S: AsRef<str>>(names: I) -> Self {
        Whitelist(
            names.into_iter().map(|n| n.as_ref().trim().to_string()).filter(|n| !n.is_empty()).collect(),
        )
    }
    pub fn contains(&self, name: &str) -> bool {
        self.0.contains(name)
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    /// Sorted.
    pub fn names(&self) -> Vec<String> {
        self.0.iter().cloned().collect()
    }
    /// The intersection: a narrowing, never a widening (I6).
    pub fn narrowed<I: IntoIterator<Item = S>, S: AsRef<str>>(&self, names: I) -> Self {
        let other = Whitelist::new(names);
        Whitelist(self.0.intersection(&other.0).cloned().collect())
    }
    /// Whitelisted kinds the Weave no longer builds.
    pub fn missing<'a>(&self, registered: impl IntoIterator<Item = &'a str>) -> Vec<String> {
        let have: HashSet<&str> = registered.into_iter().collect();
        self.0.iter().filter(|n| !have.contains(n.as_str())).cloned().collect()
    }
    pub fn check(&self, class_name: &str) -> Option<Refusal> {
        if self.0.is_empty() {
            return Some(Refusal::new(
                "No node classes are whitelisted for placement. The user must tick them on the ToolBox node; there is no way to grant this from inside the run.",
                OP_PLACE,
                class_name,
            ));
        }
        if !self.0.contains(class_name) {
            return Some(Refusal::new(
                format!(
                    "'{class_name}' is not on the placement whitelist. Allowed: {}.",
                    self.names().join(", ")
                ),
                OP_PLACE,
                class_name,
            ));
        }
        None
    }
}

/// An edge as `(src_uid, src_port, dst_uid, dst_port)`.
pub type Edge = [String; 4];

/// What this run built: the only access record the control API has.
#[derive(Clone, Debug, Default)]
pub struct RunScope {
    pub nodes: HashSet<String>,
    pub edges: HashSet<Edge>,
}

impl RunScope {
    pub fn placed(&mut self, uid: &str) {
        self.nodes.insert(uid.into());
    }
    pub fn connected(&mut self, edge: Edge) {
        self.edges.insert(edge);
    }
    pub fn forget_node(&mut self, uid: &str) {
        self.nodes.remove(uid);
        self.edges.retain(|e| e[0] != uid && e[2] != uid);
    }
    pub fn forget_edge(&mut self, edge: &Edge) {
        self.edges.remove(edge);
    }
    pub fn owns_node(&self, uid: &str) -> bool {
        self.nodes.contains(uid)
    }
    pub fn owns_edge(&self, edge: &Edge) -> bool {
        self.edges.contains(edge)
    }
}

/// The agent's access to *uid*: what `describe_graph` said, else the run's
/// record.
pub fn node_access(nodes: &[J], scope: &RunScope, uid: &str) -> String {
    for n in nodes {
        if n["id"].as_str() == Some(uid) {
            if let Some(a) = n.get("access").and_then(J::as_str) {
                return a.into();
            }
        }
    }
    if scope.owns_node(uid) { "full" } else { "none" }.into()
}

/// Whether one settings row may be written (§22 q9). A row without
/// `authority` counts as authority-bearing: it fails closed.
pub fn check_settable(port: &J, uid: &str) -> Option<Refusal> {
    let name = port["name"].as_str().unwrap_or_default();
    if !port.get("exists").and_then(J::as_bool).unwrap_or(true) {
        return Some(Refusal::new(
            format!(
                "Node '{uid}' has no setting called '{name}'. Call {OP_SETTINGS} to see what it does have."
            ),
            OP_SET_VALUE,
            name,
        ));
    }
    let role = port["role"].as_str().unwrap_or_default().to_uppercase();
    if role == ROLE_INTERNAL && port.get("authority").and_then(J::as_bool).unwrap_or(true) {
        return Some(Refusal::new(
            format!("'{name}' is internal state on a node that grants authority (tools, permissions, roots, a model or a plan). Setting it would be granting that authority, so it cannot be written; ask the user to set it."),
            OP_SET_VALUE,
            name,
        ));
    }
    if !SETTABLE_ROLES.contains(&role.as_str()) && role != ROLE_INTERNAL {
        let what = if role.is_empty() { "display".to_string() } else { role.to_lowercase() };
        return Some(Refusal::new(
            format!("'{name}' is a {what} widget, not a setting: it shows what the node computed or holds state the node manages itself. It cannot be written."),
            OP_SET_VALUE,
            name,
        ));
    }
    let datatype = port["datatype"].as_str().unwrap_or_default().to_lowercase();
    if settable_type(&datatype).is_none() {
        return Some(Refusal::new(
            format!("'{name}' carries '{datatype}', which comes from a connection rather than a typed-in value. Connect a node that produces it."),
            OP_SET_VALUE,
            name,
        ));
    }
    if port.get("connected").and_then(J::as_bool).unwrap_or(false) {
        return Some(Refusal::new(
            format!("'{name}' is already fed by a connection, and the upstream value wins over the widget. Disconnect it first, or change the node that feeds it."),
            OP_SET_VALUE,
            name,
        ));
    }
    None
}

/// The model's JSON as the widget's type. Strict one way: `1` is a fine
/// float and `"3"` a fine int, but `"yes"` is not a bool and `1.7` not an
/// int.
pub fn coerce_value(datatype: &str, value: &J) -> Result<J, Refusal> {
    let Some(want) = settable_type(datatype) else {
        return Err(Refusal::new(format!("'{datatype}' is not a settable type."), OP_SET_VALUE, datatype));
    };
    let fail = |why: &str, type_name: &str| {
        Refusal::new(
            format!("Cannot use {} as a {datatype}: {why}. Send a {type_name} instead.", py_repr(value)),
            OP_SET_VALUE,
            datatype,
        )
    };
    match want {
        Want::Bool => value.as_bool().map(J::Bool).ok_or_else(|| fail("not a bool", "bool")),
        Want::Int => match value {
            J::Bool(_) => Err(fail("a bool is not a number", "int")),
            J::Number(n) if n.is_i64() || n.is_u64() => Ok(value.clone()),
            J::Number(n) => {
                let f = n.as_f64().unwrap_or(f64::NAN);
                if f.fract() == 0.0 && f.is_finite() {
                    Ok(json!(f as i64))
                } else {
                    Err(fail("not a whole number", "int"))
                }
            }
            J::String(s) => s.trim().parse::<i64>().map(|v| json!(v)).map_err(|_| {
                fail(&format!("invalid literal for int() with base 10: {}", py_repr(value)), "int")
            }),
            _ => Err(fail("not a number", "int")),
        },
        Want::Float => match value {
            J::Bool(_) => Err(fail("a bool is not a number", "float")),
            J::Number(n) => Ok(json!(n.as_f64().unwrap_or_default())),
            J::String(s) => s.trim().parse::<f64>().map(|v| json!(v)).map_err(|_| {
                fail(&format!("could not convert string to float: {}", py_repr(value)), "float")
            }),
            _ => Err(fail("not a number", "float")),
        },
        Want::Str => match value {
            J::Bool(_) => Err(fail("a bool is not text", "str")),
            J::String(_) => Ok(value.clone()),
            J::Null => Ok(json!("None")),
            other => Ok(J::String(util::py_dumps(other))),
        },
    }
}

/// Python's `repr` of a JSON value, near enough for a refusal.
fn py_repr(v: &J) -> String {
    match v {
        J::String(s) => format!("'{s}'"),
        J::Bool(true) => "True".into(),
        J::Bool(false) => "False".into(),
        J::Null => "None".into(),
        other => util::py_dumps(other),
    }
}

/// Every node that feeds *uid*, transitively.
pub fn upstream_of(uid: &str, edges: &[Edge]) -> HashSet<String> {
    let mut incoming: HashMap<&str, Vec<&str>> = HashMap::new();
    for e in edges {
        incoming.entry(e[2].as_str()).or_default().push(e[0].as_str());
    }
    let mut seen = HashSet::new();
    let mut frontier = vec![uid];
    while let Some(cur) = frontier.pop() {
        for p in incoming.get(cur).into_iter().flatten() {
            if seen.insert(p.to_string()) {
                frontier.push(p);
            }
        }
    }
    seen
}

/// The agent's own execution path: itself and everything upstream.
pub fn protected_nodes(agent_uid: &str, edges: &[Edge]) -> HashSet<String> {
    if agent_uid.is_empty() {
        return HashSet::new();
    }
    let mut s = upstream_of(agent_uid, edges);
    s.insert(agent_uid.into());
    s
}

/// Refuse an edit touching the graph that runs this agent (D73).
pub fn check_self_modification(
    op: &str,
    agent_uid: &str,
    edges: &[Edge],
    targets: &[&str],
) -> Option<Refusal> {
    let guarded = protected_nodes(agent_uid, edges);
    for t in targets {
        if !t.is_empty() && guarded.contains(*t) {
            let which = if *t == agent_uid { "this agent" } else { "a node upstream of this agent" };
            return Some(Refusal::new(
                format!("Refused: '{t}' is {which}. An agent may not modify its own execution path -- the graph running it is not material it edits mid-run."),
                op,
                *t,
            ));
        }
    }
    None
}

/// Why a seam op failed: Weave (or the seam) said no, or Weave could not
/// be reached.
#[derive(Debug)]
pub enum SeamError {
    Refused(String),
    /// Weave refused with structured `data` (a choice refusal's allowed
    /// `{value, label}` options); the tool result carries it.
    RefusedWithData {
        message: String,
        data: J,
    },
    Transport(String),
}

impl SeamError {
    /// The sentence the model reads (Python `CallResult.failure_text`).
    pub fn failure_text(&self) -> String {
        match self {
            SeamError::Refused(m) | SeamError::RefusedWithData { message: m, .. } => m.clone(),
            SeamError::Transport(_) => "Refused: the request could not reach the canvas.".into(),
        }
    }
}

impl From<ControlError> for SeamError {
    fn from(e: ControlError) -> Self {
        if e.refused() {
            let message = format!("Refused: {}", e.message);
            match e.data {
                Some(data) => SeamError::RefusedWithData { message, data },
                None => SeamError::Refused(message),
            }
        } else {
            SeamError::Transport(e.message)
        }
    }
}

type Op = Result<J, SeamError>;

fn refused<T>(m: impl Into<String>) -> Result<T, SeamError> {
    Err(SeamError::Refused(m.into()))
}

fn role_name(r: &str) -> String {
    let up = r.to_uppercase();
    match up.as_str() {
        "INTERNAL" | "BIDIRECTIONAL" | "INPUT" | "OUTPUT" | "DISPLAY" | "ACTION" => up,
        _ => r.to_string(),
    }
}

fn datatype_of(v: &J) -> &'static str {
    match v {
        J::Bool(_) => "bool",
        J::Number(n) if n.is_i64() || n.is_u64() => "int",
        J::Number(_) => "float",
        J::String(_) => "string",
        _ => "any",
    }
}

fn str_of(a: &J, k: &str) -> String {
    match &a[k] {
        J::String(s) => s.clone(),
        J::Null => String::new(),
        other => other.to_string(),
    }
}

fn edge_of(a: &J) -> Edge {
    ["src_id", "src_port", "dst_id", "dst_port"].map(|k| str_of(a, k))
}

fn edges_of(graph: &J) -> Vec<Edge> {
    graph["edges"]
        .as_array()
        .or_else(|| graph["wires"].as_array())
        .into_iter()
        .flatten()
        .filter_map(|w| {
            let w = w.as_array()?;
            (w.len() == 4).then(|| [0, 1, 2, 3].map(|i| w[i].as_str().unwrap_or_default().to_string()))
        })
        .collect()
}

/// The graph tools' seam over the control API (Python `ControlSeam`):
/// each op becomes control calls, and the answers the shapes the canvas
/// seam returns.
pub struct GraphSeam {
    pub client: WeaveControlClient,
    pub agent_uid: String,
    /// Per-kind declarations fetched from `kind.describe`; the full
    /// `graph.kinds` index is never fetched.
    kinds: Mutex<HashMap<String, J>>,
}

impl GraphSeam {
    pub fn new(client: WeaveControlClient, agent_uid: &str) -> Self {
        GraphSeam { client, agent_uid: agent_uid.into(), kinds: Mutex::new(HashMap::new()) }
    }

    fn api(&self, method: &str, params: J) -> Op {
        Ok(self.client.call_blocking(method, params)?)
    }

    /// One edit as one undo step (D72).
    fn edit<T>(&self, label: &str, f: impl FnOnce() -> Result<T, SeamError>) -> Result<T, SeamError> {
        if !self.client.has("history.begin") {
            return f();
        }
        self.api("history.begin", json!({"label": label}))?;
        let out = f();
        let closed = self.api("history.end", json!({}));
        let out = out?;
        closed?;
        Ok(out)
    }

    /// One kind's full declaration, from `kind.describe`, cached by kind.
    pub fn kind(&self, kind: &str, refresh: bool) -> Result<J, SeamError> {
        if kind.is_empty() {
            return refused("No kind was given.");
        }
        if !refresh {
            if let Some(decl) = self.kinds.lock().unwrap_or_else(|e| e.into_inner()).get(kind) {
                return Ok(decl.clone());
            }
        }
        let decl = self.api("kind.describe", json!({"kind": kind}))?;
        self.kinds.lock().unwrap_or_else(|e| e.into_inner()).insert(kind.to_string(), decl.clone());
        Ok(decl)
    }

    fn node(&self, uid: &str) -> Op {
        if uid.is_empty() {
            return refused("No node id was given.");
        }
        match self.client.call_blocking("node.describe", json!({"uid": uid})) {
            Ok(n) => Ok(n),
            Err(e) if e.refused() => refused(format!("no node with id '{uid}' in the graph")),
            Err(e) => Err(e.into()),
        }
    }

    fn port(p: &J) -> J {
        json!({"name": p["name"].as_str().unwrap_or_default(),
               "datatype": p["datatype"].as_str().unwrap_or_default(),
               "description": p["description"].as_str().unwrap_or_default(),
               "connected": p["connected"].as_bool().unwrap_or(false)})
    }

    /// One `list_placeable_nodes` row from either a full declaration or a
    /// compact `graph.kinds` index row.
    fn entry(decl: &J) -> J {
        let meta = &decl["meta"];
        let kind = decl["kind"].as_str().or_else(|| decl["class_name"].as_str()).unwrap_or_default();
        let display_name =
            meta["name"].as_str().or_else(|| decl["name"].as_str()).filter(|n| !n.is_empty()).unwrap_or(kind);
        let description = meta["description"]
            .as_str()
            .or_else(|| decl["description"].as_str())
            .or_else(|| decl["summary"].as_str())
            .unwrap_or_default()
            .trim();
        let class = meta["class"].as_str().or_else(|| decl["class"].as_str()).unwrap_or_default();
        let subclass = meta["subclass"].as_str().or_else(|| decl["subclass"].as_str()).unwrap_or_default();
        let category: Vec<&str> = [class, subclass].into_iter().filter(|c| !c.is_empty()).collect();
        let tags = meta.get("tags").or_else(|| decl.get("tags")).and_then(J::as_array).cloned();
        let ports = |side: &str| -> Vec<J> {
            decl["ports"][side]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|p| match p {
                    J::String(text) => {
                        let (name, datatype) = text.split_once(':').unwrap_or((text.as_str(), ""));
                        Some(json!({"name": name, "datatype": datatype, "description": ""}))
                    }
                    J::Object(_) => Some(json!({
                        "name": p["name"].as_str().unwrap_or_default(),
                        "datatype": p["type"].as_str().or_else(|| p["datatype"].as_str()).unwrap_or_default(),
                        "description": p["description"].as_str().unwrap_or_default(),
                    })),
                    _ => None,
                })
                .collect()
        };
        json!({
            "class_name": kind,
            "display_name": display_name,
            "description": description,
            "category": category.join("/"),
            "tags": tags.unwrap_or_default(),
            "inputs": ports("inputs"),
            "outputs": ports("outputs"),
        })
    }

    /// A node's settings rows, sorted by name.
    fn rows(&self, node: &J) -> Result<Vec<J>, SeamError> {
        let kind = node["kind"].as_str().unwrap_or_default();
        let decl = self.kind(kind, false)?;
        // Start from the kind's declared controls, then overlay the node's own
        // (dynamic) control rows field by field: a dynamic shape may change
        // defaults, options or visibility per field without replacing the
        // declaration wholesale.
        let mut controls: HashMap<String, J> = HashMap::new();
        for control in decl["controls"].as_array().into_iter().flatten() {
            if let Some(name) = control["name"].as_str() {
                controls.insert(name.to_string(), control.clone());
            }
        }
        for control in node["controls"].as_array().into_iter().flatten() {
            let Some(name) = control["name"].as_str() else { continue };
            let entry = controls.entry(name.to_string()).or_insert_with(|| json!({}));
            if let (Some(entry), Some(given)) = (entry.as_object_mut(), control.as_object()) {
                for (key, value) in given {
                    if !value.is_null() {
                        entry.insert(key.clone(), value.clone());
                    }
                }
            }
        }
        let connected: HashSet<&str> = node["inputs"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|p| p["connected"].as_bool().unwrap_or(false))
            .filter_map(|p| p["name"].as_str())
            .collect();
        let authority = grants_authority(
            decl["ports"]["outputs"].as_array().into_iter().flatten().filter_map(|p| p["type"].as_str()),
            decl["module"].as_str().unwrap_or_default(),
        );
        let mut rows: Vec<J> = node["params"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|p| {
                let name = p["name"].as_str().unwrap_or_default();
                let c = controls.get(name);
                let datatype = c
                    .and_then(|c| c["datatype"].as_str())
                    .filter(|d| !d.is_empty())
                    .unwrap_or_else(|| datatype_of(&p["value"]));
                let control_kind = c.and_then(|c| c["kind"].as_str()).unwrap_or_default();
                let options: Vec<J> = if control_kind == "choice" {
                    c.and_then(|c| c["options"].as_array())
                        .into_iter()
                        .flatten()
                        .map(|o| {
                            let mut row = json!({
                                "value": o.get("value").cloned().unwrap_or(J::Null),
                                "label": o.get("label").cloned().unwrap_or(J::Null),
                            });
                            if let Some(doc) = o.get("doc").filter(|d| !d.is_null()) {
                                row["doc"] = doc.clone();
                            }
                            row
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                json!({
                    "name": name,
                    "role": role_name(p["role"].as_str().unwrap_or_default()),
                    "kind": control_kind,
                    "datatype": datatype,
                    "description": c.and_then(|c| c["description"].as_str()).unwrap_or_default(),
                    "connected": connected.contains(name),
                    "value": p["value"],
                    "default": p["default"],
                    "options": options,
                    "exists": true,
                    "authority": authority,
                })
            })
            .collect();
        rows.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
        Ok(rows)
    }

    /// Do *op* with *args* (the tool's arguments plus the policy's extras).
    pub fn call(&self, op: &str, args: &J) -> Op {
        match op {
            OP_LIST => self.list(args),
            OP_DESCRIBE => self.describe(),
            OP_PLACE => self.place(args),
            OP_CONNECT => self.connect(args),
            OP_DISCONNECT => self.disconnect(args),
            OP_REMOVE => self.remove(args),
            OP_SETTINGS => self.settings(args),
            OP_SET_VALUE => self.set_value(args),
            OP_EVALUATE => self.evaluate(args),
            OP_READ => self.read(args),
            OP_FIND => self.find(args),
            OP_DESCRIBE_KIND => self.describe_kind(args),
            OP_PREVIEW_KIND => self.preview_kind(args),
            OP_PRESS => self.press(args),
            _ => refused(format!("unknown operation '{op}'")),
        }
    }

    fn list(&self, args: &J) -> Op {
        let allowed: Vec<J> = args["allowed"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(J::as_str)
            .map(|name| json!(name))
            .collect();
        if allowed.is_empty() {
            return Ok(json!({"total": 0, "nodes": []}));
        }
        let found = self.api("graph.kinds", json!({"only": allowed}))?;
        let mut entries = Vec::new();
        for row in found["kinds"].as_array().into_iter().flatten() {
            if row["availability"].as_str().is_some_and(|availability| availability != "available") {
                continue;
            }
            entries.push(Self::entry(row));
        }
        Ok(json!({"total": entries.len(), "nodes": entries}))
    }

    fn find(&self, args: &J) -> Op {
        let mut params = serde_json::Map::new();
        let query = str_of(args, "query");
        if !query.trim().is_empty() {
            params.insert("query".into(), json!(query));
        }
        let class = str_of(args, "class");
        if !class.trim().is_empty() {
            params.insert("class".into(), json!(class));
        }
        if let Some(only) = args.get("only").and_then(J::as_array).filter(|a| !a.is_empty()) {
            params.insert("only".into(), J::Array(only.clone()));
        }
        for key in ["limit", "offset"] {
            if let Some(value) = args.get(key).filter(|value| !value.is_null()) {
                params.insert(key.into(), value.clone());
            }
        }
        let detail = str_of(args, "detail");
        if !detail.trim().is_empty() {
            params.insert("detail".into(), json!(detail.trim()));
        }
        self.api("graph.kinds", J::Object(params))
    }

    fn press(&self, args: &J) -> Op {
        let uid = str_of(args, "uid");
        let action = str_of(args, "action");
        if uid.trim().is_empty() {
            return refused("No node id was given.");
        }
        if action.trim().is_empty() {
            return refused("No action was given.");
        }
        if PERSON_ONLY_ACTIONS.iter().any(|(_, name)| *name == action) {
            let node = self.node(&uid)?;
            let kind = node["kind"].as_str().unwrap_or_default();
            if is_person_only_action(kind, &action) {
                return refused(format!(
                    "Only the person at the window can press '{action}' on a {kind} node; an agent may \
                     not remove a worktree with Force remove. Ask the person to press it."
                ));
            }
        }
        let approved = args["approved"].as_bool().unwrap_or(false);
        if !approved {
            let described = self.api("graph.describe", json!({}))?;
            let targets = BTreeSet::from([uid.clone()]);
            if let Some(refusal) =
                self.effect_refusal(&described, &targets, &format!("pressing '{action}' on '{uid}'"))
            {
                return Err(refusal);
            }
        }
        self.api("node.press", json!({"uid": uid, "action": action}))
    }

    fn describe_kind(&self, args: &J) -> Op {
        let kind = str_of(args, "kind");
        if kind.trim().is_empty() {
            return refused("No kind was given.");
        }
        self.kind(kind.trim(), false)
    }

    fn preview_kind(&self, args: &J) -> Op {
        let kind = str_of(args, "kind");
        if kind.trim().is_empty() {
            return refused("No kind was given.");
        }
        let facts = match args.get("facts") {
            None | Some(J::Null) => json!({}),
            Some(v) if v.is_object() => v.clone(),
            Some(_) => return refused("\"facts\" must be an object."),
        };
        self.api("kind.preview", json!({"kind": kind.trim(), "facts": facts}))
    }

    fn describe(&self) -> Op {
        let g = self.api("graph.describe", json!({}))?;
        let nodes: Vec<J> = g["nodes"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|n| {
                let ports = |side: &str| -> Vec<J> { n[side].as_array().into_iter().flatten().map(Self::port).collect() };
                json!({"id": n["uid"], "class_name": n["kind"], "title": n["title"].as_str().unwrap_or_default(),
                       "position": n.get("pos").filter(|p| !p.is_null()).cloned().unwrap_or(json!([0.0, 0.0])),
                       "inputs": ports("inputs"), "outputs": ports("outputs")})
            })
            .collect();
        let edges: Vec<J> = edges_of(&g).into_iter().map(|e| json!(e)).collect();
        Ok(json!({"nodes": nodes, "edges": edges, "agent_id": self.agent_uid}))
    }

    fn place(&self, args: &J) -> Op {
        let kind = str_of(args, "class_name");
        // A miss may be a kind loaded since the cache was filled: refresh its
        // declaration, and refuse a kind the host cannot place now.
        let decl = match self.kind(&kind, true) {
            Ok(decl) => decl,
            Err(SeamError::Refused(_)) => {
                return refused(format!("'{kind}' is not a node kind this Weave can build"));
            }
            Err(e) => return Err(e),
        };
        if let Some(availability) = decl["availability"].as_str().filter(|a| *a != "available") {
            return refused(format!("'{kind}' cannot be placed: {availability}"));
        }
        let pos = args["position"]
            .as_array()
            .map(|p| p.iter().map(|v| v.as_f64().unwrap_or(0.0)).collect::<Vec<_>>());
        let pos = pos.filter(|p| p.len() == 2).unwrap_or(vec![0.0, 0.0]);
        let mut params = json!({"kind": kind, "pos": pos});
        let title = str_of(args, "title").trim().to_string();
        if !title.is_empty() {
            params["title"] = json!(title);
        }
        let uid = self.edit(&format!("Agent: place {kind}"), || {
            let added = self.api("node.add", params)?;
            Ok(added["uid"].as_str().unwrap_or_default().to_string())
        })?;
        let node = self.node(&uid)?;
        Ok(json!({"id": uid, "class_name": node["kind"].as_str().unwrap_or(&kind),
                  "title": node["title"].as_str().unwrap_or(&title),
                  "position": node.get("pos").filter(|p| !p.is_null()).cloned().unwrap_or(json!(pos))}))
    }

    fn connect(&self, args: &J) -> Op {
        let e = edge_of(args);
        let dst = self.node(&e[2])?;
        let taken = dst["inputs"]
            .as_array()
            .into_iter()
            .flatten()
            .any(|p| p["name"].as_str() == Some(&e[3]) && p["connected"].as_bool().unwrap_or(false));
        if taken {
            return refused(format!("'{}' on '{}' is already connected; disconnect it first.", e[3], e[2]));
        }
        let label = format!("Agent: connect {}.{} -> {}.{}", e[0], e[1], e[2], e[3]);
        self.edit(&label, || {
            match self.client.call_blocking(
                "wire.connect",
                json!({"src": e[0], "output": e[1], "dst": e[2], "input": e[3], "replace": false}),
            ) {
                Ok(_) => Ok(()),
                Err(x) if x.refused() => refused(format!("the connection was refused: {}", x.message)),
                Err(x) => Err(x.into()),
            }
        })?;
        Ok(json!({"edge": e}))
    }

    fn disconnect(&self, args: &J) -> Op {
        let e = edge_of(args);
        let wires = edges_of(&self.api("graph.describe", json!({}))?);
        if !wires.contains(&e) {
            return refused(format!(
                "there is no edge {} in the graph",
                util::py_dumps(&json!(e)).replace('"', "'")
            ));
        }
        self.edit(&format!("Agent: disconnect {}.{}", e[2], e[3]), || {
            self.api("wire.disconnect", json!({"dst": e[2], "input": e[3]}))
        })?;
        Ok(json!({"edge": e}))
    }

    fn remove(&self, args: &J) -> Op {
        let uid = str_of(args, "id");
        self.node(&uid)?;
        let touching = edges_of(&self.api("graph.describe", json!({}))?)
            .iter()
            .filter(|w| w[0] == uid || w[2] == uid)
            .count();
        self.edit(&format!("Agent: remove {uid}"), || self.api("node.remove", json!({"uid": uid})))?;
        Ok(json!({"id": uid, "edges_removed": touching}))
    }

    fn settings(&self, args: &J) -> Op {
        let uid = str_of(args, "id");
        let node = self.node(&uid)?;
        let rows: Vec<J> = self
            .rows(&node)?
            .into_iter()
            .map(|r| {
                let refusal = check_settable(&r, &uid);
                json!({"name": r["name"], "role": r["role"], "kind": r["kind"],
                       "datatype": r["datatype"], "description": r["description"],
                       "connected": r["connected"], "value": r["value"], "default": r["default"],
                       "options": r["options"],
                       "settable": refusal.is_none(),
                       "why_not": refusal.map(|x| x.reason).unwrap_or_default()})
            })
            .collect();
        let kind = node["kind"].as_str().unwrap_or_default();
        let mut out = json!({"id": uid, "class_name": kind,
                  "title": node["title"].as_str().unwrap_or_default(), "settings": rows});
        if let Ok(decl) = self.kind(kind, false) {
            if let Some(trigger) = decl["trigger"].as_str() {
                out["trigger"] = json!(trigger);
            }
            if decl["trigger"] == "manual" {
                for key in ["trigger_action", "trigger_actions", "trigger_note"] {
                    if let Some(v) = decl.get(key) {
                        out[key] = v.clone();
                    }
                }
            }
        }
        Ok(out)
    }

    fn set_value(&self, args: &J) -> Op {
        let (uid, name) = (str_of(args, "id"), str_of(args, "port"));
        let rows = self.rows(&self.node(&uid)?)?;
        let row = rows.iter().find(|r| r["name"].as_str() == Some(&name)).cloned();
        let row = row.unwrap_or_else(|| json!({"name": name, "exists": false}));
        if let Some(r) = check_settable(&row, &uid) {
            let available: Vec<&str> = rows
                .iter()
                .filter(|x| check_settable(x, &uid).is_none())
                .filter_map(|x| x["name"].as_str())
                .collect();
            let available = if available.is_empty() { "nothing".to_string() } else { available.join(", ") };
            return refused(format!("{} Settable here: {available}.", r.reason));
        }
        let value = coerce_value(row["datatype"].as_str().unwrap_or_default(), &args["value"])
            .map_err(|r| SeamError::Refused(r.reason))?;
        let before = row["value"].clone();
        let after = self.edit(&format!("Agent: set {uid}.{name}"), || {
            let set = self.api("param.set", json!({"uid": uid, "name": name, "value": value}))?;
            Ok(set.get("value").cloned().unwrap_or(value.clone()))
        })?;
        let note = if same_value(&after, &value) {
            ""
        } else {
            "the node adjusted the value; 'value' is what it holds now"
        };
        Ok(
            json!({"id": uid, "port": name, "requested": value, "value": after, "previous": before, "note": note}),
        )
    }

    fn evaluate(&self, args: &J) -> Op {
        let mut ids: Vec<String> = args["ids"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str().map(String::from))
            .collect();
        let exclude: HashSet<String> = args["exclude"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|v| v.as_str().map(String::from))
            .collect();
        let described = self.api("graph.describe", json!({}))?;
        if !exclude.is_empty() && ids.is_empty() {
            ids = described["nodes"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|n| n["uid"].as_str())
                .filter(|u| !exclude.contains(*u))
                .map(String::from)
                .collect();
        }
        let approved = args["approved"].as_bool().unwrap_or(false);
        if !approved {
            let targets = Self::eval_targets(&described, &ids, &exclude);
            if let Some(refusal) = self.effect_refusal(&described, &targets, "evaluate") {
                return Err(refusal);
            }
        }
        let manual = self.manual_nodes(&described, &ids, &exclude);
        let params = if ids.is_empty() { json!({}) } else { json!({"roots": ids}) };
        let out = self.api("graph.evaluate", params)?;
        let errors = out.get("errors").cloned().unwrap_or(json!([]));
        let evaluated = if ids.is_empty() { json!("all") } else { json!(ids) };
        let mut result = json!({"evaluated": evaluated, "errors": errors});
        if !manual.is_empty() {
            result["manual"] = J::Array(manual);
        }
        Ok(result)
    }

    /// The nodes one evaluation would run: `ids` plus their upstream, or every
    /// node when `ids` is empty, with `exclude` subtracted from all of them.
    fn eval_targets(described: &J, ids: &[String], exclude: &HashSet<String>) -> BTreeSet<String> {
        let nodes = described["nodes"].as_array().cloned().unwrap_or_default();
        let edges = edges_of(described);
        let mut targets: BTreeSet<String> = BTreeSet::new();
        if ids.is_empty() {
            for node in &nodes {
                if let Some(uid) = node["uid"].as_str() {
                    targets.insert(uid.to_string());
                }
            }
        } else {
            for id in ids {
                targets.insert(id.clone());
                targets.extend(upstream_of(id, &edges));
            }
        }
        targets.retain(|uid| !exclude.contains(uid));
        targets
    }

    /// A refusal when any node that would be run is declared destructive or
    /// writes outside its ports: those need the user's explicit approval.
    fn effect_refusal(&self, described: &J, targets: &BTreeSet<String>, action: &str) -> Option<SeamError> {
        let nodes = described["nodes"].as_array().cloned().unwrap_or_default();
        let mut risky = Vec::new();
        for uid in targets {
            let Some(node) = nodes.iter().find(|n| n["uid"].as_str() == Some(uid.as_str())) else {
                continue;
            };
            let kind = node["kind"].as_str().unwrap_or_default();
            let Ok(decl) = self.kind(kind, false) else { continue };
            let effects = &decl["effects"];
            let destructive = effects["destructive"].as_bool() == Some(true);
            let writes: Vec<&str> = effects["writes"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(J::as_str)
                .filter(|written| !written.trim().is_empty())
                .collect();
            if !destructive && writes.is_empty() {
                continue;
            }
            let mut what = Vec::new();
            if destructive {
                what.push("destructive".to_string());
            }
            if !writes.is_empty() {
                what.push(format!("writes {}", writes.join(", ")));
            }
            risky.push(json!({
                "id": uid,
                "kind": kind,
                "destructive": destructive,
                "writes": writes,
                "effects": what.join("; "),
            }));
        }
        if risky.is_empty() {
            return None;
        }
        let names: Vec<String> = risky
            .iter()
            .map(|row| {
                format!(
                    "'{}' ({}, {})",
                    row["id"].as_str().unwrap_or_default(),
                    row["kind"].as_str().unwrap_or_default(),
                    row["effects"].as_str().unwrap_or_default()
                )
            })
            .collect();
        Some(SeamError::RefusedWithData {
            message: format!(
                "Refused: {action} would run nodes with side effects: {}. Ask the user before running \
                 them, then retry with approved=true, or exclude them.",
                names.join(", ")
            ),
            data: json!({"needs_approval": risky}),
        })
    }

    /// The manual kinds among the nodes an evaluation runs, with the action
    /// evaluation leaves unrun. Pressing an action is not evaluation's job.
    fn manual_nodes(&self, described: &J, ids: &[String], exclude: &HashSet<String>) -> Vec<J> {
        let nodes = described["nodes"].as_array().cloned().unwrap_or_default();
        let targets = Self::eval_targets(described, ids, exclude);
        let mut rows = Vec::new();
        for uid in targets {
            let Some(node) = nodes.iter().find(|n| n["uid"].as_str() == Some(uid.as_str())) else {
                continue;
            };
            let kind = node["kind"].as_str().unwrap_or_default();
            let Ok(decl) = self.kind(kind, false) else { continue };
            if decl["trigger"].as_str() != Some("manual") {
                continue;
            }
            rows.push(json!({
                "id": uid,
                "kind": kind,
                "trigger": "manual",
                "trigger_action": decl.get("trigger_action").cloned().unwrap_or(J::Null),
                "trigger_actions": decl.get("trigger_actions").cloned().unwrap_or(json!([])),
                "trigger_note": decl.get("trigger_note").cloned().unwrap_or(J::Null),
            }));
        }
        rows
    }

    fn read(&self, args: &J) -> Op {
        let (uid, port) = (str_of(args, "id"), str_of(args, "port"));
        let node = self.node(&uid)?;
        let outputs: Vec<&str> =
            node["outputs"].as_array().into_iter().flatten().filter_map(|p| p["name"].as_str()).collect();
        if !outputs.contains(&port.as_str()) {
            let names = if outputs.is_empty() { "none".to_string() } else { outputs.join(", ") };
            let kind = node["kind"].as_str().unwrap_or_default();
            let reads_as =
                self.kind(kind, false).ok().and_then(|d| d["reads_as"].as_str().map(str::to_string));
            if let Some(control) = reads_as.as_deref().and_then(|r| r.strip_prefix("control:")) {
                return refused(format!(
                    "'{uid}' has no output '{port}' (its outputs: {names}). This kind shows its \
                     result in the display control '{control}'; read it with {OP_SETTINGS}."
                ));
            }
            return refused(format!("'{uid}' has no output '{port}' (its outputs: {names})."));
        }
        let evaluate = args["evaluate"].as_bool().unwrap_or(true);
        let approved = args["approved"].as_bool().unwrap_or(false);
        if evaluate && !approved {
            let described = self.api("graph.describe", json!({}))?;
            let edges = edges_of(&described);
            let mut targets: BTreeSet<String> = upstream_of(&uid, &edges).into_iter().collect();
            targets.insert(uid.clone());
            if let Some(refusal) =
                self.effect_refusal(&described, &targets, &format!("reading '{uid}.{port}'"))
            {
                return Err(refusal);
            }
        }
        let method = if evaluate { "node.request" } else { "node.cached" };
        let out = self.api(method, json!({"uid": uid, "port": port}))?;
        Ok(
            json!({"id": uid, "port": port, "value": out["value"], "state": out["state"], "error": out["error"]}),
        )
    }
}

/// Python's `==` between two JSON numbers (`4 == 4.0`).
fn same_value(a: &J, b: &J) -> bool {
    match (a.as_f64(), b.as_f64()) {
        (Some(x), Some(y)) => x == y,
        _ => a == b,
    }
}

/// What a run lends the graph tools: the seam, the run's record and which
/// node is the agent.
#[derive(Clone)]
pub struct GraphBinding {
    pub seam: Arc<GraphSeam>,
    pub scope: Arc<Mutex<RunScope>>,
    pub agent_uid: String,
}

impl GraphBinding {
    /// A fresh run on *client*, whose agent is *agent_uid* (empty for a
    /// headless run with no Agent node in the graph).
    pub fn new(client: WeaveControlClient, agent_uid: &str) -> Self {
        GraphBinding {
            seam: Arc::new(GraphSeam::new(client, agent_uid)),
            scope: Arc::default(),
            agent_uid: agent_uid.into(),
        }
    }
}

/// Where the tools find this run's graph. Bound at the start of a run and
/// unbound at its end: a binding left behind would let the next run take
/// apart the last one's nodes.
#[derive(Clone, Default)]
pub struct GraphSlot(Arc<Mutex<Option<GraphBinding>>>);

impl GraphSlot {
    pub fn bind(&self, b: Option<GraphBinding>) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = b;
    }
    pub fn get(&self) -> Option<GraphBinding> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

/// Python's `GraphResult`.
fn result(ok: bool, op: &str, result: J, message: &str) -> Result<String, String> {
    util::out(json!({"ok": ok, "op": op, "result": result, "message": message}))
}

fn refusal(r: Refusal) -> Result<String, String> {
    result(false, &r.op, json!({"subject": r.subject}), &r.reason)
}

fn no_canvas(op: &str) -> Result<String, String> {
    result(
        false,
        op,
        json!({}),
        "This run cannot edit the graph: there is no canvas bound to it (a headless evaluation, a subagent, or a graph that closed). Nothing was changed.",
    )
}

fn answered(op: &str, r: Op) -> Result<String, String> {
    match r {
        Ok(v) => result(true, op, if v.is_null() { json!({}) } else { v }, ""),
        Err(SeamError::RefusedWithData { message, data }) => result(false, op, data, &message),
        Err(e) => result(false, op, json!({}), &e.failure_text()),
    }
}

/// (edges, nodes) as `describe_graph` has them; empty if it fails.
fn graph_of(seam: &GraphSeam) -> (Vec<Edge>, Vec<J>) {
    match seam.call(OP_DESCRIBE, &json!({})) {
        Ok(g) => (edges_of(&g), g["nodes"].as_array().cloned().unwrap_or_default()),
        Err(_) => (vec![], vec![]),
    }
}

/// Whether *op* on *node* is refused: on the agent's path (*guarded*, or
/// the node itself), or too little access.
fn edit_refusal(op: &str, b: &GraphBinding, node: &str, guarded: &[&str]) -> Option<Refusal> {
    let (edges, nodes) = graph_of(&b.seam);
    let targets = if guarded.is_empty() { vec![node] } else { guarded.to_vec() };
    if let Some(r) = check_self_modification(op, &b.agent_uid, &edges, &targets) {
        return Some(r);
    }
    let scope = b.scope.lock().unwrap_or_else(|e| e.into_inner());
    check_access(op, node, &node_access(&nodes, &scope, node))
}

/// One tool's body, off the async threads: the binding and the arguments.
type Body = fn(&Whitelist, &GraphBinding, &Args) -> Result<String, String>;

fn tool(
    name: &'static str,
    desc: String,
    schema: J,
    floor: Floor,
    slot: &GraphSlot,
    allowed: &Whitelist,
    body: Body,
) -> Arc<dyn Tool> {
    let (slot, allowed) = (slot.clone(), allowed.clone());
    FnTool::new(name, &desc, schema, move |a: Args, _ctx| {
        let (slot, allowed) = (slot.clone(), allowed.clone());
        async move {
            // The whitelist refuses before anything else, canvas or not.
            if name == OP_PLACE {
                if let Some(r) = allowed.check(&util::s(&a, "class_name", "")) {
                    return refusal(r);
                }
            }
            let Some(b) = slot.get() else { return no_canvas(name) };
            tokio::task::spawn_blocking(move || body(&allowed, &b, &a)).await.map_err(|e| e.to_string())?
        }
    })
    .floor(floor)
    .sequential()
    .arc()
}

fn edge_schema() -> J {
    object(
        &[
            ("src_id", string("Id of the source node.")),
            ("src_port", string("Output port name on the source.")),
            ("dst_id", string("Id of the destination node.")),
            ("dst_port", string("Input port name on the destination.")),
        ],
        &["src_id", "src_port", "dst_id", "dst_port"],
    )
}

fn described(desc: &str, procedure: &str) -> String {
    format!("{desc}\n\n{procedure}")
}

/// The fourteen graph-authoring tools against *whitelist*, finding their
/// graph in *slot*. Reads (including the three declaration tools) are
/// read-only; edits, evaluation and pressing a manual action are mutating, so
/// the standard policy asks before each (disconnect and remove too, which
/// Python always asked about).
pub fn graph_tools(whitelist: Whitelist, slot: &GraphSlot) -> Vec<Arc<dyn Tool>> {
    let empty_note = if whitelist.is_empty() {
        "\n- NOTE: no node classes are whitelisted, so placement will be refused. Ask the user to tick classes on the ToolBox node."
    } else {
        ""
    };
    let w = &whitelist;
    let no_args = object(&[], &[]);
    vec![
        tool(
            OP_LIST,
            described(
                "List the node classes you are allowed to place on the canvas, with their descriptions and ports. Only available kinds are listed; placement is refused for anything not on this list.",
                &format!("Read the placement whitelist.\n- Returns {{class_name, display_name, description, category, tags, inputs[], outputs[]}} per class.\n- Port entries carry the datatype: two ports connect only if the type system allows it, so read them before connecting.\n- A whitelisted kind that is unavailable is left out; use find_kinds or describe_kind to see its availability and why.\n- Use describe_kind for a kind's controls, options, examples and effects, and preview_kind for a dynamic kind's shape.{empty_note}"),
            ),
            no_args.clone(),
            Floor::ReadOnly,
            slot,
            w,
            |allowed, b, _| answered(OP_LIST, b.seam.call(OP_LIST, &json!({"allowed": allowed.names()}))),
        ),
        tool(
            OP_DESCRIBE,
            described(
                "Describe the current graph: every node (id, class, title, position, ports and which are connected) and every edge as (src_id, src_port, dst_id, dst_port).",
                "Read the canvas before changing it.\n- Place nodes *relative* to what is there; reuse a node rather than duplicating it.\n- 'connected' on an input port means it is taken.\n- 'access' on a node is what you may do to it: none (read it, wire from its outputs), connect (also wire into its inputs), configure (also change its settings), full (also remove it).\n- 'agent_id' is you: neither you nor anything upstream of you may be edited.",
            ),
            no_args.clone(),
            Floor::ReadOnly,
            slot,
            w,
            |_, b, _| answered(OP_DESCRIBE, b.seam.call(OP_DESCRIBE, &json!({}))),
        ),
        tool(
            OP_SETTINGS,
            described(
                "List one node's settings: every widget with its name, kind, type, current value, default, options (for choice controls), and whether you may write it.",
                "Read a node's configuration before changing it.\n- Settable or not, you may write only with 'configure' access to the node (see describe_graph).\n- settable=false comes with why_not: a display widget, an internal switch on a node that grants authority (tools, permissions, roots, a model, a plan), an object port that needs a connection, or a port something is already wired into.\n- A value node's text box or number field is internal and settable: that is how you type into one.\n- Choice controls save a token: set one of options[].value; label is display only, and an unknown value is refused with the allowed options.\n- A manual kind has trigger_note naming the action evaluate leaves unrun (call press_node_action with trigger_action).\n- 'value' is what the widget holds right now, so this also reads results off a node you placed.",
            ),
            object(&[("id", string("Id of the node to inspect."))], &["id"]),
            Floor::ReadOnly,
            slot,
            w,
            |_, b, a| answered(OP_SETTINGS, b.seam.call(OP_SETTINGS, &J::Object(a.clone()))),
        ),
        tool(
            OP_READ,
            described(
                "Read one output port's value off a node: what it computed.",
                "Read a result.\n- Port names come from describe_graph.\n- An out-of-date node is evaluated first unless evaluate=false; this agent and what feeds it are only ever read as they are.\n- Large values come back summarised (an array's dtype and shape).\n- A display-only kind has no output port: the refusal names the display control to read with list_node_settings.",
            ),
            object(
                &[
                    ("id", string("Id of the node to read.")),
                    ("port", json!({"type": "string", "minLength": 1, "description": "Output port name."})),
                    ("evaluate", boolean("Evaluate the node first if it is out of date (false: its last value).", true)),
                    ("approved", boolean("Set true only after the user explicitly approves running the nodes listed in a prior needs_approval refusal.", false)),
                ],
                &["id", "port"],
            ),
            Floor::ReadOnly,
            slot,
            w,
            |_, b, a| {
                let mut args = J::Object(a.clone());
                let id = util::s(a, "id", "");
                if util::b(a, "evaluate", true) && protected_nodes(&b.agent_uid, &graph_of(&b.seam).0).contains(&id) {
                    args["evaluate"] = json!(false);
                }
                answered(OP_READ, b.seam.call(OP_READ, &args))
            },
        ),
        tool(
            OP_FIND,
            described(
                "Search the node kinds this Weave can build: compact index rows by default (kind, name, class, subclass, summary, ports, execution, dynamic, availability), or full declarations without examples when detail=\"full\". Use it to find a kind by purpose before describe_kind.",
                "Find a kind.\n- query matches the kind id, name, summary, description, tags, aliases and port names/types; an omitted or empty query matches all.\n- class filters by class (case-insensitive); only restricts to exact kind ids.\n- limit and offset page the rows; total says how many matched.\n- detail defaults to \"index\" (compact rows, no controls or examples); pass \"full\" for full declarations without examples, or call describe_kind for one kind including examples and preview_kind for a dynamic kind's ports and controls.\n- find_kinds searches all kinds Weave can build and is not narrowed by the placement whitelist; use list_placeable_nodes to see only whitelisted kinds you may place (place_node still enforces the whitelist).\n- availability must be \"available\" to place a kind; an unavailable row says why (load its plugin set first).",
            ),
            object(
                &[
                    ("query", string("Words to match in the kind id, name, summary, tags, aliases or port names/types (omitted matches all).")),
                    ("class", string("Only kinds in this class (case-insensitive).")),
                    ("only", strings("Only these exact kind ids.")),
                    ("limit", json!({"type": "integer", "minimum": 0, "description": "Maximum number of rows to return."})),
                    ("offset", json!({"type": "integer", "minimum": 0, "description": "Number of rows to skip before returning."})),
                    ("detail", json!({"type": "string", "enum": ["index", "full"], "default": "index", "description": "Row shape: \"index\" (compact rows, default) or \"full\" (declarations without examples)."})),
                ],
                &[],
            ),
            Floor::ReadOnly,
            slot,
            w,
            |_, b, a| answered(OP_FIND, b.seam.call(OP_FIND, &J::Object(a.clone()))),
        ),
        tool(
            OP_DESCRIBE_KIND,
            described(
                "Describe one node kind in full: its declaration (ports with types, controls including choice options and their docs, examples, capabilities, effects, state) plus derived trigger/trigger_actions/trigger_note (manual kinds), availability, reads_as (where a display-only kind's result is read), actions and types (port type notes and casts).",
                "Read a kind before placing or configuring it.\n- Ports use type; controls keep datatype. Choice controls save options[].value tokens; labels are display only.\n- examples show valid inputs, params and outputs.\n- A manual kind's trigger_note says evaluation leaves its action unrun and which action to call with press_node_action.\n- A display-only kind's reads_as is \"control:<name>\": read that setting with list_node_settings.\n- effects says what the node does outside its ports (reads, writes, destructive, net, gpu, cost); ask the user before running a destructive or file-writing kind.",
            ),
            object(&[("kind", string("Kind id from find_kinds or list_placeable_nodes."))], &["kind"]),
            Floor::ReadOnly,
            slot,
            w,
            |_, b, a| answered(OP_DESCRIBE_KIND, b.seam.call(OP_DESCRIBE_KIND, &J::Object(a.clone()))),
        ),
        tool(
            OP_PREVIEW_KIND,
            described(
                "Preview a kind's ports and controls for some facts, without placing a node. For a dynamic kind the facts choose the shape; facts outside the ranges its structure.facts declares are refused.",
                "Preview a dynamic kind.\n- facts is an object of fact name to value, e.g. {\"dims\": 3}; see structure.facts in describe_kind.\n- Returns {kind, facts, ports, controls}: the shape the node would have for those facts.\n- Use this instead of placing a node to see generated ports such as dim_0, dim_1, ... and their controls.",
            ),
            object(
                &[
                    ("kind", string("Kind id from find_kinds or list_placeable_nodes.")),
                    ("facts", json!({"type": "object", "description": "The facts (see structure.facts in describe_kind)."})),
                ],
                &["kind", "facts"],
            ),
            Floor::ReadOnly,
            slot,
            w,
            |_, b, a| answered(OP_PREVIEW_KIND, b.seam.call(OP_PREVIEW_KIND, &J::Object(a.clone()))),
        ),
        tool(
            OP_PLACE,
            described(
                "Place a whitelisted node on the canvas at a position. Returns the new node's id, which you need in order to connect it.",
                &format!("Add one node to the graph.\n- class_name must come from list_placeable_nodes and be available to place.\n- Check describe_graph first so the position does not land on top of an existing node.\n- One call is one undo step for the user.{empty_note}"),
            ),
            object(
                &[
                    ("class_name", json!({"type": "string", "minLength": 1, "description": "Class name of the node to place (from list_placeable_nodes)."})),
                    ("x", json!({"type": "number", "default": 0.0, "description": "Canvas x position."})),
                    ("y", json!({"type": "number", "default": 0.0, "description": "Canvas y position."})),
                    ("title", json!({"type": "string", "default": "", "description": "Optional title for the new node."})),
                ],
                &["class_name"],
            ),
            Floor::Mutating,
            slot,
            w,
            |_, b, a| {
                let xy = |k: &str| a.get(k).and_then(J::as_f64).unwrap_or(0.0);
                let args = json!({"class_name": util::s(a, "class_name", ""), "position": [xy("x"), xy("y")],
                                  "title": util::s(a, "title", "")});
                let r = b.seam.call(OP_PLACE, &args);
                if let Ok(v) = &r {
                    if let Some(id) = v["id"].as_str().filter(|i| !i.is_empty()) {
                        b.scope.lock().unwrap_or_else(|e| e.into_inner()).placed(id);
                    }
                }
                answered(OP_PLACE, r)
            },
        ),
        tool(
            OP_CONNECT,
            described(
                "Connect one node's output port to another node's input port. Refused with a reason if the port types do not connect.",
                "Add one edge.\n- Port names and datatypes come from describe_graph / list_placeable_nodes.\n- A refusal names the two datatypes: pick a different port or an adapter node rather than retrying the same edge.\n- Wiring from any node's outputs is fine; wiring into a node's inputs needs 'connect' access to it (see describe_graph).\n- You may not connect anything to yourself or to a node upstream of you.",
            ),
            edge_schema(),
            Floor::Mutating,
            slot,
            w,
            |_, b, a| {
                let args = J::Object(a.clone());
                let e = edge_of(&args);
                if let Some(r) = edit_refusal(OP_CONNECT, b, &e[2], &[]) {
                    return refusal(r);
                }
                let r = b.seam.call(OP_CONNECT, &args);
                if r.is_ok() {
                    b.scope.lock().unwrap_or_else(|e| e.into_inner()).connected(e);
                }
                answered(OP_CONNECT, r)
            },
        ),
        tool(
            OP_SET_VALUE,
            described(
                "Set one setting on a node you have 'configure' access to (every node you placed): text, number or boolean.",
                "Configure a node.\n- Only nodes with 'configure' or 'full' access, and only value settings: a model, a toolset or a permissions object comes from a connection.\n- A text box, number field or checkbox on a node is a setting when list_node_settings says settable=true; a switch on a node that grants authority is the user's.\n- A choice setting takes one of its options[].value tokens; an unknown value is refused, with the allowed options in the result.\n- Read the result: 'value' is what the widget holds after the write, which is not always what you asked for.\n- One call is one undo step for the user.",
            ),
            object(
                &[
                    ("id", string("Id of the node to configure.")),
                    ("port", json!({"type": "string", "minLength": 1, "description": "Setting name, from list_node_settings."})),
                    ("value", json!({"description": "The new value: text, number or boolean, matching the setting's datatype."})),
                ],
                &["id", "port", "value"],
            ),
            Floor::Mutating,
            slot,
            w,
            |_, b, a| {
                let id = util::s(a, "id", "");
                if let Some(r) = edit_refusal(OP_SET_VALUE, b, &id, &[]) {
                    return refusal(r);
                }
                answered(OP_SET_VALUE, b.seam.call(OP_SET_VALUE, &J::Object(a.clone())))
            },
        ),
        tool(
            OP_DISCONNECT,
            described(
                "Remove an edge into a node you have 'connect' access to (every node you placed).",
                "Take a wire out.\n- Only wires into a node with 'connect' access or more.\n- The user is asked to approve before it happens.",
            ),
            edge_schema(),
            Floor::Mutating,
            slot,
            w,
            |_, b, a| {
                let args = J::Object(a.clone());
                let e = edge_of(&args);
                if let Some(r) = edit_refusal(OP_DISCONNECT, b, &e[2], &[&e[0], &e[2]]) {
                    return refusal(r);
                }
                let r = b.seam.call(OP_DISCONNECT, &args);
                if r.is_ok() {
                    b.scope.lock().unwrap_or_else(|e| e.into_inner()).forget_edge(&e);
                }
                answered(OP_DISCONNECT, r)
            },
        ),
        tool(
            OP_REMOVE,
            described(
                "Remove a node you have 'full' access to (every node you placed, unless the user took it back).",
                "Take a node out.\n- Only nodes with 'full' access.\n- Its connections go with it, in the same undo step.\n- The user is asked to approve before it happens.",
            ),
            object(&[("id", string("Id of the node to remove."))], &["id"]),
            Floor::Mutating,
            slot,
            w,
            |_, b, a| {
                let id = util::s(a, "id", "");
                if let Some(r) = edit_refusal(OP_REMOVE, b, &id, &[]) {
                    return refusal(r);
                }
                let r = b.seam.call(OP_REMOVE, &J::Object(a.clone()));
                if r.is_ok() {
                    b.scope.lock().unwrap_or_else(|e| e.into_inner()).forget_node(&id);
                }
                answered(OP_REMOVE, r)
            },
        ),
        tool(
            OP_EVALUATE,
            described(
                "Evaluate the graph -- or the given nodes and what feeds them -- so their outputs are current. Returns the nodes that failed, and any manual nodes an evaluation leaves unrun.",
                "Run what you built.\n- After placing, configuring and connecting, evaluate before reading an output.\n- 'errors' lists nodes that failed, with why.\n- Evaluation does not press manual actions: any manual nodes evaluated are listed under 'manual' with trigger_note and the action to call with press_node_action.\n- Kinds whose effects are destructive or write outside their ports are refused: ask the user before running them, then retry with approved=true, or exclude those nodes.\n- This agent and what feeds it are never evaluated: the graph running you is not yours to re-run.",
            ),
            object(
                &[
                    ("ids", strings("Ids of the nodes to evaluate (with what feeds them); empty evaluates the whole graph.")),
                    ("approved", boolean("Set true only after the user explicitly approves running the nodes listed in a prior needs_approval refusal.", false)),
                ],
                &[],
            ),
            Floor::Mutating,
            slot,
            w,
            |_, b, a| {
                let ids = util::list(a, "ids");
                let edges = graph_of(&b.seam).0;
                if !ids.is_empty() {
                    let t: Vec<&str> = ids.iter().map(String::as_str).collect();
                    if let Some(r) = check_self_modification(OP_EVALUATE, &b.agent_uid, &edges, &t) {
                        return refusal(r);
                    }
                }
                let mut exclude: Vec<String> = protected_nodes(&b.agent_uid, &edges).into_iter().collect();
                exclude.sort();
                let approved = util::b(a, "approved", false);
                answered(
                    OP_EVALUATE,
                    b.seam.call(OP_EVALUATE, &json!({"ids": ids, "exclude": exclude, "approved": approved})),
                )
            },
        ),
        tool(
            OP_PRESS,
            described(
                "Press a node's action button: runs the node's handler (for a manual node, the trigger_actions evaluation leaves unrun).",
                "Run a manual action.\n- Use list_node_settings or describe_kind to find a manual node's trigger_actions; evaluation leaves those actions unrun.\n- 'uid' is the node id and 'action' is the action/button name.\n- Pressing changes the node and is one undo step for the user.\n- The user is asked to approve before it happens.\n- You may not press yourself or any node upstream of you.",
            ),
            object(
                &[
                    ("uid", string("Id of the node whose action to press.")),
                    ("action", json!({"type": "string", "minLength": 1, "description": "Action/button name (see trigger_actions)."})),
                    ("approved", boolean("Set true only after the user explicitly approves pressing a node listed in a prior needs_approval refusal.", false)),
                ],
                &["uid", "action"],
            ),
            Floor::Mutating,
            slot,
            w,
            |_, b, a| {
                let uid = util::s(a, "uid", "");
                if let Some(r) = edit_refusal(OP_PRESS, b, &uid, &[]) {
                    return refusal(r);
                }
                answered(OP_PRESS, b.seam.call(OP_PRESS, &J::Object(a.clone())))
            },
        ),
    ]
}
