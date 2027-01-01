// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The wire vocabulary is Python Silk's, and its values round-trip.

use std::collections::BTreeSet;
use std::path::PathBuf;

use serde_json::{json, Map};
use silk_wire::{
    AgentMessage, Envelope, EventType, Outcome, RunId, ToolCall, ToolResult, WireEvent, PORT_TYPES,
};

/// Python Silk's sources, next to this workspace until the Phase 6 cutover.
fn python(file: &str) -> Option<String> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").join(file);
    // A Windows checkout may have CRLF line ends.
    std::fs::read_to_string(&path).ok().map(|s| s.replace("\r\n", "\n"))
}

/// The quoted values of `NAME = "value"` lines inside Python's `EventType`.
fn python_event_types(src: &str) -> Vec<String> {
    let body = src.split("class EventType(Enum):").nth(1).expect("EventType");
    let body = body.split("\n\n\n").next().unwrap();
    body.lines()
        .filter_map(|l| {
            let l = l.trim();
            let (name, value) = l.split_once(" = ")?;
            if !name.chars().all(|c| c.is_ascii_uppercase() || c == '_') {
                return None;
            }
            Some(value.trim_matches('"').to_string())
        })
        .collect()
}

#[test]
fn the_event_types_are_pythons_in_order() {
    let Some(src) = python("functions/stream_events.py") else {
        eprintln!("no Python Silk next door; skipped");
        return;
    };
    let py = python_event_types(&src);
    let rust: Vec<&str> = EventType::ALL.iter().map(|t| t.as_str()).collect();
    assert_eq!(py.len(), 22, "{py:?}");
    assert_eq!(rust[..22], py.iter().map(String::as_str).collect::<Vec<_>>()[..]);
    assert_eq!(&rust[22..], ["prefix.changed", "cost.update", "hook.note"]);
}

#[test]
fn every_type_string_parses_back() {
    let mut seen = BTreeSet::new();
    for t in EventType::ALL {
        assert_eq!(EventType::parse(t.as_str()), Some(t));
        assert!(seen.insert(t.as_str()), "{} twice", t.as_str());
    }
    assert_eq!(EventType::parse("custom.thing"), None);
}

#[test]
fn the_port_types_are_pythons_with_their_colours() {
    let names: Vec<&str> = PORT_TYPES.iter().map(|p| p.name).collect();
    let unique: BTreeSet<&str> = names.iter().copied().collect();
    assert_eq!(unique.len(), 23);
    // The types Python has no colour for: three plain `dict` wires, and the one
    // v7 port that splits a chat handle off from an embedder's.
    let uncoloured: Vec<&str> = PORT_TYPES.iter().filter(|p| p.color.is_none()).map(|p| p.name).collect();
    assert_eq!(uncoloured, ["events", "gen_params", "pool_info", "embedder_model"]);
    let Some(src) = python("nodes/silk_ports.py") else { return };
    // Each register(name="x", ..., color_index=N, ...) block, in file order.
    let mut py = Vec::new();
    for block in src.split("PortRegistry.register(").skip(1) {
        let name = block.split("name=\"").nth(1).and_then(|s| s.split('"').next()).unwrap();
        let color: u16 = block
            .split("color_index=")
            .nth(1)
            .and_then(|s| s.split(',').next())
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        py.push((name.to_string(), color));
    }
    let rust: Vec<(String, u16)> =
        PORT_TYPES.iter().filter_map(|p| Some((p.name.to_string(), p.color?))).collect();
    assert_eq!(rust, py);
    // Python's 19 plus Silk's own four: the split is not a Python type.
    assert!(!py.iter().any(|(name, _)| name == "embedder_model"));
    assert_eq!(py.len(), 19, "Python registers 19 custom port types");
}

#[test]
fn a_wire_event_is_flat_with_the_envelope_last() {
    let mut body = Map::new();
    body.insert("tool_name".into(), json!("read_file"));
    body.insert("result".into(), json!("secret text"));
    body.insert("call_id".into(), json!("c1"));
    // An event must not be able to overwrite its run's identity.
    body.insert("run_id".into(), json!("forged"));
    let ev = WireEvent::new(
        EventType::ToolResult,
        12.5,
        body,
        Envelope {
            run_id: RunId::new("r1"),
            seq: 4,
            agent: "Planner".into(),
            agent_id: "n7".into(),
            worker: None,
        },
    );
    let j = ev.to_json();
    let keys: Vec<&str> = j.as_object().unwrap().keys().map(String::as_str).collect();
    assert_eq!(keys, ["type", "ts", "tool_name", "call_id", "chars", "run_id", "seq", "agent", "agent_id"]);
    assert_eq!(j["type"], "tool.result");
    assert_eq!(j["chars"], 11, "the size stays, the content goes");
    assert_eq!(j["run_id"], "r1");
    let back: WireEvent = serde_json::from_value(j).unwrap();
    assert_eq!(back.envelope.seq, 4);
    assert_eq!(back.event_type(), Some(EventType::ToolResult));
}

#[test]
fn a_python_wire_line_parses_and_an_unknown_type_passes_through() {
    let line = json!({"type": "run.start", "ts": 1.0, "model": "qwen3", "system_prompt_chars": 40,
                      "run_id": "r", "seq": 0, "agent": "A", "agent_id": "u", "worker": "w1"});
    let ev: WireEvent = serde_json::from_value(line.clone()).unwrap();
    assert_eq!(ev.envelope.worker.as_deref(), Some("w1"));
    assert_eq!(serde_json::to_value(&ev).unwrap(), line);
    let other: WireEvent = serde_json::from_value(json!({"type": "custom.thing", "x": 1})).unwrap();
    assert_eq!(other.event_type(), None);
    assert_eq!(other.body["x"], 1);
    assert!(serde_json::from_value::<WireEvent>(json!({"ts": 1.0})).is_err());
}

#[test]
fn a_delta_keeps_its_text_and_drops_the_running_total() {
    let mut body = Map::new();
    body.insert("delta".into(), json!("héllo"));
    body.insert("cumulative_text".into(), json!("all so far"));
    let j = WireEvent::new(EventType::Delta, 0.0, body, Envelope::default()).to_json();
    assert_eq!(j["delta"], "héllo");
    assert_eq!(j["chars"], 5);
    assert!(j.get("cumulative_text").is_none());
}

#[test]
fn outcomes_use_pythons_strings() {
    let all = [Outcome::Completed, Outcome::Stopped, Outcome::UsageLimited, Outcome::Error];
    let strings: Vec<String> =
        all.iter().map(|o| serde_json::to_value(o).unwrap().as_str().unwrap().to_string()).collect();
    assert_eq!(strings, ["completed", "stopped", "usage_limited", "error"]);
}

#[test]
fn an_agent_message_reads_pythons_to_dict_and_partial_dicts() {
    let py = json!({"id": "m1", "correlation_id": "m1", "parent_id": null, "sender": "planner",
                    "recipient": "*", "kind": "task", "content": "do it", "artifacts": {}, "ts": 2.0});
    let msg: AgentMessage = serde_json::from_value(py.clone()).unwrap();
    assert_eq!(serde_json::to_value(&msg).unwrap(), py);
    assert_eq!(msg.label(), "<Msg task from planner>");
    let partial: AgentMessage =
        serde_json::from_value(json!({"content": "hi", "recipient": "", "kind": null})).unwrap();
    assert_eq!((partial.recipient.as_str(), partial.kind.as_str()), ("*", "task"));
    assert!(serde_json::from_value::<AgentMessage>(json!({"sender": "x"})).is_err(), "content is required");
    let reply = msg.reply("m2", "done", "coder");
    assert_eq!(
        (reply.correlation_id.as_str(), reply.parent_id.as_deref(), reply.recipient.as_str()),
        ("m1", Some("m1"), "planner")
    );
}

#[test]
fn a_failed_tool_result_carries_its_message() {
    let call = ToolCall { call_id: "c".into(), tool_name: "write_file".into(), tool_args: Map::new() };
    let r = ToolResult::failed(&call, "no write grant on /etc; add it in File Permissions");
    assert!(r.error);
    assert_eq!(r.error_message.as_deref(), Some(r.result.as_str()));
    assert_eq!(ToolResult::ok(&call, "x").call_id, "c");
}
