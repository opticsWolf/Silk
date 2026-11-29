// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The load verb (§19, D75–D81): `list_suites`, `load_suite`,
//! `reload_suite` and `request_relaunch`, over Weave's `plugins.*` methods
//! (weave-control 1.1-draft).
//!
//! The Python tools load Python packages; here a suite is a Weave plugin
//! set (a directory with a `weave-plugin.toml`). The order a load goes
//! through:
//!
//! 1. **Is it agent-authored?** Only sets under one of the writable plugin
//!    roots (D76); shipped sets are not the agent's to replace.
//! 2. **The human**, always: `load_suite` and `reload_suite` are
//!    `Floor::Load`, which no policy lowers and no grant covers (D77).
//! 3. **Weave's own checks**: its manifest, contract and capability
//!    checks refuse a set before anything runs, and a failed reload keeps
//!    the old build.
//! 4. **The pin**: after an approved load the set's bytes are pinned in
//!    Silk's PinStore ("approval"), so any later edit asks again.
//!
//! `request_relaunch` queues in Silk ([`RelaunchQueue`]) and returns; the
//! host asks the user at a turn boundary (D79). A Weave that serves
//! `app.request_relaunch` is told as well.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde_json::{json, Value as J};
use silk_core::{Floor, FnTool, Tool};
use silk_sandbox::PinStore;

use crate::graph::GraphSlot;
use crate::util::{self, object, Args};
use crate::weave::WeaveControlClient;

pub const OP_LIST_SUITES: &str = "list_suites";
pub const OP_LOAD_SUITE: &str = "load_suite";
pub const OP_RELOAD_SUITE: &str = "reload_suite";
pub const OP_RELAUNCH: &str = "request_relaunch";

/// The manifest that makes a directory a plugin set.
pub const MANIFEST: &str = "weave-plugin.toml";

/// Relaunch requests waiting for a turn boundary.
#[derive(Clone, Default)]
pub struct RelaunchQueue(Arc<Mutex<Vec<String>>>);

impl RelaunchQueue {
    pub fn push(&self, reason: &str) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).push(reason.into());
    }
    /// The pending reasons, emptying the queue (the host asks once).
    pub fn take(&self) -> Vec<String> {
        std::mem::take(&mut *self.0.lock().unwrap_or_else(|e| e.into_inner()))
    }
    pub fn pending(&self) -> Vec<String> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

/// What the suite tools may touch.
#[derive(Clone)]
pub struct SuiteEnv {
    /// Where agent-authored sets live; the only sets these tools load.
    pub roots: Vec<PathBuf>,
    pub pins: PinStore,
    pub relaunch: RelaunchQueue,
}

fn canon(p: &Path) -> PathBuf {
    let c = p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
    // `\\?\D:\…` and `D:\…` name the same place; compare without the prefix.
    PathBuf::from(c.to_string_lossy().trim_start_matches(r"\\?\").to_string())
}

impl SuiteEnv {
    pub fn new(roots: Vec<PathBuf>, pins: PinStore) -> Self {
        SuiteEnv { roots, pins, relaunch: RelaunchQueue::default() }
    }

    fn root_text(&self) -> String {
        let r: Vec<String> = self.roots.iter().map(|r| r.display().to_string()).collect();
        if r.is_empty() {
            "(no plugin root is configured)".into()
        } else {
            r.join(", ")
        }
    }

    /// Whether *dir* is under a writable root.
    pub fn writable(&self, dir: &Path) -> bool {
        let d = canon(dir);
        self.roots.iter().any(|r| d.starts_with(canon(r)))
    }

    /// The set directories on disk under the writable roots, by name.
    pub fn on_disk(&self) -> Vec<(String, PathBuf)> {
        let mut out = vec![];
        for root in &self.roots {
            let Ok(entries) = std::fs::read_dir(root) else { continue };
            for e in entries.flatten() {
                let p = e.path();
                let name = e.file_name().to_string_lossy().into_owned();
                if p.is_dir() && !name.starts_with(['.', '_']) && p.join(MANIFEST).is_file() {
                    out.push((name, p));
                }
            }
        }
        out.sort();
        out
    }

    /// The writable set *name*, or why not (Python `check_suite`).
    fn find(&self, name: &str, loaded: &[J]) -> Result<PathBuf, String> {
        let clean = name.trim();
        if clean.is_empty() {
            return Err("Name the suite to load.".into());
        }
        if let Some((_, p)) = self.on_disk().into_iter().find(|(n, _)| n == clean) {
            return Ok(p);
        }
        let shipped =
            loaded.iter().find(|s| s["id"].as_str() == Some(clean) || s["short_id"].as_str() == Some(clean));
        if let Some(s) = shipped {
            return Err(format!(
                "'{clean}' is a shipped suite ({}), not agent-authored code. Silk loads only what is under {}: the code that is running this agent is not material the agent replaces.",
                s["dir"].as_str().unwrap_or_default(),
                self.root_text()
            ));
        }
        Err(format!(
            "No suite called '{clean}'. Agent-authored suites live in {} as a plugin set directory ({clean}/{MANIFEST}); write one there and it becomes loadable.",
            self.root_text()
        ))
    }
}

/// Python's `SuiteResult`.
fn result(ok: bool, op: &str, result: J, message: &str) -> Result<String, String> {
    util::out(json!({"ok": ok, "op": op, "result": result, "message": message}))
}

fn refused(op: &str, text: &str, subject: &str) -> Result<String, String> {
    result(false, op, json!({"subject": subject}), text)
}

fn no_weave(op: &str) -> Result<String, String> {
    refused(
        op,
        "This run has no way to reach Weave, and loading code touches its registry and its graph. Nothing was loaded.",
        "",
    )
}

fn loaded_sets(c: &WeaveControlClient) -> Result<(Vec<J>, J), String> {
    let l = c.call_blocking("plugins.list", json!({})).map_err(|e| e.to_string())?;
    Ok((l["sets"].as_array().cloned().unwrap_or_default(), l))
}

fn list(env: &SuiteEnv, c: &WeaveControlClient) -> Result<String, String> {
    let (sets, all) = match loaded_sets(c) {
        Ok(x) => x,
        Err(e) => return refused(OP_LIST_SUITES, &e, ""),
    };
    let mut rows: Vec<J> = vec![];
    let mut seen: Vec<PathBuf> = vec![];
    for s in &sets {
        let dir = PathBuf::from(s["dir"].as_str().unwrap_or_default());
        let writable = env.writable(&dir);
        let name = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let pin = if writable { env.pins.status(&name, Some(&dir), &[]).as_str() } else { "shipped" };
        seen.push(canon(&dir));
        rows.push(json!({
            "name": name, "id": s["id"], "loaded": true, "writable": writable, "dir": dir,
            "kinds": s["kinds"], "components": s["components"], "unreviewed": s["unreviewed"],
            "pin": pin, "quarantined": false,
        }));
    }
    for (name, dir) in env.on_disk() {
        if seen.contains(&canon(&dir)) {
            continue;
        }
        let refusal = all["refused"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|r| r["dir"].as_str().map(|d| canon(Path::new(d)) == canon(&dir)).unwrap_or(false));
        rows.push(json!({
            "name": name, "loaded": false, "writable": true, "dir": dir,
            "pin": env.pins.status(&name, Some(&dir), &[]).as_str(),
            "quarantined": refusal.is_some(),
            "note": refusal.map(|r| r["findings"].clone()).unwrap_or(J::Null),
        }));
    }
    let writable: Vec<J> = rows.iter().filter(|r| r["writable"] == true).map(|r| r["name"].clone()).collect();
    result(true, OP_LIST_SUITES, json!({"suites": rows, "plugin_roots": env.roots, "writable": writable}), "")
}

fn load(env: &SuiteEnv, c: &WeaveControlClient, op: &str, name: &str) -> Result<String, String> {
    let (sets, _) = match loaded_sets(c) {
        Ok(x) => x,
        Err(e) => return refused(op, &e, name),
    };
    let dir = match env.find(name, &sets) {
        Ok(d) => d,
        Err(why) => return refused(op, &why, name),
    };
    let here =
        sets.iter().find(|s| s["dir"].as_str().map(|d| canon(Path::new(d)) == canon(&dir)).unwrap_or(false));
    let answer = match (op, here) {
        (OP_RELOAD_SUITE, Some(s)) => {
            let id = s["id"].as_str().unwrap_or_default();
            let mut reports = vec![];
            for comp in s["components"].as_array().into_iter().flatten() {
                let cid = comp["id"].as_str().unwrap_or_default();
                match c.call_blocking("plugins.reload", json!({"set": id, "component": cid})) {
                    Ok(r) => reports.extend(r["reports"].as_array().cloned().unwrap_or_default()),
                    Err(e) => return refused(op, &e.to_string(), name),
                }
            }
            json!({"reports": reports})
        }
        (OP_LOAD_SUITE, Some(_)) => {
            return refused(op, &format!("'{name}' is already loaded; use reload_suite instead."), name);
        }
        _ => match c.call_blocking("plugins.load", json!({"roots": [dir.to_string_lossy()]})) {
            Ok(r) => r,
            Err(e) => return refused(op, &e.to_string(), name),
        },
    };
    let failed = failure(&answer);
    let mut value = answer;
    value["path"] = json!(dir);
    if let Some(why) = failed {
        return result(false, op, value, &why);
    }
    let pinned = env.pins.pin(name, &dir, "approval", &format!("approved for {op}")).ok().flatten().is_some();
    value["pinned"] = json!(pinned);
    result(true, op, value, "")
}

/// Why a `plugins.load` / `plugins.reload` answer is a failure, if it is.
fn failure(answer: &J) -> Option<String> {
    let why = |line: &J| -> String {
        line["findings"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|f| f["severity"].as_str().is_none_or(|s| s.eq_ignore_ascii_case("error")))
            .map(|f| f["message"].as_str().map(String::from).unwrap_or_else(|| f.to_string()))
            .collect::<Vec<_>>()
            .join(" ")
    };
    for s in answer["sets"].as_array().into_iter().flatten() {
        if s["outcome"] == "refused" {
            return Some(format!("Weave refused the set. {}", why(s)).trim().to_string());
        }
    }
    for r in answer["reports"].as_array().into_iter().flatten() {
        if r["outcome"] == "refused" {
            return Some(
                format!("The reload was refused and the old build keeps running. {}", why(r))
                    .trim()
                    .to_string(),
            );
        }
    }
    if answer["sets"].as_array().is_some_and(|s| s.is_empty()) && answer.get("reports").is_none() {
        return Some("Weave found no plugin set to load there.".into());
    }
    None
}

fn suite_name() -> J {
    json!({"type": "string", "minLength": 1, "description": "Suite name, as list_suites reports it."})
}

/// The four suite tools, reaching Weave through *slot*'s binding.
pub fn suite_tools(env: SuiteEnv, slot: &GraphSlot) -> Vec<Arc<dyn Tool>> {
    type Body = fn(&SuiteEnv, &WeaveControlClient, &Args) -> Result<String, String>;
    let mk = |name: &'static str, desc: &str, schema: J, floor: Floor, body: Body| -> Arc<dyn Tool> {
        let (env, slot) = (env.clone(), slot.clone());
        FnTool::new(name, desc, schema, move |a: Args, _ctx| {
            let (env, slot) = (env.clone(), slot.clone());
            async move {
                let Some(b) = slot.get() else { return no_weave(name) };
                let client = b.seam.client.clone();
                tokio::task::spawn_blocking(move || body(&env, &client, &a))
                    .await
                    .map_err(|e| e.to_string())?
            }
        })
        .floor(floor)
        .sequential()
        .arc()
    };
    vec![
        mk(
            OP_LIST_SUITES,
            "List the node suites Weave can see: which are loaded, which you may load, and which were refused.\n\nLook before you load.\n- writable=true means the suite is under your plugin root and you may load it; shipped suites are not yours to replace.\n- pin says whether the bytes are still the ones a human approved: 'ok', 'changed' (any edit means the next load asks again) or 'unpinned'.\n- quarantined=true means Weave refused it; the note is why. Fix it before loading again.",
            object(&[], &[]),
            Floor::ReadOnly,
            |env, c, _| list(env, c),
        ),
        mk(
            OP_LOAD_SUITE,
            "Load a suite you wrote under the plugin root and register its node kinds in the running session.\n\nLoad code you wrote. This always asks the user, every time -- loading runs the code with the authority its manifest asks for.\n- The suite must be a plugin set directory under the plugin root with a weave-plugin.toml.\n- Check and conform it first (node_dev_prove): Weave refuses a set whose manifest or contract does not hold.\n- If it is already loaded, use reload_suite instead.",
            object(&[("name", suite_name())], &["name"]),
            Floor::Load,
            |env, c, a| load(env, c, OP_LOAD_SUITE, &util::s(a, "name", "")),
        ),
        mk(
            OP_RELOAD_SUITE,
            "Rebuild a suite you have edited and swap every node of it onto the new build, keeping values and connections.\n\nReload after editing. Same approval as load_suite, every time.\n- Failure is not partial: if the new build is refused the session keeps running the old one.\n- Changing a node's state shape needs its state_api bumped and a migration, or the reload is refused.",
            object(&[("name", suite_name())], &["name"]),
            Floor::Load,
            |env, c, a| load(env, c, OP_RELOAD_SUITE, &util::s(a, "name", "")),
        ),
        mk(
            OP_RELAUNCH,
            "Ask for Weave to be restarted, for a change no reload can absorb. Queues the request and returns immediately.\n\nAsk, do not expect. The run finishes normally and the user is asked at a turn boundary; you never see the other side of a restart.\n- Anything that must survive it has to be in the plan or the history ledger BEFORE you ask.\n- 'Continue after the restart' is a task with a claim, not a promise the runtime keeps.",
            object(
                &[(
                    "reason",
                    json!({"type": "string", "minLength": 1, "description": "Why Weave needs restarting. The user reads this before deciding."}),
                )],
                &["reason"],
            ),
            // Only queues: the user decides at the turn boundary.
            Floor::ReadOnly,
            |env, c, a| {
                let reason = util::s(a, "reason", "");
                env.relaunch.push(&reason);
                let mut value = json!({"queued": env.relaunch.pending().len(), "reason": reason});
                if c.has("app.request_relaunch") {
                    value["weave"] = c
                        .call_blocking("app.request_relaunch", json!({"reason": reason}))
                        .unwrap_or_else(|e| json!({"error": e.to_string()}));
                }
                result(true, OP_RELAUNCH, value, "Queued. The user is asked once this run reaches a turn boundary.")
            },
        ),
    ]
}
