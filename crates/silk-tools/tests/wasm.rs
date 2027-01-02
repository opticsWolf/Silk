// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The WASM ToolLoader (M-S3 gate): a `weave:fn` component, pinned by a
//! person, runs as tools in the sandbox's directories only, with no
//! environment, no network, a memory cap, a time budget and a force stop.
//! The fixture (`fixtures/fn-guest`) is built for wasm32-wasip2 offline;
//! without that target the tests say so and pass.
//!
//! The outcomes a host owes a component are the contract's, not this
//! loader's: `weave:fn@1.0`'s `conformance.json` names them, Weave's
//! `WasmFunctionNode` runs its half, and every `"silk"` scenario runs here
//! against the same fixture.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value as J};
use silk_core::{Floor, RunControl, Tool, ToolCtx};
use silk_sandbox::{FileGrant, FileGrants, Mode, PinStore, Sandbox};
use silk_tools::wasm::FnLimits;
use silk_tools::ToolLoader;

#[path = "common/fixture.rs"]
mod fixture;

/// The fixture, staged and built for wasm32-wasip2; `None` without the target.
fn component() -> Option<PathBuf> {
    fixture::component()
}

struct Rig {
    _tmp: tempfile::TempDir,
    root: PathBuf,
    loader: ToolLoader,
    wasm: PathBuf,
}

/// A project root (notes/, out/, secret/) and a loader with the fixture
/// copied in and pinned.
fn rig(limits: FnLimits) -> Option<Rig> {
    let built = component()?;
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("project");
    for d in ["notes", "out", "secret"] {
        fs::create_dir_all(root.join(d)).unwrap();
    }
    fs::write(root.join("notes/n.txt"), "a note").unwrap();
    fs::write(root.join("secret/key.txt"), "the key").unwrap();
    let wasm = tmp.path().join("fn_guest.wasm");
    fs::copy(built, &wasm).unwrap();
    let mut loader = ToolLoader::new(PinStore::in_dir(&tmp.path().join("pins")));
    loader.limits = limits;
    loader.approve("fn-guest", &wasm, "a person", "test").unwrap();
    Some(Rig { _tmp: tmp, root, loader, wasm })
}

fn grants(r: &Rig, entries: &[(&str, Mode)]) -> Sandbox {
    let entries =
        entries.iter().map(|(p, m)| FileGrant::new(r.root.join(p).to_string_lossy(), *m)).collect::<Vec<_>>();
    Sandbox::with_grants(&r.root, &FileGrants { root: String::new(), roots: vec![], entries }).unwrap()
}

fn ctx(control: RunControl) -> ToolCtx {
    ToolCtx {
        call_id: "c".into(),
        run_id: "r".into(),
        control,
        signals: Default::default(),
        decisions: Default::default(),
    }
}

fn args(v: J) -> Map<String, J> {
    v.as_object().cloned().unwrap()
}

#[test]
fn an_unpinned_or_changed_component_is_refused() {
    let Some(r) = rig(FnLimits::default()) else { return };
    let sb = grants(&r, &[("", Mode::Read)]);
    let e = r.loader.load("other", &r.wasm, &sb).err().unwrap();
    assert!(e.contains("not approved"), "{e}");
    let mut bytes = fs::read(&r.wasm).unwrap();
    bytes.extend_from_slice(b"\0\0");
    fs::write(&r.wasm, &bytes).unwrap();
    let e = r.loader.load("fn-guest", &r.wasm, &sb).err().unwrap();
    assert!(e.contains("not to these bytes"), "{e}");
    let q = ToolLoader::new(r.loader.pins.clone());
    q.quarantine(["fn-guest"]);
    assert!(q.load("fn-guest", &r.wasm, &sb).err().unwrap().contains("quarantined"));
}

#[test]
fn a_compiled_component_is_bound_to_each_sandbox_it_is_loaded_for() {
    let Some(r) = rig(FnLimits::default()) else { return };
    // Two projects: the same component, different directories and modes.
    let other = r._tmp.path().join("other");
    fs::create_dir_all(other.join("notes")).unwrap();
    fs::write(other.join("notes/n.txt"), "another note").unwrap();
    let mine = grants(&r, &[("", Mode::ReadWrite)]);
    let theirs = Sandbox::with_grants(
        &other,
        &FileGrants {
            root: String::new(),
            roots: vec![],
            entries: vec![FileGrant::new(other.to_string_lossy(), Mode::Read)],
        },
    )
    .unwrap();

    let a = r.loader.load("fn-guest", &r.wasm, &mine).unwrap();
    let b = r.loader.load("fn-guest", &r.wasm, &theirs).unwrap();
    assert_eq!(a.preopens().len(), 1);
    assert_eq!(b.preopens().len(), 1);
    assert_eq!(a.preopens()[0].guest, "/project");
    assert_eq!(b.preopens()[0].guest, "/project");
    assert_ne!(a.preopens()[0].host, b.preopens()[0].host, "each binding has its own root");
    assert_eq!(a.preopens()[0].mode, Mode::ReadWrite);
    assert_eq!(b.preopens()[0].mode, Mode::Read, "B's grant, not A's");
    assert_eq!(
        a.call("read", r#"{"path":"/project/notes/n.txt"}"#, None).unwrap(),
        "a note",
        "A's binding reads A"
    );
    assert_eq!(
        b.call("read", r#"{"path":"/project/notes/n.txt"}"#, None).unwrap(),
        "another note",
        "a call reads the sandbox it was bound to"
    );
    // One compile served both bindings, keyed by the bytes rather than by the
    // caller: the entry is (name, digest).
    let compiled = r.loader.compiled();
    assert_eq!(compiled.len(), 1, "{compiled:?}");
    assert_eq!(compiled[0].0, "fn-guest");
    assert_eq!(compiled[0].1, a.digest());
}

#[test]
fn a_quarantined_component_stops_loading_though_it_was_compiled() {
    let Some(r) = rig(FnLimits::default()) else { return };
    let sb = grants(&r, &[("", Mode::Read)]);
    assert!(r.loader.load("fn-guest", &r.wasm, &sb).is_ok());
    assert_eq!(r.loader.compiled().len(), 1, "it is compiled and cached");
    r.loader.quarantine(["fn-guest"]);
    let e = r.loader.load("fn-guest", &r.wasm, &sb).err().unwrap();
    assert!(e.contains("quarantined"), "a cache hit is not an approval: {e}");
    assert_eq!(r.loader.quarantined(), vec!["fn-guest".to_string()]);
    r.loader.quarantine(Vec::<String>::new());
    assert!(r.loader.load("fn-guest", &r.wasm, &sb).is_ok(), "and it comes back");
}

#[test]
fn re_pinned_bytes_are_compiled_again() {
    let Some(r) = rig(FnLimits::default()) else { return };
    let sb = grants(&r, &[("", Mode::Read)]);
    let original = fs::read(&r.wasm).unwrap();
    let first = r.loader.load("fn-guest", &r.wasm, &sb).unwrap();
    // A person re-pins the file after it changed. What it changed to is not a
    // component at all — which is the point: the loader has to try *these*
    // bytes, not hand back what it compiled earlier under the same name.
    let mut bytes = original.clone();
    bytes.extend_from_slice(b"\0\0");
    fs::write(&r.wasm, &bytes).unwrap();
    assert!(r.loader.load("fn-guest", &r.wasm, &sb).is_err(), "the old pin no longer covers it");
    r.loader.approve("fn-guest", &r.wasm, "a person", "re-pinned").unwrap();
    let e = r.loader.load("fn-guest", &r.wasm, &sb).unwrap_err();
    assert!(e.contains("not a weave-fn") || e.contains("failed to parse"), "{e}");
    assert_eq!(r.loader.compiled().len(), 1, "a failed compile is not cached either");

    // The person puts the approved bytes back: the one compile is reused,
    // because the key is (name, digest) and this digest was compiled already.
    fs::write(&r.wasm, &original).unwrap();
    r.loader.approve("fn-guest", &r.wasm, "a person", "restored").unwrap();
    let second = r.loader.load("fn-guest", &r.wasm, &sb).unwrap();
    assert_eq!(first.digest(), second.digest());
    assert_eq!(r.loader.compiled(), vec![("fn-guest".to_string(), first.digest().to_string())]);
}

#[tokio::test]
async fn a_pinned_component_runs_as_tools() {
    let Some(r) = rig(FnLimits::default()) else { return };
    let sb = grants(&r, &[("", Mode::Read)]);
    let c = r.loader.load("fn-guest", &r.wasm, &sb).unwrap();
    let tools = c.tools();
    let names: Vec<&str> = tools.iter().map(|t| t.name()).collect();
    assert_eq!(
        names,
        ["add", "echo", "fail", "spin", "grow", "env", "read", "write", "list", "net", "calls", "panic"]
    );
    let add = &tools[0];
    assert_eq!(add.floor(), Floor::ReadOnly, "no side effects, read-only preopens");
    assert_eq!(add.parameters()["required"], json!(["a", "b"]));
    assert_eq!(tools[7].floor(), Floor::Mutating, "declares side effects");
    let out = add.call(args(json!({"a": 40, "b": 2})), &ctx(RunControl::new("t"))).await.unwrap();
    assert_eq!(out, r#"{"sum":42.0}"#);
    assert_eq!(tools[2].call(Map::new(), &ctx(RunControl::new("t"))).await.unwrap_err(), "nope");
    for _ in 0..3 {
        assert_eq!(c.call("calls", "{}", None).unwrap(), "1", "a fresh instance per call");
    }
}

#[test]
fn a_call_sees_its_grant_and_nothing_else() {
    let Some(r) = rig(FnLimits::default()) else { return };
    let sb = grants(&r, &[("", Mode::Read), ("out", Mode::ReadWrite), ("secret", Mode::Blocked)]);
    let c = r.loader.load("fn-guest", &r.wasm, &sb).unwrap();
    let mut guest: Vec<&str> = c.preopens().iter().map(|p| p.guest.as_str()).collect();
    guest.sort();
    assert_eq!(guest, ["/project/notes", "/project/out"], "the root is split around the blocked directory");

    assert_eq!(c.call("read", r#"{"path":"/project/notes/n.txt"}"#, None).unwrap(), "a note");
    for p in [
        "/project/secret/key.txt",
        "/project/notes/../secret/key.txt",
        "/project/notes/../../project/secret/key.txt",
    ] {
        let e = c.call("read", &json!({"path": p}).to_string(), None);
        assert!(e.is_err(), "{p}: {e:?}");
    }
    let listed = c.call("list", r#"{"path":"/project/notes"}"#, None).unwrap();
    assert_eq!(listed, r#"["n.txt"]"#);
    assert!(
        c.call("list", r#"{"path":"/"}"#, None).is_err()
            || !c.call("list", r#"{"path":"/"}"#, None).unwrap().contains("secret")
    );

    assert!(c.call("write", r#"{"path":"/project/notes/w.txt","text":"x"}"#, None).is_err(), "read-only");
    assert!(!r.root.join("notes/w.txt").exists());
    c.call("write", r#"{"path":"/project/out/w.txt","text":"made"}"#, None).unwrap();
    assert_eq!(fs::read_to_string(r.root.join("out/w.txt")).unwrap(), "made");
    assert!(c.call("write", r#"{"path":"/project/out/../../escape.txt","text":"x"}"#, None).is_err());

    let tools = c.tools();
    assert_eq!(tools[0].floor(), Floor::Mutating, "a writable preopen makes every function mutating");
}

#[test]
fn no_environment_and_no_network() {
    let Some(r) = rig(FnLimits::default()) else { return };
    std::env::set_var("SILK_WASM_TEST_SECRET", "x");
    let c = r.loader.load("fn-guest", &r.wasm, &grants(&r, &[("", Mode::Read)])).unwrap();
    assert_eq!(c.call("env", "{}", None).unwrap(), r#"{"vars":0}"#);
    let e = c.call("net", "{}", None).unwrap_err();
    assert!(e.starts_with("no network"), "{e}");
}

#[test]
fn memory_and_time_are_capped() {
    let Some(r) = rig(FnLimits { time: Duration::from_millis(300), memory: 64 << 20 }) else { return };
    let c = r.loader.load("fn-guest", &r.wasm, &grants(&r, &[("", Mode::Read)])).unwrap();
    assert_eq!(c.call("grow", "{}", None).unwrap_err(), "memory budget exceeded");
    let t = Instant::now();
    assert_eq!(c.call("spin", "{}", None).unwrap_err(), "time budget exceeded");
    assert!(t.elapsed() < Duration::from_secs(5), "{:?}", t.elapsed());
    assert_eq!(c.call("echo", r#"{"k":1}"#, None).unwrap(), r#"{"k":1}"#, "usable after a trap");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_force_stop_ends_a_running_call() {
    let Some(r) = rig(FnLimits::default()) else { return };
    let c = r.loader.load("fn-guest", &r.wasm, &grants(&r, &[("", Mode::Read)])).unwrap();
    let spin: Arc<dyn Tool> = c.tools().into_iter().find(|t| t.name() == "spin").unwrap();
    let control = RunControl::new("t");
    let stopper = control.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(150)).await;
        stopper.request_stop(true);
    });
    let t = Instant::now();
    assert_eq!(spin.call(Map::new(), &ctx(control)).await.unwrap_err(), "cancelled");
    assert!(t.elapsed() < Duration::from_secs(5), "{:?}", t.elapsed());
}

// --- the shared conformance spec ---------------------------------------------

/// Where Weave's contract files are: `WEAVE_CONTRACTS` if it is set, else a
/// checkout next door; `None` when neither is there.
///
/// Silk vendors the contract's WIT but not `conformance.json`, because the
/// spec is a host's obligation rather than a component's, and copying it would
/// let a stale copy pass. A CI run that cannot find Weave fails here instead of
/// skipping, for the same reason `silk-wire`'s contract test does.
fn weave_contracts() -> Option<PathBuf> {
    let next_door =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../Weave/crates/weave-contracts/contracts");
    let configured = std::env::var_os("WEAVE_CONTRACTS").map(PathBuf::from);
    let weave = configured.clone().unwrap_or(next_door);
    if weave.is_dir() {
        return Some(weave);
    }
    if let Some(set) = configured {
        panic!(
            "WEAVE_CONTRACTS={} does not exist: point it at Weave's \
             crates/weave-contracts/contracts",
            set.display()
        );
    }
    if std::env::var_os("CI").is_some() && std::env::var("SILK_OFFLINE").as_deref() != Ok("1") {
        panic!(
            "no Weave checkout at {}: CI runs the shared weave:fn@1.0 conformance spec, so \
             set WEAVE_CONTRACTS to Weave's crates/weave-contracts/contracts (or SILK_OFFLINE=1 \
             to skip it on purpose)",
            weave.display()
        );
    }
    None
}

/// `weave:fn@1.0`'s conformance spec, or `None` when no Weave checkout says
/// what it is.
fn conformance() -> Option<J> {
    let Some(dir) = weave_contracts() else {
        eprintln!(
            "no Weave checkout to read the weave:fn@1.0 conformance spec from; skipped \
             (set WEAVE_CONTRACTS to a Weave crates/weave-contracts/contracts)"
        );
        return None;
    };
    let path = dir.join("weave-fn/1.0/conformance.json");
    let text = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) => {
            eprintln!("no conformance spec at {}: {e}; skipped", path.display());
            return None;
        }
    };
    Some(serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display())))
}

/// The budgets a scenario runs under.
fn limits_of(scenario: &J) -> FnLimits {
    let limits = &scenario["limits"];
    FnLimits {
        time: Duration::from_millis(limits["time_ms"].as_u64().expect("time_ms")),
        memory: limits["memory_bytes"].as_u64().expect("memory_bytes") as usize,
    }
}

/// This host's half of the shared spec: every scenario whose `hosts` names
/// `"silk"` runs against `fn-guest` and answers with the outcome and the string
/// the contract names. A budget that stops the guest must stop it in seconds,
/// so no scenario can pass by finishing on its own.
#[test]
fn the_shared_conformance_spec_holds_for_this_host() {
    let Some(spec) = conformance() else { return };
    assert_eq!(spec["contract"].as_str(), Some(silk_tools::wasm::CONTRACT));
    let scenarios = spec["scenarios"].as_array().expect("scenarios");
    let mut ran: Vec<&str> = Vec::new();
    for scenario in scenarios {
        let name = scenario["name"].as_str().expect("a scenario name");
        let hosts: Vec<&str> = scenario["hosts"]
            .as_array()
            .unwrap_or_else(|| panic!("{name}: no hosts"))
            .iter()
            .map(|h| h.as_str().expect("a host"))
            .collect();
        assert!(hosts.iter().all(|h| ["weave", "silk"].contains(h)), "{name}: {hosts:?}");
        if !hosts.contains(&"silk") {
            continue;
        }
        ran.push(name);
        let Some(r) = rig(limits_of(scenario)) else { return };
        let c = r.loader.load("fn-guest", &r.wasm, &grants(&r, &[("", Mode::Read)])).unwrap();
        let function = scenario["function"].as_str().expect("a function");
        let args = scenario["args"].as_str().unwrap_or("{}");
        let cancel = scenario["cancel_after_ms"].as_u64().map(|ms| {
            let flag = Arc::new(AtomicBool::new(false));
            let raised = flag.clone();
            let stopper = std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(ms));
                raised.store(true, Ordering::Relaxed);
            });
            (flag, stopper)
        });
        let t = Instant::now();
        let answer = c.call(function, args, cancel.as_ref().map(|(flag, _)| Arc::clone(flag)));
        let elapsed = t.elapsed();
        if let Some((_, stopper)) = cancel {
            stopper.join().unwrap();
        }
        let expect = &scenario["expect"];
        let outcome = expect["outcome"].as_str().expect("an outcome");
        match outcome {
            "ok" => {
                let output = answer.unwrap_or_else(|e| panic!("{name} failed: {e}"));
                assert_eq!(output, expect["output"].as_str().expect("output"), "{name}");
            }
            "cancelled" | "time_budget" | "memory_budget" | "trap" => {
                let why = match answer {
                    Ok(output) => panic!("{name} answered {output} instead of failing"),
                    Err(why) => why,
                };
                match expect["error"].as_str() {
                    Some(exact) => assert_eq!(why, exact, "{name}"),
                    None => {
                        let prefix = expect["error_prefix"].as_str().expect("error, or error_prefix");
                        assert!(why.starts_with(prefix), "{name}: {why}");
                    }
                }
                assert!(elapsed < Duration::from_secs(5), "{name} took {elapsed:?}");
            }
            other => panic!("{name}: {other:?} is not an outcome a host may answer"),
        }
    }
    assert_eq!(ran, ["ok", "cancelled", "time_budget", "memory_budget", "trap"]);
}
