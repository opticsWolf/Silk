// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The WASM ToolLoader (M-S3 gate): a `weave:fn` component, pinned by a
//! person, runs as tools in the sandbox's directories only, with no
//! environment, no network, a memory cap, a time budget and a force stop.
//! The fixture (`fixtures/fn-guest`) is built for wasm32-wasip2 offline;
//! without that target the tests say so and pass.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value as J};
use silk_core::{Floor, RunControl, Tool, ToolCtx};
use silk_sandbox::{FileGrant, FileGrants, Mode, PinStore, Sandbox};
use silk_tools::wasm::FnLimits;
use silk_tools::ToolLoader;

fn silk() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

/// The fixture, staged under target/fn-guests with its lock and the
/// contract's WIT, and built; `None` without the wasm32-wasip2 target.
fn component() -> Option<PathBuf> {
    static P: OnceLock<Option<PathBuf>> = OnceLock::new();
    P.get_or_init(|| {
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/fn-guest");
        let target = silk().join("target/fn-guests");
        let dst = target.join("fn-crate");
        fs::create_dir_all(dst.join("src")).unwrap();
        fs::create_dir_all(dst.join("wit")).unwrap();
        for f in ["Cargo.toml", "Cargo.lock", "src/lib.rs"] {
            fs::copy(src.join(f), dst.join(f)).unwrap();
        }
        fs::copy(silk().join("contracts/weave-fn/1.0/fn.wit"), dst.join("wit/fn.wit")).unwrap();
        let out = Command::new(env!("CARGO"))
            .args(["build", "--offline", "--release", "--target", "wasm32-wasip2", "--manifest-path"])
            .arg(dst.join("Cargo.toml"))
            .env("CARGO_TARGET_DIR", &target)
            .output()
            .ok()?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr);
            if err.contains("may not be installed") {
                eprintln!("skipped: the wasm32-wasip2 target is not installed");
                return None;
            }
            panic!("cargo build fn-guest:\n{err}");
        }
        Some(target.join("wasm32-wasip2/release/fn_guest.wasm"))
    })
    .clone()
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
    ToolCtx { call_id: "c".into(), run_id: "r".into(), control, signals: Default::default() }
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
    let mut q = ToolLoader::new(r.loader.pins.clone());
    q.quarantine = vec!["fn-guest".into()];
    assert!(q.load("fn-guest", &r.wasm, &sb).err().unwrap().contains("quarantined"));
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
        ["add", "echo", "fail", "spin", "grow", "env", "read", "write", "list", "net", "calls"]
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
