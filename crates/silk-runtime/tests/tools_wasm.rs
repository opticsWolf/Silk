// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The WASM half of the tool catalog (§9.3, §8.5, D3): what a run may call is
//! the component *bound to that run's sandbox*, and only while the pin still
//! covers its bytes.
//!
//! A component's compiled form is the same for every project; its preopens are
//! not. The tests here are the ones that fail if the two are cached together:
//! project B's run must not see project A's directories, and a component whose
//! bytes or approval changed must stop being served, cache or not.

#[path = "../../silk-tools/tests/common/fixture.rs"]
mod fixture;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use silk_core::{Tool, ToolCtx};
use silk_runtime::ToolCatalog;
use silk_sandbox::pins::PinStore;
use silk_sandbox::{FileGrant, FileGrants, Mode, Sandbox};

/// A project directory with `notes/n.txt` and `out/`, holding `note`.
fn project(at: &Path, note: &str) -> PathBuf {
    let root = at.to_path_buf();
    fs::create_dir_all(root.join("notes")).unwrap();
    fs::create_dir_all(root.join("out")).unwrap();
    fs::write(root.join("notes/n.txt"), note).unwrap();
    root
}

/// A sandbox over `root` whose one grant is `root` itself at `mode`.
fn sandbox(root: &Path, mode: Mode) -> Arc<Sandbox> {
    let grants = FileGrants {
        root: String::new(),
        roots: vec![],
        entries: vec![FileGrant::new(root.to_string_lossy(), mode)],
    };
    Arc::new(Sandbox::with_grants(root, &grants).expect("the project is a sandbox root"))
}

fn ctx() -> ToolCtx {
    ToolCtx {
        call_id: "c".into(),
        run_id: "r".into(),
        control: silk_core::RunControl::new("t"),
        signals: Default::default(),
    }
}

/// The fixture, pinned in a store of its own under `at`.
fn pinned(at: &Path) -> Option<(PathBuf, PinStore)> {
    let built = fixture::component()?;
    let wasm = at.join("fn_guest.wasm");
    fs::copy(built, &wasm).unwrap();
    let pins = PinStore::in_dir(&at.join("pins"));
    pins.pin("fn-guest", &wasm, "a person", "test").unwrap().expect("the fixture is there to pin");
    Some((wasm, pins))
}

fn read_tool(tools: &[Arc<dyn Tool>]) -> Arc<dyn Tool> {
    tools.iter().find(|t| t.name() == "read").cloned().expect("the component's `read` is a tool")
}

#[tokio::test(flavor = "multi_thread")]
async fn a_component_is_bound_to_the_sandbox_of_the_run_that_calls_it() {
    let tmp = tempfile::tempdir().unwrap();
    let Some((wasm, pins)) = pinned(tmp.path()) else { return };
    // Two projects, the same layout, different content. A's run may write; B's
    // run may only read.
    let a = project(&tmp.path().join("a"), "a's note");
    let b = project(&tmp.path().join("b"), "b's note");
    let catalog = ToolCatalog::new(pins);

    // A person loads the component while working in A.
    catalog.load("fn-guest", &wasm, &sandbox(&a, Mode::ReadWrite)).expect("a pinned component loads");

    // B's run, in B's sandbox, gets the component: its own directories, at its
    // own mode.
    let tools = catalog.tools(sandbox(&b, Mode::Read));
    let read = read_tool(&tools);
    assert_eq!(
        read.call(serde_json::json!({"path": "/project/notes/n.txt"}).as_object().unwrap().clone(), &ctx())
            .await
            .expect("B's note is readable"),
        "b's note",
        "a run sees only its own project"
    );
    let write = tools.iter().find(|t| t.name() == "write").expect("`write` is a tool").clone();
    assert!(
        write
            .call(
                serde_json::json!({"path": "/project/out/w.txt", "text": "x"})
                    .as_object()
                    .unwrap()
                    .clone(),
                &ctx()
            )
            .await
            .is_err(),
        "B's sandbox is read-only, however A's was granted"
    );
    assert!(!b.join("out/w.txt").exists());

    // And A's run still gets A, at A's mode.
    let a_tools = catalog.tools(sandbox(&a, Mode::ReadWrite));
    let a_read = read_tool(&a_tools);
    assert_eq!(
        a_read
            .call(serde_json::json!({"path": "/project/notes/n.txt"}).as_object().unwrap().clone(), &ctx())
            .await
            .expect("A's note is readable"),
        "a's note"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_component_whose_bytes_changed_is_not_served_from_the_cache() {
    let tmp = tempfile::tempdir().unwrap();
    let Some((wasm, pins)) = pinned(tmp.path()) else { return };
    let a = project(&tmp.path().join("a"), "a's note");
    let catalog = ToolCatalog::new(pins);
    catalog.load("fn-guest", &wasm, &sandbox(&a, Mode::Read)).expect("a pinned component loads");
    assert_eq!(catalog.loaded(), vec!["fn-guest".to_string()]);
    assert!(catalog.tools(sandbox(&a, Mode::Read)).iter().any(|t| t.name() == "read"));

    // The bytes change under the pin: the next load has to read them again and
    // refuse, whatever was compiled before (§8.5, D3).
    let mut bytes = fs::read(&wasm).unwrap();
    bytes.extend_from_slice(b"\0\0");
    fs::write(&wasm, &bytes).unwrap();
    let names: Vec<String> = catalog.tools(sandbox(&a, Mode::Read)).iter().map(|t| t.name().to_string()).collect();
    assert!(
        !names.iter().any(|n| n == "read"),
        "a changed component is not served from the cache: {names:?}"
    );
    assert!(catalog.load("fn-guest", &wasm, &sandbox(&a, Mode::Read)).is_err());
}
