// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Silk's weave-node 2.0 service loop (process.md 2.0; OKFGRAPH plan §7.1–§7.4).
//!
//! Its own loop rather than `weave_node::process::serve_service`, for two
//! reasons: that loop calls `std::process::exit` at end of input, and Silk must
//! shut its runtime (pools, ledgers, sidecars) down first; and its detached
//! handler gets no instance number, which a resident Silk kernel needs.
//! [`Service::serve`] returns on `bye` or end of input, and the caller shuts the
//! runtime down.
//!
//! Threads:
//!
//! * a **reader** takes every frame off the input. `control_result`,
//!   `control_event`, `cancel {instance}` and `rpc_cancel` are handled there,
//!   so a control call made from inside a compute is answered while the compute
//!   waits for it; everything else goes to the loop in order;
//! * the **loop** answers `describe`, `compute`, `facts`, `structure`,
//!   `on_action`, `on_finished`, `migrate` and `release` one at a time, as the
//!   host sends them;
//! * each `rpc` runs on a worker thread, so a slow `silk.*` call never holds
//!   up a compute, and replies may arrive in any order;
//! * a detached run forwards from the Silk runtime's own tasks through a
//!   [`FrameTarget`].

use std::io::{BufReader, Read};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value as J};
use silk_nodes::kernel::SilkShape;
use silk_nodes::{ActionOutcome, ComputeOutcome, SilkCx};
use silk_runtime::SilkRuntime;
use weave_node::wire::{self, Outgoing};

use crate::agent_ui::{AgentUi, AgentUiView};
use crate::blobs::BlobStore;
use crate::channel::ControlChannel;
use crate::kinds;
use crate::live::{CoalescingDetachedLive, FrameTarget, InlineFrames, LiveTarget, NullLive, RecordingLive};
use crate::nodes::{state_text, Nodes, SilkNode};
use crate::out::Out;
use crate::rpc::RpcError;

/// The weave-node revision this loop speaks.
pub const REVISION: &str = "weave-node 2.0";

/// The contracts the hello names beside weave-node.
pub const CONTRACTS: &[(&str, &str)] = &[("weave-agent-ui", "1.0-draft"), ("silk-rpc", "1")];

/// Why [`Service::serve`] returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ended {
    /// The host said `bye`.
    Bye,
    /// The input ended (the host closed the pipe or died).
    Eof,
    /// The host stopped reading what we wrote.
    HostGone,
}

enum Incoming {
    Frame(J, Vec<u8>),
    End,
}

struct Inner {
    runtime: Arc<SilkRuntime>,
    nodes: Arc<Nodes>,
    blobs: Arc<BlobStore>,
    out: Out,
    channel: Arc<ControlChannel>,
    agent_ui: Arc<AgentUi>,
    rpc_cancels: Mutex<std::collections::HashMap<u64, Arc<AtomicBool>>>,
    workers: Mutex<Vec<std::thread::JoinHandle<()>>>,
}

/// The plugin's service: one per process.
#[derive(Clone)]
pub struct Service {
    inner: Arc<Inner>,
}

impl Service {
    /// A service over *runtime*, writing to *out*, with *channel* back to the
    /// host (the runtime's weave/craie/brocart clients should already route
    /// through it).
    pub fn new(runtime: Arc<SilkRuntime>, out: Out, channel: Arc<ControlChannel>) -> Self {
        let nodes = Arc::new(Nodes::new());
        let blobs = Arc::new(BlobStore::new());
        let agent_ui = Arc::new(
            AgentUi::new(Arc::clone(&runtime), Arc::clone(&nodes), Arc::clone(&blobs))
                .with_channel(Arc::clone(&channel))
                .with_out(out.clone()),
        );
        Service {
            inner: Arc::new(Inner {
                runtime,
                nodes,
                blobs,
                out,
                channel,
                agent_ui,
                rpc_cancels: Mutex::new(std::collections::HashMap::new()),
                workers: Mutex::new(Vec::new()),
            }),
        }
    }

    /// The runtime.
    pub fn runtime(&self) -> &Arc<SilkRuntime> {
        &self.inner.runtime
    }

    /// The resident nodes.
    pub fn nodes(&self) -> &Arc<Nodes> {
        &self.inner.nodes
    }

    /// The agent-ui methods.
    pub fn agent_ui(&self) -> &Arc<AgentUi> {
        &self.inner.agent_ui
    }

    /// The hello frame.
    pub fn hello() -> J {
        let contracts: serde_json::Map<String, J> =
            CONTRACTS.iter().map(|(name, version)| (name.to_string(), json!(version))).collect();
        json!({
            "op": "hello",
            "revision": REVISION,
            "pid": std::process::id(),
            "crate": "silk-weave-plugin",
            "version": env!("CARGO_PKG_VERSION"),
            "contracts": contracts,
        })
    }

    /// Answer `silk.<method>` (*method* names the namespace; any other is
    /// `METHOD_NOT_FOUND`).
    pub fn rpc(&self, method: &str, params: &J) -> Result<J, RpcError> {
        let Some(name) = method.strip_prefix("silk.") else {
            return Err(RpcError::new(
                RpcError::METHOD_NOT_FOUND,
                format!("{method} is not in the silk namespace"),
            ));
        };
        match self.inner.agent_ui.call(name, params) {
            Some(answer) => answer,
            None => crate::control::call(&self.inner.runtime, name, params),
        }
    }

    /// Say hello and serve *input* until `bye` or its end.
    pub fn serve(&self, input: impl Read + Send + 'static) -> Ended {
        if !self.inner.out.send(&Self::hello(), &[]) {
            return Ended::HostGone;
        }
        let (tx, rx) = mpsc::channel::<Incoming>();
        let reader = self.clone();
        std::thread::Builder::new()
            .name("silk-weave-reader".into())
            .spawn(move || reader.read_loop(input, tx))
            .expect("the reader thread starts");
        let ended = loop {
            let Ok(Incoming::Frame(header, payload)) = rx.recv() else {
                break Ended::Eof;
            };
            match header["op"].as_str().unwrap_or("") {
                "bye" => break Ended::Bye,
                op => {
                    if !self.handle(op, &header, &payload) {
                        break Ended::HostGone;
                    }
                }
            }
        };
        self.inner.channel.close();
        ended
    }

    fn read_loop(&self, input: impl Read, tx: mpsc::Sender<Incoming>) {
        let mut input = BufReader::new(input);
        loop {
            let (header, payload) = match wire::read_frame(&mut input as &mut dyn Read) {
                Ok(Some(frame)) => frame,
                Ok(None) | Err(_) => {
                    let _ = tx.send(Incoming::End);
                    break;
                }
            };
            match header["op"].as_str().unwrap_or("") {
                "control_result" => {
                    if let Some(id) = header["id"].as_u64() {
                        self.inner.channel.deliver(id, header["response"].clone());
                    }
                    continue;
                }
                "control_event" => {
                    self.inner.channel.event(header["event"].clone());
                    continue;
                }
                "cancel" => {
                    // A tagged cancel is a detached run's; an untagged one is
                    // the ordinary compute's, and Silk's in-line computes do
                    // not poll for it.
                    if let Some(instance) = header["instance"].as_u64() {
                        self.cancel_detached(instance);
                    }
                    continue;
                }
                "rpc_cancel" => {
                    if let Some(id) = header["id"].as_u64() {
                        let flag = self
                            .inner
                            .rpc_cancels
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .get(&id)
                            .cloned();
                        if let Some(flag) = flag {
                            flag.store(true, Ordering::Release);
                        }
                    }
                    continue;
                }
                _ => {}
            }
            let bye = header["op"] == "bye";
            if tx.send(Incoming::Frame(header, payload)).is_err() || bye {
                break;
            }
        }
    }

    /// One ordinary request; `false` once the host stopped reading.
    fn handle(&self, op: &str, header: &J, payload: &[u8]) -> bool {
        let out = &self.inner.out;
        match op {
            "describe" => {
                out.send(&json!({"op": "declarations", "declarations": kinds::declarations()}), &[])
            }
            "threads" => true,
            "compute" => match self.compute(header, payload) {
                Ok(Some((frame, payload))) => out.send(&frame, &payload),
                Ok(None) => true,
                Err(message) => out.error(&message),
            },
            "release" => {
                if let Some(instance) = header["instance"].as_u64() {
                    self.release(instance);
                }
                true
            }
            "migrate" => out.send(&json!({"op": "migrated", "state": header["state"]}), &[]),
            "facts" => match self.facts(header, payload) {
                Ok(facts) => out.send(&json!({"op": "facts_result", "facts": facts}), &[]),
                Err(message) => out.error(&message),
            },
            "structure" => match self.structure(header) {
                Ok(structure) => out.send(&json!({"op": "structure_result", "structure": structure}), &[]),
                Err(message) => out.error(&message),
            },
            "on_action" | "on_finished" => match self.hook(op, header) {
                Ok((frame, payload)) => out.send(&frame, &payload),
                Err(message) => out.error(&message),
            },
            "rpc" => {
                self.start_rpc(header);
                true
            }
            other => out.error(&format!("silk-weave-plugin does not answer {other:?}")),
        }
    }

    // ── nodes ────────────────────────────────────────────────────────────

    fn node_for(&self, kind: &str, instance: Option<u64>, params: &J) -> Result<Arc<SilkNode>, String> {
        let entry = kinds::entry(kind).ok_or_else(|| format!("silk has no kind {kind:?}"))?;
        let doc_uid = params.get("$uid").and_then(J::as_str).filter(|s| !s.is_empty()).map(str::to_string);
        let uid = doc_uid
            .clone()
            .unwrap_or_else(|| instance.map_or_else(|| format!("{kind}#once"), |n| n.to_string()));
        let make = || {
            Arc::new(
                SilkNode::new(kind, &uid, instance.unwrap_or(0), (entry.make)())
                    .with_doc_uid(doc_uid.clone()),
            )
        };
        Ok(match instance {
            Some(instance) => self.inner.nodes.get_or_insert(instance, kind, make),
            None => make(),
        })
    }

    fn compute(&self, header: &J, payload: &[u8]) -> Result<Option<(J, Vec<u8>)>, String> {
        let kind = header["kind"].as_str().ok_or("compute without a kind")?;
        let ports = wire::read_values(&header["inputs"], payload)?;
        let params = header["params"].as_object().cloned().unwrap_or_default();
        let instance = header["instance"].as_u64();
        let node = self.node_for(kind, instance, &header["params"])?;
        let inputs = kinds::port_values(&ports, &params);
        let runtime = &self.inner.runtime;
        let out = &self.inner.out;
        let mut slot = node.prepare(header["state"].as_str());
        let mut sink = InlineFrames::new(out.clone());
        let uid = node.uid.clone();

        let detachable = header["can_detach"] == true && instance.is_some();
        let outcome = if detachable {
            let weak = Arc::downgrade(&node);
            let target =
                Arc::new(FrameTarget::new(out.clone(), node.instance).on_finish(Box::new(move |state| {
                    if let Some(node) = weak.upgrade() {
                        match state {
                            Some(state) => node.park_finished_state(state),
                            None => {
                                let mut live = node.live();
                                live.token = None;
                                live.target = None;
                                live.view = None;
                            }
                        }
                    }
                })));
            let view: Arc<dyn LiveTarget> = if kinds::is_agent_kind(kind) {
                Arc::new(AgentUiView::new(
                    target.clone(),
                    &uid,
                    Arc::clone(runtime),
                    Arc::clone(&self.inner.blobs),
                ))
            } else {
                target.clone()
            };
            let live = Arc::new(CoalescingDetachedLive::new(Arc::clone(&view)));
            let mut cx = SilkCx::new(runtime, &uid, &mut sink).with_detached_live(live);
            match slot.kernel.compute_or_detach(&inputs, &mut cx) {
                Ok(ComputeOutcome::Detached { token }) => {
                    {
                        let mut held = node.live();
                        held.token = Some(token);
                        held.target = Some(Arc::clone(&target));
                        held.view = Some(view);
                    }
                    if target.is_finished() {
                        let mut held = node.live();
                        held.token = None;
                        held.target = None;
                        held.view = None;
                    }
                    report_state(out, &mut slot);
                    drop(slot);
                    out.send(&json!({"op": "detached", "instance": node.instance}), &[]);
                    target.open();
                    return Ok(None);
                }
                Ok(ComputeOutcome::Done(outputs)) => {
                    target.discard();
                    Ok(outputs)
                }
                Err(error) => {
                    target.discard();
                    Err(error)
                }
            }
        } else {
            let mut cx = SilkCx::new(runtime, &uid, &mut sink);
            slot.kernel.compute(&inputs, &mut cx)
        };
        report_state(out, &mut slot);
        let outputs = outcome.map_err(|error| error.message)?;
        let mut outgoing = Outgoing::new();
        let values = outgoing.values(&kinds::output_values(&outputs)).inspect_err(|_| outgoing.discard())?;
        Ok(Some((json!({"op": "result", "outputs": values}), outgoing.payload)))
    }

    fn cancel_detached(&self, instance: u64) {
        let Some(node) = self.inner.nodes.get(instance) else { return };
        let service = self.clone();
        std::thread::spawn(move || service.cancel_node(&node));
    }

    fn cancel_node(&self, node: &SilkNode) {
        let (token, target) = {
            let live = node.live();
            (live.token.clone(), live.target.clone())
        };
        if let Some(target) = &target {
            target.mark_cancelled();
        }
        if let Some(token) = token {
            let mut slot = node.kernel();
            let mut sink = NullLive;
            let uid = node.uid.clone();
            let mut cx = SilkCx::new(&self.inner.runtime, &uid, &mut sink);
            slot.kernel.cancel_detached(&token, &mut cx);
        }
    }

    fn release(&self, instance: u64) {
        if let Some(node) = self.inner.nodes.remove(instance) {
            if node.live().token.is_some() {
                let service = self.clone();
                std::thread::spawn(move || service.cancel_node(&node));
            }
        }
    }

    /// Cancel every detached run and drop every node: what `bye` and end of
    /// input mean. Waits up to *bound* for the runs to say `finished`.
    pub fn release_all(&self, bound: Duration) {
        let nodes = self.inner.nodes.clear();
        for node in &nodes {
            self.cancel_node(node);
        }
        let deadline = Instant::now() + bound;
        while Instant::now() < deadline
            && nodes.iter().any(|node| node.live().target.as_ref().is_some_and(|t| !t.is_finished()))
        {
            std::thread::sleep(Duration::from_millis(10));
        }
        let workers = std::mem::take(&mut *self.inner.workers.lock().unwrap_or_else(|e| e.into_inner()));
        for worker in workers {
            if worker.is_finished() {
                let _ = worker.join();
            }
        }
    }

    // ── hooks ────────────────────────────────────────────────────────────

    fn fresh_kernel(
        &self,
        kind: &str,
        state: Option<&str>,
    ) -> Result<Box<dyn silk_nodes::SilkKernel>, String> {
        let mut kernel = kinds::make(kind).ok_or_else(|| format!("silk has no kind {kind:?}"))?;
        if let Some(state) = state.and_then(|text| serde_json::from_str::<J>(text).ok()) {
            kernel.set_state(&state);
        }
        Ok(kernel)
    }

    fn facts(&self, header: &J, payload: &[u8]) -> Result<J, String> {
        let kind = header["kind"].as_str().ok_or("facts without a kind")?;
        let kernel = self.fresh_kernel(kind, header["state"].as_str())?;
        let values = wire::read_values(&header["values"], payload)?;
        let inputs = kinds::port_values(&values, &serde_json::Map::new());
        Ok(kernel.facts(&inputs).unwrap_or_else(|| json!({})))
    }

    fn structure(&self, header: &J) -> Result<J, String> {
        let kind = header["kind"].as_str().ok_or("structure without a kind")?;
        let kernel = self.fresh_kernel(kind, header["state"].as_str())?;
        let shape = match kernel.shape(&header["facts"]) {
            Some(shape) => shape,
            None => {
                let entry = kinds::entry(kind).ok_or_else(|| format!("silk has no kind {kind:?}"))?;
                SilkShape::from_declaration(&entry.declaration())
            }
        };
        Ok(kinds::structure_json(&shape))
    }

    fn hook(&self, op: &str, header: &J) -> Result<(J, Vec<u8>), String> {
        let kind = header["kind"].as_str().ok_or("a hook without a kind")?;
        let node = self.node_for(kind, header["instance"].as_u64(), &header["params"])?;
        let mut slot = node.prepare(header["state"].as_str());
        let mut sink = RecordingLive::default();
        let mut execute = false;
        if op == "on_action" {
            let action = header["action"].as_str().unwrap_or_default().to_string();
            let uid = node.uid.clone();
            let mut cx = SilkCx::new(&self.inner.runtime, &uid, &mut sink);
            execute =
                slot.kernel.on_action(&action, &mut cx).map_err(|e| e.message)? == ActionOutcome::Reevaluate;
        }
        let mut outgoing = Outgoing::new();
        let mut effects = Vec::new();
        for (name, value) in &sink.displays {
            let encoded = outgoing.value(&kinds::from_json(value)).inspect_err(|_| outgoing.discard())?;
            effects.push(json!({"kind": "display", "name": name, "value": encoded}));
        }
        for (port, value) in &sink.pulses {
            let encoded = outgoing.value(&kinds::from_json(value)).inspect_err(|_| outgoing.discard())?;
            effects.push(json!({"kind": "pulse", "port": port, "value": encoded}));
        }
        if execute {
            effects.push(json!({"kind": "execute"}));
        }
        let now = state_text(slot.kernel.as_ref());
        let state = if now != slot.host_state {
            slot.host_state = now.clone();
            now.map(J::String).unwrap_or(J::Null)
        } else {
            J::Null
        };
        Ok((json!({"op": "hook_result", "effects": effects, "state": state}), outgoing.payload))
    }

    // ── rpc ──────────────────────────────────────────────────────────────

    fn start_rpc(&self, header: &J) {
        let Some(id) = header["id"].as_u64() else { return };
        let method = header["method"].as_str().unwrap_or_default().to_string();
        let params = header.get("params").cloned().unwrap_or(J::Null);
        let cancelled = Arc::new(AtomicBool::new(false));
        self.inner.rpc_cancels.lock().unwrap_or_else(|e| e.into_inner()).insert(id, Arc::clone(&cancelled));
        let service = self.clone();
        let worker = std::thread::spawn(move || {
            let answer =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| service.rpc(&method, &params)))
                    .unwrap_or_else(|_| Err(RpcError::internal(format!("{method} panicked"))));
            service.inner.rpc_cancels.lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
            if cancelled.load(Ordering::Acquire) {
                return;
            }
            let frame = match answer {
                Ok(result) => json!({"op": "rpc_result", "id": id, "result": result}),
                Err(error) => json!({"op": "rpc_result", "id": id, "error": error.to_json()}),
            };
            service.inner.out.send(&frame, &[]);
        });
        let mut workers = self.inner.workers.lock().unwrap_or_else(|e| e.into_inner());
        workers.retain(|worker| !worker.is_finished());
        workers.push(worker);
    }
}

/// After a compute: tell the host the state changed, before the result.
fn report_state(out: &Out, slot: &mut crate::nodes::KernelSlot) {
    let now = state_text(slot.kernel.as_ref());
    if now != slot.host_state {
        if let Some(text) = &now {
            out.send(&json!({"op": "set_state", "state": text}), &[]);
        }
        slot.host_state = now;
    }
}
