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
use silk_nodes::{ActionOutcome, ComputeOutcome, DetachedOutcome, PortValues, SilkCx};
use silk_runtime::SilkRuntime;
use weave_node::wire::{self, Outgoing};

use crate::agent_ui::{AgentUi, AgentUiView};
use crate::blobs::BlobStore;
use crate::channel::ControlChannel;
use crate::kinds;
use crate::live::{
    CoalescingDetachedLive, FrameTarget, InlineFrames, LiveTarget, NullLive, RecordingLive, TargetSink,
};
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

/// Maximum concurrent background worker threads for RPCs, cancels and releases.
pub const MAX_RPC_WORKERS: usize = 16;

type WorkerJob = Box<dyn FnOnce() + Send + 'static>;

struct WorkerPool {
    max: usize,
    sender: Mutex<Option<mpsc::Sender<WorkerJob>>>,
    receiver: Arc<Mutex<mpsc::Receiver<WorkerJob>>>,
    done_tx: mpsc::Sender<()>,
    done_rx: Mutex<mpsc::Receiver<()>>,
    handles: Mutex<Vec<std::thread::JoinHandle<()>>>,
}

impl WorkerPool {
    fn new(max: usize) -> Self {
        let (tx, rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        WorkerPool {
            max: max.max(1),
            sender: Mutex::new(Some(tx)),
            receiver: Arc::new(Mutex::new(rx)),
            done_tx,
            done_rx: Mutex::new(done_rx),
            handles: Mutex::new(Vec::new()),
        }
    }

    fn spawn(&self, job: WorkerJob) -> bool {
        let tx = {
            let sender = self.sender.lock().unwrap_or_else(|e| e.into_inner());
            let Some(tx) = sender.as_ref() else { return false };
            tx.clone()
        };
        if tx.send(job).is_err() {
            return false;
        }
        let mut handles = self.handles.lock().unwrap_or_else(|e| e.into_inner());
        if handles.len() < self.max {
            let receiver = Arc::clone(&self.receiver);
            let done = self.done_tx.clone();
            let index = handles.len();
            if let Ok(handle) =
                std::thread::Builder::new().name(format!("silk-weave-worker-{index}")).spawn(move || {
                    loop {
                        let job = {
                            let guard = receiver.lock().unwrap_or_else(|e| e.into_inner());
                            guard.recv()
                        };
                        let Ok(job) = job else { break };
                        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
                    }
                    let _ = done.send(());
                })
            {
                handles.push(handle);
            }
        }
        true
    }

    fn shutdown(&self, deadline: Instant) {
        // Closing the sender wakes every idle worker to exit.
        let _ = self.sender.lock().unwrap_or_else(|e| e.into_inner()).take();
        let expected = self.handles.lock().unwrap_or_else(|e| e.into_inner()).len();
        let mut exited = 0usize;
        let done_rx = self.done_rx.lock().unwrap_or_else(|e| e.into_inner());
        while exited < expected {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            if done_rx.recv_timeout(deadline - now).is_ok() {
                exited += 1;
            } else {
                break;
            }
        }
        drop(done_rx);
        let handles = std::mem::take(&mut *self.handles.lock().unwrap_or_else(|e| e.into_inner()));
        for handle in handles {
            if exited >= expected || handle.is_finished() {
                let _ = handle.join();
            }
        }
    }
}

struct Inner {
    runtime: Arc<SilkRuntime>,
    nodes: Arc<Nodes>,
    blobs: Arc<BlobStore>,
    out: Out,
    channel: Arc<ControlChannel>,
    agent_ui: Arc<AgentUi>,
    rpc_cancels: Mutex<std::collections::HashMap<u64, Arc<AtomicBool>>>,
    workers: WorkerPool,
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
        // One path for approvals and questions: every change to the decision
        // registry refreshes the decisions display and waiting progress of the
        // nodes that show it, even when no Decisions panel is open.
        let weak_ui = Arc::downgrade(&agent_ui);
        let mut changes = runtime.decisions.subscribe();
        runtime.handle().spawn(async move {
            loop {
                let Some(ui) = weak_ui.upgrade() else { break };
                ui.sync_decisions();
                drop(ui);
                if changes.changed().await.is_err() {
                    break;
                }
            }
        });
        Service {
            inner: Arc::new(Inner {
                runtime,
                nodes,
                blobs,
                out,
                channel,
                agent_ui,
                rpc_cancels: Mutex::new(std::collections::HashMap::new()),
                workers: WorkerPool::new(MAX_RPC_WORKERS),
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
                "rpc" => {
                    // Not behind the computes: a Human Gate's compute waits
                    // for a person, whose answer is such a call.
                    self.start_rpc(&header);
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
            if bye {
                // Close immediately so any compute waiting on control_result
                // wakes right away instead of blocking for ControlChannel::TIMEOUT.
                self.inner.channel.close();
            }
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
        let title = params.get("$title").and_then(J::as_str).map(str::to_string);
        let make = || {
            Arc::new(
                SilkNode::new(kind, &uid, instance.unwrap_or(0), (entry.make)())
                    .with_doc_uid(doc_uid.clone()),
            )
        };
        let node = match instance {
            Some(instance) => self.inner.nodes.get_or_insert(instance, kind, make),
            None => make(),
        };
        node.set_title(title);
        Ok(node)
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
        if kinds::is_agent_kind(kind) {
            self.inner.agent_ui.apply_first_options(&uid, slot.kernel.as_mut());
            // What a person wrote before this node ever ran is what it runs with.
            if let Some(prompt) = self.inner.agent_ui.first_prompt(&uid) {
                let mut cx = SilkCx::new(runtime, &uid, &mut sink).with_title(node.title());
                slot.kernel
                    .on_pulse(silk_nodes::kinds::agent::RUN_PORT, &prompt, &mut cx)
                    .map_err(|error| error.message)?;
            }
        }

        let detachable = header["can_detach"] == true && instance.is_some();
        if detachable && kinds::is_slow_kind(kind) {
            drop(slot);
            self.compute_beside(node, inputs)?;
            return Ok(None);
        }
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
                                live.coalescer = None;
                                live.view = None;
                            }
                        }
                    }
                })));
            let view: Arc<dyn LiveTarget> = if kinds::has_agent_view(kind) {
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
            let live_dyn: Arc<dyn silk_nodes::DetachedLive> = live.clone();
            let mut cx =
                SilkCx::new(runtime, &uid, &mut sink).with_detached_live(live_dyn).with_title(node.title());
            match slot.kernel.compute_or_detach(&inputs, &mut cx) {
                Ok(ComputeOutcome::Detached { token }) => {
                    {
                        let mut held = node.live();
                        held.token = Some(token);
                        held.target = Some(Arc::clone(&target));
                        held.coalescer = Some(Arc::clone(&live));
                        held.view = Some(view);
                    }
                    if target.is_finished() {
                        let mut held = node.live();
                        held.token = None;
                        held.target = None;
                        held.coalescer = None;
                        held.view = None;
                    }
                    report_state(out, &mut slot);
                    drop(slot);
                    out.send(&json!({"op": "detached", "instance": node.instance}), &[]);
                    target.open();
                    // A decision may already be open if the run got that far
                    // before its live slots landed.
                    self.inner.agent_ui.sync_decisions();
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
            let mut cx = SilkCx::new(runtime, &uid, &mut sink).with_title(node.title());
            slot.kernel.compute(&inputs, &mut cx)
        };
        report_state(out, &mut slot);
        let outputs = outcome.map_err(|error| error.message)?;
        let mut outgoing = Outgoing::new();
        let values = outgoing.values(&kinds::output_values(&outputs)).inspect_err(|_| outgoing.discard())?;
        Ok(Some((json!({"op": "result", "outputs": values}), outgoing.payload)))
    }

    /// Compute a slow kind on a thread of its own and report it as a detached
    /// run, so the line stays free while it waits.
    fn compute_beside(&self, node: Arc<SilkNode>, inputs: PortValues) -> Result<(), String> {
        let ended = Arc::downgrade(&node);
        let target = Arc::new(FrameTarget::new(self.inner.out.clone(), node.instance).on_finish(Box::new(
            move |state| {
                if let Some(node) = ended.upgrade() {
                    let mut live = node.live();
                    live.token = None;
                    live.target = None;
                    live.stop = None;
                    live.finished_state = state;
                }
            },
        )));
        let stop = Arc::new(AtomicBool::new(false));
        {
            let mut live = node.live();
            live.token = Some("compute".to_string());
            live.target = Some(Arc::clone(&target));
            live.stop = Some(Arc::clone(&stop));
        }
        let instance = node.instance;
        let runtime = Arc::clone(&self.inner.runtime);
        let run = Arc::clone(&target);
        let worker = Arc::clone(&node);
        let started = std::thread::Builder::new().name(format!("silk-{}", node.kind)).spawn(move || {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut slot = worker.kernel();
                let mut sink = TargetSink(run.clone());
                let mut cx =
                    SilkCx::new(&runtime, &worker.uid, &mut sink).with_stop(stop).with_title(worker.title());
                let outputs = slot.kernel.compute(&inputs, &mut cx);
                let now = state_text(slot.kernel.as_ref());
                // Only a run that ends well reports its state.
                let changed = outputs.is_ok() && now != slot.host_state;
                let state = changed.then(|| slot.kernel.get_state());
                if changed {
                    slot.host_state = now;
                }
                // The kernel is free again before the host hears of the end.
                drop(slot);
                match outputs {
                    Ok(outputs) => {
                        DetachedOutcome::Complete { outputs, pulses: Vec::new(), displays: Vec::new(), state }
                    }
                    Err(error) => DetachedOutcome::failed(&error),
                }
            }))
            .unwrap_or_else(|_| DetachedOutcome::Failed { message: format!("{} panicked", worker.kind) });
            run.finish(outcome);
        });
        if let Err(error) = started {
            target.discard();
            let mut live = node.live();
            live.token = None;
            live.target = None;
            live.stop = None;
            return Err(format!("{} could not start: {error}", node.kind));
        }
        self.inner.out.send(&json!({"op": "detached", "instance": instance}), &[]);
        target.open();
        Ok(())
    }

    fn cancel_detached(&self, instance: u64) {
        let Some(node) = self.inner.nodes.get(instance) else { return };
        let service = self.clone();
        self.inner.workers.spawn(Box::new(move || service.cancel_node(&node)));
    }

    fn cancel_node(&self, node: &SilkNode) {
        let (token, target, stop) = {
            let live = node.live();
            (live.token.clone(), live.target.clone(), live.stop.clone())
        };
        if let Some(target) = &target {
            target.mark_cancelled();
        }
        if let Some(stop) = stop {
            stop.store(true, Ordering::Release);
            return;
        }
        if let Some(token) = token {
            let mut slot = node.kernel();
            let mut sink = NullLive;
            let uid = node.uid.clone();
            let mut cx = SilkCx::new(&self.inner.runtime, &uid, &mut sink).with_title(node.title());
            slot.kernel.cancel_detached(&token, &mut cx);
        }
    }

    fn release(&self, instance: u64) {
        if let Some(node) = self.inner.nodes.remove(instance) {
            if node.live().token.is_some() {
                let service = self.clone();
                self.inner.workers.spawn(Box::new(move || service.cancel_node(&node)));
            }
        }
    }

    /// Cancel every detached run, drop every node, and drain the worker pool
    /// within *bound*: what `bye` and end of input mean.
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
        self.inner.workers.shutdown(deadline);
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
        // A kernel reports its whole shape; the host adds what it gets to the
        // declaration, so only what the declaration does not have goes out.
        let Some(mut shape) = kernel.shape(&header["facts"]) else { return Ok(json!({})) };
        let entry = kinds::entry(kind).ok_or_else(|| format!("silk has no kind {kind:?}"))?;
        let declared = SilkShape::from_declaration(&entry.declaration());
        shape.inputs.retain(|port| !declared.input_names().contains(&port.name.as_str()));
        shape.outputs.retain(|port| !declared.output_names().contains(&port.name.as_str()));
        shape.controls.retain(|control| !declared.controls.contains(control));
        Ok(kinds::structure_json(&shape))
    }

    /// Handle `on_action` and `on_finished` hook frames (weave-node 2.0).
    ///
    /// `SilkKernel` has no `on_finished` hook and `SilkKernel::on_action`
    /// takes no `cached` port snapshot, so `on_finished` returns empty effects
    /// (reporting any state diff) and `header["cached"]` is intentionally ignored.
    fn hook(&self, op: &str, header: &J) -> Result<(J, Vec<u8>), String> {
        let kind = header["kind"].as_str().ok_or("a hook without a kind")?;
        let node = self.node_for(kind, header["instance"].as_u64(), &header["params"])?;
        let host = header["state"].as_str();
        let mut slot = if kinds::is_slow_kind(kind) {
            node.try_prepare(host).ok_or("this node is still working; stop it first")?
        } else {
            node.prepare(host)
        };
        let mut sink = RecordingLive::default();
        let mut execute = false;
        if op == "on_action" {
            let action = header["action"].as_str().unwrap_or_default().to_string();
            let uid = node.uid.clone();
            let mut cx = SilkCx::new(&self.inner.runtime, &uid, &mut sink).with_title(node.title());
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
        let accepted = self.inner.workers.spawn(Box::new(move || {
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
        }));
        if !accepted {
            self.inner.rpc_cancels.lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
            let frame = json!({
                "op": "rpc_result",
                "id": id,
                "error": RpcError::internal("plugin service is shutting down").to_json(),
            });
            self.inner.out.send(&frame, &[]);
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn worker_pool_bounds_threads_and_joins_on_shutdown() {
        let pool = WorkerPool::new(4);
        let ran = Arc::new(AtomicUsize::new(0));
        for _ in 0..20 {
            let ran = Arc::clone(&ran);
            assert!(pool.spawn(Box::new(move || {
                std::thread::sleep(Duration::from_millis(5));
                ran.fetch_add(1, Ordering::SeqCst);
            })));
        }
        assert!(pool.handles.lock().unwrap().len() <= 4);
        pool.shutdown(Instant::now() + Duration::from_secs(2));
        assert_eq!(ran.load(Ordering::SeqCst), 20);
        assert!(pool.handles.lock().unwrap().is_empty());
        assert!(!pool.spawn(Box::new(|| {})), "refuses jobs after shutdown");
    }

    #[test]
    fn a_host_title_is_read_and_sanitised_but_old_hosts_fall_back() {
        let tmp = tempfile::tempdir().unwrap();
        let runtime = SilkRuntime::builder().root(tmp.path()).build().unwrap();
        let out = Out::new(Box::new(std::io::sink()));
        let channel = ControlChannel::new(out.clone());
        let service = Service::new(runtime.clone(), out, channel);
        let titled = json!({"$uid": "doc-1", "$title": "  Research\n\tteam  "});
        let node = service.node_for("silk.agent", Some(1), &titled).expect("the node");
        assert_eq!(node.title().as_deref(), Some("Research team"));
        assert_eq!(node.uid, "doc-1");
        // A cleared title is gone, not a stale label.
        let cleared = json!({"$uid": "doc-1"});
        let node = service.node_for("silk.agent", Some(1), &cleared).expect("the node");
        assert_eq!(node.title(), None, "an old host or a cleared title has no label");
        let _ = runtime.shutdown_blocking();
    }

    #[test]
    fn bye_in_read_loop_wakes_blocked_control_call_immediately() {
        let tmp = tempfile::tempdir().unwrap();
        let runtime = SilkRuntime::builder().root(tmp.path()).build().unwrap();
        let out = Out::new(Box::new(std::io::sink()));
        let channel = ControlChannel::with_timeout(out.clone(), Duration::from_secs(30));
        let service = Service::new(runtime.clone(), out, Arc::clone(&channel));

        let waiting = Arc::clone(&channel);
        let caller = std::thread::spawn(move || {
            let started = Instant::now();
            let err = waiting.call("graph.describe", json!({})).unwrap_err();
            (started.elapsed(), err)
        });
        while channel.in_flight() == 0 {
            std::thread::sleep(Duration::from_millis(2));
        }

        let mut buf = Vec::new();
        wire::write_frame(&mut buf, &json!({"op": "bye"}), &[]).unwrap();
        let (tx, _rx) = mpsc::channel();
        service.read_loop(std::io::Cursor::new(buf), tx);

        let (elapsed, err) = caller.join().unwrap();
        assert!(elapsed < Duration::from_secs(2), "control call should wake immediately on bye: {elapsed:?}");
        assert!(err.message.contains("closed"), "{err}");
        let _ = runtime.shutdown_blocking();
    }
}
