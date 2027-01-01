// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The hooks a ToolBox or a Role can tick, and the chain a run gets from them
//! (Python's `hook_catalog.py`).
//!
//! A hook is listed in the two declarations once it runs here; a saved graph
//! may name one that does not run yet, which is skipped. What the watchers
//! have to say goes on the run's events as `hook.note`, which the Hook Monitor
//! shows; the model never sees it.
//!
//! A run has the hooks of its toolset and of its role:
//!
//! * the two guards, `redact_secrets` and `tool_budget`, run once for each
//!   place that ticks them, so a role can tighten what a ToolBox set and never
//!   loosen it;
//! * the watchers run once, with the role's settings over the ToolBox's.
//!
//! The defaults of every setting are the ones in the ToolBox declaration: one
//! source for the dialog and for the run.

use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use regex::Regex;
use serde_json::{Map, Value};
use silk_core::{Hook, HookChain, HookCtx, HookEvent, HookFlow};

use super::{parse_declaration, toolbox};

/// The hooks that run, in the order a run asks them: the mask first, so that
/// no later hook sees what it hides.
pub const READY: [&str; 5] = [REDACT, BUDGET, LOG, TIMING, USAGE];

const REDACT: &str = "redact_secrets";
const BUDGET: &str = "tool_budget";
const LOG: &str = "log_tool_calls";
const TIMING: &str = "timing";
const USAGE: &str = "usage_meter";

/// A mask shorter than this may be ordinary text, so finding it in a call
/// proves nothing.
const MASK_MIN: usize = 6;

/// Whether *name* is a hook that runs.
pub fn is_ready(name: &str) -> bool {
    READY.contains(&name)
}

/// Each hook's settings as the ToolBox declares them, at their defaults.
static DEFAULTS: LazyLock<BTreeMap<String, Map<String, Value>>> = LazyLock::new(|| {
    let declaration = parse_declaration(toolbox::DECLARATION);
    let list = |value: &Value, key: &str| value[key].as_array().cloned().unwrap_or_default();
    list(&declaration, "controls")
        .iter()
        .filter(|control| control["name"] == "hooks_config")
        .flat_map(|control| list(control, "options"))
        .filter_map(|option| {
            let settings = list(&option, "settings")
                .iter()
                .filter_map(|row| Some((row["name"].as_str()?.to_string(), row["default"].clone())))
                .collect();
            Some((option["value"].as_str()?.to_string(), settings))
        })
        .collect()
});

/// One hook's settings: what a person set, over the declared defaults.
struct Settings(Map<String, Value>);

impl Settings {
    fn of(name: &str, configs: &[&Map<String, Value>]) -> Self {
        let mut all = DEFAULTS.get(name).cloned().unwrap_or_default();
        for config in configs {
            if let Some(set) = config.get(name).and_then(Value::as_object) {
                all.extend(set.iter().filter(|(_, v)| !v.is_null()).map(|(k, v)| (k.clone(), v.clone())));
            }
        }
        Settings(all)
    }

    fn number(&self, key: &str) -> f64 {
        self.0.get(key).and_then(Value::as_f64).unwrap_or(0.0).max(0.0)
    }

    fn count(&self, key: &str) -> u64 {
        self.number(key) as u64
    }

    fn text(&self, key: &str) -> String {
        self.0.get(key).and_then(Value::as_str).unwrap_or_default().to_string()
    }

    fn list(&self, key: &str) -> Vec<String> {
        toolbox::strings(self.0.get(key))
    }
}

/// The hooks of one run, each with a fresh state.
pub fn chain(toolset: Option<&Value>, role: Option<&Value>) -> HookChain {
    let boxed = toolset
        .map(toolbox::recipe_of)
        .unwrap_or_default()
        .into_iter()
        .find(|entry| entry["source"] == "hooks")
        .map(|entry| toolbox::Hooks::read(Some(&entry)))
        .unwrap_or_default();
    let role = toolbox::Hooks::read(role.and_then(|role| role.get("hooks")));
    let places = [&boxed, &role];

    let mut chain = HookChain::new();
    for name in READY {
        let ticked: Vec<&Map<String, Value>> = places
            .iter()
            .filter(|hooks| hooks.names.iter().any(|ticked| ticked == name))
            .map(|hooks| &hooks.configs)
            .collect();
        if ticked.is_empty() {
            continue;
        }
        if name == REDACT || name == BUDGET {
            for configs in ticked {
                let settings = Settings::of(name, &[configs]);
                if name == REDACT {
                    chain.add(Arc::new(Redact::new(&settings)));
                } else {
                    chain.add(Arc::new(Budget::new(&settings)));
                }
            }
            continue;
        }
        let settings = Settings::of(name, &ticked);
        let hook: Arc<dyn Hook> = match name {
            LOG => Arc::new(Log { preview: settings.count("preview") as usize, open: Mutex::default() }),
            TIMING => Arc::new(Timing { slow_s: settings.number("longer_than"), open: Mutex::default() }),
            _ => Arc::new(Usage::default()),
        };
        match settings.list("only_tools") {
            only if only.is_empty() => chain.add(hook),
            only => chain.add_bound(hook, only),
        };
    }
    chain
}

/// A hook that panicked is skipped, and its state stays usable.
fn lock<T>(state: &Mutex<T>) -> MutexGuard<'_, T> {
    state.lock().unwrap_or_else(PoisonError::into_inner)
}

fn seconds(elapsed: f64) -> String {
    if elapsed < 60.0 {
        format!("{elapsed:.1} s")
    } else {
        format!("{} min {:02} s", elapsed as u64 / 60, elapsed as u64 % 60)
    }
}

/// `redact_secrets`: what looks like a key is replaced before the model, the
/// conversation and the later hooks see a tool's answer or its error.
struct Redact {
    patterns: Vec<Regex>,
    broken: Vec<String>,
    mask: String,
}

impl Redact {
    fn new(settings: &Settings) -> Self {
        let mut patterns = Vec::new();
        let mut broken = Vec::new();
        for pattern in settings.list("patterns") {
            match Regex::new(&pattern) {
                Ok(regex) => patterns.push(regex),
                Err(_) => broken.push(pattern),
            }
        }
        Redact { patterns, broken, mask: settings.text("replacement") }
    }

    /// *text* with every match masked, and how many there were. A pattern with
    /// a group masks the group: the name of a key stays readable.
    fn apply(&self, text: &str) -> (String, usize) {
        let mut text = text.to_string();
        let mut found = 0;
        for pattern in &self.patterns {
            let mut out = String::with_capacity(text.len());
            let mut done = 0;
            for captures in pattern.captures_iter(&text) {
                let Some(hit) = captures.get(1).or_else(|| captures.get(0)) else { continue };
                // An empty match hides nothing; a masked one is already hidden.
                if hit.is_empty() || hit.as_str() == self.mask {
                    continue;
                }
                out.push_str(&text[done..hit.start()]);
                out.push_str(&self.mask);
                done = hit.end();
                found += 1;
            }
            out.push_str(&text[done..]);
            text = out;
        }
        (text, found)
    }
}

/// Whether any text in *value* holds *needle*.
fn mentions(value: &Value, needle: &str) -> bool {
    match value {
        Value::String(text) => text.contains(needle),
        Value::Array(items) => items.iter().any(|item| mentions(item, needle)),
        Value::Object(map) => map.values().any(|item| mentions(item, needle)),
        _ => false,
    }
}

impl Hook for Redact {
    fn id(&self) -> &str {
        REDACT
    }

    fn events(&self) -> &[HookEvent] {
        &[
            HookEvent::BeforeRun,
            HookEvent::BeforeToolExecute,
            HookEvent::AfterToolExecute,
            HookEvent::OnToolExecuteError,
        ]
    }

    fn on(&self, ctx: &mut HookCtx) -> HookFlow {
        let key = match ctx.event {
            HookEvent::BeforeRun => {
                for pattern in &self.broken {
                    ctx.note(format!("this pattern is not a valid expression and was skipped: {pattern}"));
                }
                return HookFlow::Continue;
            }
            // The model copies what it read. Writing the mask back would put it
            // where the real key was.
            HookEvent::BeforeToolExecute => {
                let copied = self.mask.chars().count() >= MASK_MIN
                    && ctx.data.get("args").is_some_and(|args| mentions(args, &self.mask));
                return if copied {
                    HookFlow::Deny(format!(
                        "the arguments contain '{}', which stands for a secret you were not shown. Using it \
                         would destroy the real value. Leave that part of the text out of the call.",
                        self.mask
                    ))
                } else {
                    HookFlow::Continue
                };
            }
            HookEvent::AfterToolExecute => "result",
            _ => "error",
        };
        let (text, found) = self.apply(ctx.text(key).unwrap_or_default());
        if found == 0 {
            return HookFlow::Continue;
        }
        let tool = ctx.tool_name().unwrap_or("?").to_string();
        ctx.note(format!("hid {found} secret(s) in the answer of {tool}"));
        HookFlow::Replace(Value::String(text))
    }
}

/// `tool_budget`: refuse the calls past a number.
struct Budget {
    most: u64,
    most_per_tool: u64,
    used: Mutex<BTreeMap<String, u64>>,
}

impl Budget {
    fn new(settings: &Settings) -> Self {
        Budget {
            most: settings.count("max_calls").max(1),
            most_per_tool: settings.count("max_calls_per_tool"),
            used: Mutex::default(),
        }
    }
}

impl Hook for Budget {
    fn id(&self) -> &str {
        BUDGET
    }

    fn events(&self) -> &[HookEvent] {
        &[HookEvent::BeforeRun, HookEvent::BeforeToolExecute]
    }

    fn on(&self, ctx: &mut HookCtx) -> HookFlow {
        let mut used = lock(&self.used);
        if ctx.event == HookEvent::BeforeRun {
            used.clear();
            return HookFlow::Continue;
        }
        let tool = ctx.tool_name().unwrap_or("?").to_string();
        let total: u64 = used.values().sum();
        let of_tool = used.get(&tool).copied().unwrap_or(0);
        let full = if total >= self.most {
            format!("all {} tool calls of this run are used", self.most)
        } else if self.most_per_tool > 0 && of_tool >= self.most_per_tool {
            format!("all {} calls of {tool} in this run are used", self.most_per_tool)
        } else {
            *used.entry(tool).or_default() += 1;
            return HookFlow::Continue;
        };
        ctx.note(full.clone());
        HookFlow::Deny(format!("{full}. Finish the task with the information already gathered."))
    }
}

/// `log_tool_calls`: one line for each call, when it ended.
struct Log {
    /// How much of a result the line shows, in characters.
    preview: usize,
    /// The argument names of the calls under way, by call.
    open: Mutex<BTreeMap<String, String>>,
}

/// The start of *text* on one line.
fn preview(text: &str, most: usize) -> String {
    let mut line: String = text.split_whitespace().flat_map(|word| [word, " "]).collect();
    line.pop();
    if line.chars().count() > most {
        line = line.chars().take(most).collect();
        line.push('…');
    }
    line
}

impl Hook for Log {
    fn id(&self) -> &str {
        LOG
    }

    fn events(&self) -> &[HookEvent] {
        &[
            HookEvent::BeforeToolExecute,
            HookEvent::AfterToolExecute,
            HookEvent::OnToolExecuteError,
            HookEvent::OnToolValidateError,
            HookEvent::ToolDenied,
        ]
    }

    fn on(&self, ctx: &mut HookCtx) -> HookFlow {
        let call = ctx.call_id().unwrap_or_default().to_string();
        if ctx.event == HookEvent::BeforeToolExecute {
            // The names only: a value may be a whole file, or a secret.
            let names = ctx.data.get("args").and_then(Value::as_object);
            let names = names.map(|args| args.keys().cloned().collect::<Vec<_>>().join(", "));
            lock(&self.open).insert(call, names.unwrap_or_default());
            return HookFlow::Continue;
        }
        let names = lock(&self.open).remove(&call).unwrap_or_default();
        let (mark, key) = match ctx.event {
            HookEvent::AfterToolExecute => ("←", "result"),
            HookEvent::ToolDenied => ("✗ refused:", "reason"),
            _ => ("⚠ failed:", "error"),
        };
        let said = preview(ctx.text(key).unwrap_or_default(), self.preview);
        let tool = ctx.tool_name().unwrap_or("?").to_string();
        ctx.note(format!("{tool}({names}) {mark} {said}").trim_end().to_string());
        HookFlow::Continue
    }
}

/// `timing`: how long each call took.
struct Timing {
    /// Calls shorter than this are not worth a line.
    slow_s: f64,
    open: Mutex<BTreeMap<String, Instant>>,
}

impl Hook for Timing {
    fn id(&self) -> &str {
        TIMING
    }

    fn events(&self) -> &[HookEvent] {
        &[
            HookEvent::BeforeToolExecute,
            HookEvent::AfterToolExecute,
            HookEvent::OnToolExecuteError,
            HookEvent::ToolDenied,
        ]
    }

    fn on(&self, ctx: &mut HookCtx) -> HookFlow {
        let call = ctx.call_id().unwrap_or_default().to_string();
        if ctx.event == HookEvent::BeforeToolExecute {
            lock(&self.open).insert(call, Instant::now());
            return HookFlow::Continue;
        }
        let started = lock(&self.open).remove(&call);
        if let Some(started) = started.filter(|_| ctx.event != HookEvent::ToolDenied) {
            let took = started.elapsed().as_secs_f64();
            if took >= self.slow_s {
                let tool = ctx.tool_name().unwrap_or("?").to_string();
                ctx.note(format!("{tool} took {}", seconds(took)));
            }
        }
        HookFlow::Continue
    }
}

/// `usage_meter`: the run in one line, when it ends.
#[derive(Default)]
struct Usage {
    /// Calls that ran, that failed, and that were refused.
    counts: Mutex<(u64, u64, u64)>,
}

impl Hook for Usage {
    fn id(&self) -> &str {
        USAGE
    }

    fn events(&self) -> &[HookEvent] {
        &[
            HookEvent::BeforeRun,
            HookEvent::AfterToolExecute,
            HookEvent::OnToolExecuteError,
            HookEvent::OnToolValidateError,
            HookEvent::ToolDenied,
            HookEvent::AfterRun,
        ]
    }

    fn on(&self, ctx: &mut HookCtx) -> HookFlow {
        let mut counts = lock(&self.counts);
        match ctx.event {
            HookEvent::BeforeRun => *counts = (0, 0, 0),
            HookEvent::AfterToolExecute => counts.0 += 1,
            HookEvent::ToolDenied => counts.2 += 1,
            HookEvent::AfterRun => {
                let (ran, failed, refused) = *counts;
                let mut line = format!("{} tool call(s)", ran + failed);
                for (many, what) in [(failed, "failed"), (refused, "refused")] {
                    if many > 0 {
                        line.push_str(&format!(", {many} {what}"));
                    }
                }
                let number = |key: &str| ctx.data.get(key).and_then(Value::as_f64).unwrap_or(0.0);
                let (rounds, took) = (number("rounds"), seconds(number("elapsed_s")));
                ctx.note(format!("{line} · {rounds} round(s) · {took}"));
            }
            _ => counts.1 += 1,
        }
        HookFlow::Continue
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use serde_json::json;
    use silk_core::{kw, HookOutcome};

    /// A toolset whose ToolBox ticks *names*, set up by *configs*.
    fn toolset(names: &[&str], configs: Value) -> Value {
        json!({"recipe": [{"source": "hooks", "names": names, "configs": configs}]})
    }

    fn before(chain: &HookChain, tool: &str, id: &str, args: Value) -> HookOutcome {
        chain.emit(HookEvent::BeforeToolExecute, kw! {"tool_name" => tool, "call_id" => id, "args" => args})
    }

    fn after(chain: &HookChain, tool: &str, id: &str, result: &str) -> HookOutcome {
        chain
            .emit(HookEvent::AfterToolExecute, kw! {"tool_name" => tool, "call_id" => id, "result" => result})
    }

    fn notes(outcome: &HookOutcome) -> Vec<&str> {
        outcome.notes.iter().map(|note| note.text.as_str()).collect()
    }

    #[test]
    fn both_nodes_offer_exactly_the_hooks_that_run() {
        let options = |declaration: &str| {
            let declaration = parse_declaration(declaration);
            let controls = declaration["controls"].as_array().cloned().unwrap();
            let tree = controls.iter().find(|control| control["name"] == "hooks_config").unwrap().clone();
            assert_eq!(tree["settings_in"], "hook_settings");
            assert!(controls.iter().any(|control| control["name"] == "hook_settings"));
            tree["options"].as_array().cloned().unwrap()
        };
        let offered = options(toolbox::DECLARATION);
        assert_eq!(offered, options(crate::kinds::role::DECLARATION), "one list, in two places");
        let names: BTreeSet<&str> = offered.iter().filter_map(|option| option["value"].as_str()).collect();
        assert_eq!(names, BTreeSet::from(READY));
        let redact = Redact::new(&Settings::of(REDACT, &[]));
        assert!(redact.broken.is_empty(), "{:?}", redact.broken);
        assert!(!redact.patterns.is_empty());
    }

    #[test]
    fn a_hook_that_does_not_run_yet_is_skipped() {
        assert!(chain(None, None).is_empty());
        let chain = chain(Some(&toolset(&["spill", "remember", "timing"], json!({}))), None);
        assert_eq!(format!("{chain:?}"), r#"["timing"]"#);
    }

    #[test]
    fn secrets_are_hidden_and_ordinary_code_is_not() {
        let redact = Redact::new(&Settings::of(REDACT, &[]));
        // Put together here, so that no scanner takes this file for a leak.
        let aws = format!("AKIA{}", "IOSFODNN7EXAMPLE");
        let github = format!("ghp_{}", "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8");
        for secret in [
            format!("key {aws} end"),
            format!("git clone https://x:{github}@github.com/a/b"),
            "Authorization: Bearer abcdef0123456789abcdef0123456789".to_string(),
            "API_KEY=9f8e7d6c5b4a39281706f5e4d3c2b1a0".to_string(),
            r#"{"password": "correct-horse-battery"}"#.to_string(),
            "postgres://app:s3cretpass@db/main".to_string(),
            "-----BEGIN RSA PRIVATE KEY-----\nabc\ndef\n-----END RSA PRIVATE KEY-----".to_string(),
        ] {
            let (text, found) = redact.apply(&secret);
            assert!(found > 0 && text.contains(&redact.mask), "{secret} -> {text}");
        }
        for plain in [
            "let token = next_token(&mut stream);",
            "token: String, secret: Option<String>",
            "max_tokens = 4096",
            "API_KEY = os.environ['API_KEY']",
            "SECRET_KEY = get_secret_from_environment()",
            "the task-runner-with-a-long-name failed",
            "see https://example.com:8080/a@b",
        ] {
            assert_eq!(redact.apply(plain), (plain.to_string(), 0));
        }
        assert_eq!(
            redact.apply("API_KEY=9f8e7d6c5b4a39281706f5e4d3c2b1a0").0,
            format!("API_KEY={}", redact.mask),
            "the name stays readable"
        );
    }

    #[test]
    fn the_log_sees_the_masked_text_and_a_mask_is_never_written_back() {
        let chain = chain(Some(&toolset(&["log_tool_calls", "redact_secrets"], json!({}))), None);
        before(&chain, "read_file", "1", json!({"path": ".env"}));
        let out = after(&chain, "read_file", "1", "API_KEY=9f8e7d6c5b4a39281706f5e4d3c2b1a0");
        let masked = out.replaced.as_ref().and_then(Value::as_str).unwrap().to_string();
        assert!(!masked.contains("9f8e"), "{masked}");
        assert_eq!(
            notes(&out),
            ["hid 1 secret(s) in the answer of read_file", &format!("read_file(path) ← {masked}")]
        );
        let refused = before(&chain, "write_file", "2", json!({"content": masked}));
        assert!(refused.denied.unwrap().contains("destroy the real value"));
        assert!(before(&chain, "write_file", "3", json!({"content": "ok"})).denied.is_none());
        // An error text is masked too.
        let out = chain.emit(
            HookEvent::OnToolExecuteError,
            kw! {"tool_name" => "web", "call_id" => "3", "error" => "postgres://app:s3cretpass@db/main"},
        );
        assert!(!out.replaced.unwrap().as_str().unwrap().contains("s3cret"));
    }

    #[test]
    fn a_pattern_that_does_not_compile_is_named_and_the_others_still_run() {
        let set = json!({"redact_secrets": {"patterns": ["(", "hunter\\d"], "replacement": "***"}});
        let chain = chain(Some(&toolset(&["redact_secrets"], set)), None);
        let start = chain.emit(HookEvent::BeforeRun, kw! {});
        assert!(notes(&start)[0].ends_with("skipped: ("), "{start:?}");
        assert_eq!(after(&chain, "t", "1", "pw hunter2").replaced, Some(json!("pw ***")));
    }

    #[test]
    fn a_role_can_tighten_a_budget_and_never_loosen_it() {
        let count = |boxed: u64, role: u64| {
            let role =
                json!({"hooks": {"names": ["tool_budget"], "configs": {"tool_budget": {"max_calls": role}}}});
            let set = json!({"tool_budget": {"max_calls": boxed}});
            let chain = chain(Some(&toolset(&["tool_budget"], set)), Some(&role));
            let ran = |_: &u64| before(&chain, "t", "1", json!({})).denied.is_none();
            (0..20).filter(ran).count()
        };
        assert_eq!((count(2, 9), count(9, 2)), (2, 2));
    }

    #[test]
    fn the_budget_counts_each_tool_and_starts_again_with_a_run() {
        let set = json!({"tool_budget": {"max_calls_per_tool": 1}});
        let chain = chain(Some(&toolset(&["tool_budget"], set)), None);
        assert!(before(&chain, "a", "1", json!({})).denied.is_none());
        assert!(before(&chain, "a", "2", json!({})).denied.unwrap().contains("calls of a"));
        assert!(before(&chain, "b", "3", json!({})).denied.is_none());
        chain.emit(HookEvent::BeforeRun, kw! {});
        assert!(before(&chain, "a", "4", json!({})).denied.is_none());
    }

    #[test]
    fn a_watcher_runs_once_for_the_tools_it_is_set_to() {
        let role = json!({"hooks": {"names": ["timing"], "configs": {"timing": {"only_tools": ["slow"]}}}});
        let chain = chain(Some(&toolset(&["timing"], json!({}))), Some(&role));
        for tool in ["slow", "quick"] {
            before(&chain, tool, tool, json!({}));
        }
        assert_eq!(notes(&after(&chain, "slow", "slow", "")), ["slow took 0.0 s"]);
        assert!(after(&chain, "quick", "quick", "").notes.is_empty());
    }

    #[test]
    fn the_meter_sums_a_run_up() {
        let chain = chain(Some(&toolset(&["usage_meter"], json!({}))), None);
        after(&chain, "a", "1", "");
        chain.emit(HookEvent::OnToolExecuteError, kw! {"tool_name" => "a", "error" => "x"});
        chain.emit(HookEvent::ToolDenied, kw! {"tool_name" => "b"});
        let out = chain.emit(HookEvent::AfterRun, kw! {"rounds" => 3, "elapsed_s" => 75.2});
        assert_eq!(notes(&out), ["2 tool call(s), 1 failed, 1 refused · 3 round(s) · 1 min 15 s"]);
    }

    #[test]
    fn a_log_line_is_short_and_one_line() {
        assert_eq!(preview("a\n  b\tc", 10), "a b c");
        assert_eq!(preview("abcdef", 3), "abc…");
        assert_eq!(preview("", 3), "");
    }
}
