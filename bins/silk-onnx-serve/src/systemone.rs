//! `POST /v1/systemone`: llama.cpp's typed decision wire on embroider's
//! deciders.
//!
//! Port of embroider's Python `_systemone.py`. A request names typed questions
//! about a *state*:
//!
//! ```json
//! {"state": "...", "questions": {
//!     "route":   {"type": "choice", "instructions": "...",
//!                 "criteria": {"billing": "payments ...", "shipping": null}},
//!     "urgency": {"type": "score", "instructions": "...",
//!                 "criteria": ["can wait", "this week", "today"]},
//!     "angry":   {"type": "noul", "instructions": "..."}}}
//! ```
//!
//! and the answer is `{"answers": {qid: ...}, "usage": {...}}` with `choice` /
//! `score` / `noul` rows as llama.cpp answers them.

use embroider::{
    Decider, Decider2B, Decider2BDecision, Decider2BOption, Decider2BQuestion, Decision, LayaDecider,
    LayaDecision, LayaOption, LayaQuestion, Question,
};
use serde_json::{json, Map, Value};

const TYPES: [&str; 3] = ["choice", "score", "noul"];

/// One validated question from the request.
pub struct QSpec {
    pub id: String,
    pub qtype: String,
    pub instructions: String,
    pub criteria: Value,
}

/// A refusal the route reports as 501 (the loaded model cannot answer it).
pub struct Unsupported(pub String);

/// Validate the request the way llama.cpp's 400s do.
pub fn validate(state: &Value, questions: &Value) -> Result<(String, Vec<QSpec>), String> {
    let text = match state {
        Value::Null => return Err("state must be a non-empty string or object".into()),
        Value::String(s) if s.trim().is_empty() => {
            return Err("state must be a non-empty string or object".into())
        }
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).map_err(|err| err.to_string())?,
    };
    let Some(map) = questions.as_object() else {
        return Err("questions must be a non-empty object of id -> spec".into());
    };
    if map.is_empty() {
        return Err("questions must be a non-empty object of id -> spec".into());
    }
    let mut specs = Vec::with_capacity(map.len());
    for (id, spec) in map {
        let Some(spec) = spec.as_object() else {
            return Err(format!("question {id:?} must be an object"));
        };
        let qtype = spec.get("type").and_then(Value::as_str).unwrap_or("");
        if !TYPES.contains(&qtype) {
            return Err(format!("question {id:?} has unknown type {qtype:?} (one of {})", TYPES.join(", ")));
        }
        let instructions = spec.get("instructions").and_then(Value::as_str).unwrap_or("").to_string();
        if instructions.trim().is_empty() {
            return Err(format!("question {id:?} needs instructions"));
        }
        let criteria = spec.get("criteria").cloned().unwrap_or(Value::Null);
        match qtype {
            "choice" => match criteria.as_object() {
                Some(map) if !map.is_empty() => {}
                _ => return Err(format!("choice question {id:?} needs a non-empty criteria object")),
            },
            "score" => {
                let levels = criteria.as_array().map(Vec::len).unwrap_or(0);
                if levels < 2 {
                    return Err(format!("score question {id:?} needs at least two levels"));
                }
            }
            _ => {}
        }
        specs.push(QSpec { id: id.clone(), qtype: qtype.to_string(), instructions, criteria });
    }
    Ok((text, specs))
}

/// `(label, description|None)` rows of a `choice` question's criteria.
fn criteria_pairs(criteria: &Value) -> Vec<(String, Option<String>)> {
    match criteria {
        Value::Object(map) => map
            .iter()
            .map(|(key, value)| {
                (
                    key.clone(),
                    match value {
                        Value::Null => None,
                        Value::String(s) => Some(s.clone()),
                        other => Some(other.to_string()),
                    },
                )
            })
            .collect(),
        Value::Array(items) => items
            .iter()
            .map(|item| match item {
                Value::String(s) => (s.clone(), None),
                other => (other.to_string(), None),
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// `(true, false)` criteria of a `noul` question.
fn noul_sides(spec: &QSpec) -> (String, String) {
    match &spec.criteria {
        Value::String(s) if !s.trim().is_empty() => (s.clone(), String::new()),
        Value::Object(map) => (
            map.get("true").and_then(Value::as_str).unwrap_or(&spec.instructions).to_string(),
            map.get("false").and_then(Value::as_str).unwrap_or("").to_string(),
        ),
        Value::Array(items) if !items.is_empty() => (
            items[0].as_str().unwrap_or("").to_string(),
            items.get(1).and_then(Value::as_str).unwrap_or("").to_string(),
        ),
        _ => (spec.instructions.clone(), String::new()),
    }
}

fn levels_of(spec: &QSpec) -> Vec<String> {
    if spec.qtype != "score" {
        return Vec::new();
    }
    spec.criteria
        .as_array()
        .map(|items| {
            items
                .iter()
                .map(|item| match item {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Answer a batch of questions with a GLiClass-layout decider.
pub fn decide(model: &Decider, state: &str, specs: &[QSpec]) -> Result<Map<String, Value>, Unsupported> {
    let mut questions = Vec::with_capacity(specs.len());
    for spec in specs {
        let question = match spec.qtype.as_str() {
            "choice" => Question::Choice {
                instructions: spec.instructions.clone(),
                options: criteria_pairs(&spec.criteria).into_iter().map(|(label, _)| label).collect(),
            },
            "score" => Question::Score { instructions: spec.instructions.clone(), options: levels_of(spec) },
            _ => {
                return Err(Unsupported(
                    "a decide (GLiClass) model cannot answer noul questions; use a decide-laya \
                     or decide-2b model"
                        .into(),
                ))
            }
        };
        questions.push(question);
    }
    let rows = model.decide(state, &questions).map_err(|err| Unsupported(format!("{err:#}")))?;
    Ok(answers(specs, rows.iter().map(row_of_decide)))
}

/// Answer a batch of questions with a marker-layout (Laya) decider.
pub fn decide_laya(
    model: &LayaDecider,
    state: &str,
    specs: &[QSpec],
) -> Result<Map<String, Value>, Unsupported> {
    let mut questions = Vec::with_capacity(specs.len());
    for spec in specs {
        let question = match spec.qtype.as_str() {
            "choice" => LayaQuestion::Choice {
                instructions: spec.instructions.clone(),
                options: criteria_pairs(&spec.criteria)
                    .into_iter()
                    .map(|(label, description)| LayaOption { label, description })
                    .collect(),
                option_order: None,
            },
            "score" => {
                LayaQuestion::Score { instructions: spec.instructions.clone(), levels: levels_of(spec) }
            }
            _ => {
                LayaQuestion::Noul { instructions: spec.instructions.clone(), statement: noul_sides(spec).0 }
            }
        };
        questions.push(question);
    }
    let rows = model.decide(state, &questions).map_err(|err| Unsupported(format!("{err:#}")))?;
    Ok(answers(specs, rows.iter().map(row_of_laya)))
}

/// Answer a batch of questions with a slot-layout (decider-2b) model.
pub fn decide_2b(model: &Decider2B, state: &str, specs: &[QSpec]) -> Result<Map<String, Value>, Unsupported> {
    let mut questions = Vec::with_capacity(specs.len());
    for spec in specs {
        let question = match spec.qtype.as_str() {
            "choice" => Decider2BQuestion::Choice {
                instructions: spec.instructions.clone(),
                options: criteria_pairs(&spec.criteria)
                    .into_iter()
                    .map(|(label, description)| Decider2BOption { label, description })
                    .collect(),
            },
            "score" => {
                Decider2BQuestion::Score { instructions: spec.instructions.clone(), levels: levels_of(spec) }
            }
            _ => {
                let (true_criterion, false_criterion) = noul_sides(spec);
                Decider2BQuestion::Noul {
                    instructions: spec.instructions.clone(),
                    true_criterion,
                    false_criterion,
                }
            }
        };
        questions.push(question);
    }
    let rows = model.decide(state, &questions).map_err(|err| Unsupported(format!("{err:#}")))?;
    Ok(answers(specs, rows.iter().map(row_of_2b)))
}

/// One decider's row, normalised so both layouts answer the same way.
struct Row {
    label: String,
    probabilities: Vec<(String, f32)>,
    value: Option<f32>,
    /// Calibrated confidence (max p, on the temperatures the tier was fitted
    /// with). GLiClass has none: it reports the plain max.
    confidence: Option<f32>,
}

impl Row {
    fn from_decide(decision: &Decision) -> Self {
        Row {
            label: decision.label.clone(),
            probabilities: decision.probabilities.clone(),
            value: None,
            confidence: None,
        }
    }

    fn from_laya(decision: &LayaDecision) -> Self {
        Row {
            label: decision.label.clone(),
            probabilities: decision.probabilities.clone(),
            value: decision.value,
            confidence: Some(decision.answer_confidence),
        }
    }

    fn from_2b(decision: &Decider2BDecision) -> Self {
        Row {
            label: decision.label.clone(),
            probabilities: decision.probabilities.clone(),
            value: decision.value,
            confidence: Some(decision.answer_confidence),
        }
    }
}

fn row_of_decide(decision: &Decision) -> Row {
    Row::from_decide(decision)
}

fn row_of_laya(decision: &LayaDecision) -> Row {
    Row::from_laya(decision)
}

fn row_of_2b(decision: &Decider2BDecision) -> Row {
    Row::from_2b(decision)
}

fn answers(specs: &[QSpec], rows: impl Iterator<Item = Row>) -> Map<String, Value> {
    let mut out = Map::new();
    for (spec, row) in specs.iter().zip(rows) {
        out.insert(spec.id.clone(), answer(spec, &row));
    }
    out
}

fn answer(spec: &QSpec, row: &Row) -> Value {
    let probabilities: Map<String, Value> =
        row.probabilities.iter().map(|(label, p)| (label.clone(), json!(f64::from(*p)))).collect();
    let confidence: f64 = row
        .confidence
        .map(f64::from)
        .unwrap_or_else(|| probabilities.values().filter_map(Value::as_f64).fold(0.0f64, f64::max));
    match spec.qtype.as_str() {
        "choice" => json!({
            "type": "choice",
            "choice": row.label,
            "probabilities": probabilities,
            "confidence": confidence,
        }),
        "score" => {
            let levels = levels_of(spec);
            let value: f64 = match row.value {
                Some(value) => f64::from(value),
                None => {
                    // GLiClass scores each level on its own (sigmoids, not a
                    // distribution): normalise before taking the expected index.
                    let total: f64 = row.probabilities.iter().map(|(_, p)| f64::from(*p)).sum();
                    let total = if total == 0.0 { 1.0 } else { total };
                    row.probabilities
                        .iter()
                        .enumerate()
                        .map(|(i, (_, p))| i as f64 * f64::from(*p))
                        .sum::<f64>()
                        / total
                }
            };
            let legend: Map<String, Value> =
                levels.iter().enumerate().map(|(i, level)| (i.to_string(), json!(level))).collect();
            json!({
                "type": "score",
                "score": value,
                "legend": legend,
                "probabilities": probabilities,
                "confidence": confidence,
            })
        }
        _ => {
            let noul = probabilities.get("true").and_then(Value::as_f64).unwrap_or(0.0);
            json!({"type": "noul", "noul": noul})
        }
    }
}
