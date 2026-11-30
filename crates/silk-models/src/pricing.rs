// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! What a run costs, when the endpoint says (SILK_RUST_PLAN §10.5, D88,
//! D90, Python `pricing.py`).
//!
//! A price is a fact about someone else's service, so Silk keeps no table
//! of them: a hardcoded price that has gone stale is worse than none,
//! because it produces a number a person will believe. The price is read
//! from the endpoint at connect time — OpenRouter advertises one per model
//! on `/models` — and carried on the model handle beside the client it
//! prices.
//!
//! `None` is a first-class answer. A local server has no price to give and
//! a gateway may not advertise one; the run is then unpriced, which is
//! different from free. A cost cap over an unmeasurable quantity is not a
//! cap, and `AgentLoop` refuses a run whose cap cannot bind.
//!
//! Prices are held per million tokens, the way they are written and
//! compared, with the per-token arithmetic done at the one place that
//! needs it.

use serde::{Deserialize, Serialize};
use serde_json::Value as J;

/// Per-million prices, in the currency the provider quotes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pricing {
    pub input_per_million: f64,
    pub output_per_million: f64,
    /// A read of a cached prefix, when the provider discounts it (Anthropic
    /// and OpenRouter both do; a local server never bills at all).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_input_per_million: Option<f64>,
    #[serde(default = "default_currency")]
    pub currency: String,
    /// Where the number came from, so a status line stays believable:
    /// `openrouter` is the provider's own quote, `manual` is what someone
    /// typed.
    #[serde(default)]
    pub source: String,
}

fn default_currency() -> String {
    "USD".to_string()
}

impl Default for Pricing {
    fn default() -> Self {
        Pricing {
            input_per_million: 0.0,
            output_per_million: 0.0,
            cached_input_per_million: None,
            currency: default_currency(),
            source: String::new(),
        }
    }
}

pub fn number_of(value: f64) -> String {
    // `$1,234.56` without Python's grouping in Rust's format strings.
    let text = format!("{value:.2}");
    let (whole, fraction) = text.split_once('.').unwrap_or((text.as_str(), "00"));
    let negative = whole.starts_with('-');
    let digits = whole.trim_start_matches('-');
    let mut grouped = String::new();
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            grouped.push(',');
        }
        grouped.push(ch);
    }
    format!("{}{grouped}.{fraction}", if negative { "-" } else { "" })
}

impl Pricing {
    /// A quote typed in by hand.
    pub fn manual(input_per_million: f64, output_per_million: f64) -> Self {
        Pricing {
            input_per_million,
            output_per_million,
            cached_input_per_million: None,
            currency: default_currency(),
            source: "manual".into(),
        }
    }

    /// Whether the provider quoted zero — which it does, for some models.
    pub fn is_free(&self) -> bool {
        self.input_per_million == 0.0 && self.output_per_million == 0.0
    }

    pub fn input_per_token(&self) -> f64 {
        self.input_per_million / 1e6
    }

    pub fn output_per_token(&self) -> f64 {
        self.output_per_million / 1e6
    }

    /// The cached-input rate, falling back to the full input price when the
    /// provider discounts nothing explicitly.
    pub fn cached_per_token(&self) -> f64 {
        self.cached_input_per_million.unwrap_or(self.input_per_million) / 1e6
    }

    /// What those tokens cost. `input_tokens` includes the cached ones;
    /// `cached_tokens` is the part billed at the cached rate.
    pub fn cost(&self, input_tokens: u64, output_tokens: u64, cached_tokens: u64) -> f64 {
        let cached = cached_tokens.min(input_tokens);
        let uncached = input_tokens - cached;
        uncached as f64 * self.input_per_token()
            + cached as f64 * self.cached_per_token()
            + output_tokens as f64 * self.output_per_token()
    }

    /// `$0.08/$0.50 per 1M tokens` — the way a person compares them.
    pub fn describe(&self) -> String {
        if self.is_free() {
            return "free".to_string();
        }
        let suffix = if self.currency == "USD" { String::new() } else { format!(" {}", self.currency) };
        let mut out = format!(
            "${}/${}{} per 1M tokens",
            number_of(self.input_per_million),
            number_of(self.output_per_million),
            suffix
        );
        if let Some(cached) = self.cached_input_per_million {
            out.push_str(&format!(" (cached ${})", number_of(cached)));
        }
        out
    }
}

/// What those tokens cost, or `None` when the price is unknown.
///
/// `None` rather than 0.0, and the distinction is the point: zero is a
/// claim that the run was free, which is true for a local model and false
/// for a metered one that simply did not advertise.
pub fn cost_of(price: Option<&Pricing>, input_tokens: u64, output_tokens: u64) -> Option<f64> {
    price.map(|p| p.cost(input_tokens, output_tokens, 0))
}

/// Read a price out of one `/models` entry, or `None`.
///
/// OpenRouter quotes `pricing.prompt` / `pricing.completion` as per-token
/// decimal *strings*. Anything unreadable is `None`: a malformed quote must
/// not become a confident zero.
pub fn price_from_spec(spec: &J, source: &str) -> Option<Pricing> {
    let pricing = spec.get("pricing")?;
    let prompt = number(pricing.get("prompt"))?;
    let completion = number(pricing.get("completion"))?;
    if prompt < 0.0 || completion < 0.0 {
        return None;
    }
    let cached = number(pricing.get("input_cache_read"));
    Some(Pricing {
        input_per_million: prompt * 1e6,
        output_per_million: completion * 1e6,
        cached_input_per_million: cached.map(|c| c * 1e6),
        currency: default_currency(),
        source: if source.is_empty() { "endpoint".into() } else { source.into() },
    })
}

fn number(value: Option<&J>) -> Option<f64> {
    match value? {
        J::Number(n) => n.as_f64(),
        J::String(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    }
}

/// The price a model handle carries, or `None`.
pub fn price_from_handle(handle: &J) -> Option<Pricing> {
    let raw = handle.get("pricing")?;
    if raw.is_null() {
        return None;
    }
    serde_json::from_value(raw.clone()).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_price_is_read_from_an_openrouter_spec() {
        let spec = json!({"id": "m", "pricing": {"prompt": "0.00000008", "completion": "0.0000005"}});
        let price = price_from_spec(&spec, "openrouter").unwrap();
        assert!((price.input_per_million - 0.08).abs() < 1e-9);
        assert!((price.output_per_million - 0.5).abs() < 1e-9);
        assert_eq!(price.source, "openrouter");
        assert_eq!(price.describe(), "$0.08/$0.50 per 1M tokens");
    }

    #[test]
    fn a_malformed_quote_is_unknown_not_zero() {
        assert_eq!(price_from_spec(&json!({"pricing": {"prompt": "x", "completion": "1"}}), ""), None);
        assert_eq!(price_from_spec(&json!({"pricing": {"prompt": "-1", "completion": "1"}}), ""), None);
        assert_eq!(price_from_spec(&json!({"id": "m"}), ""), None);
    }

    #[test]
    fn the_cached_discount_applies_to_the_cached_part_only() {
        let price = Pricing {
            input_per_million: 3.0,
            output_per_million: 15.0,
            cached_input_per_million: Some(0.3),
            currency: "USD".into(),
            source: "manual".into(),
        };
        // 1M input of which 500k cached, plus 1M output.
        let cost = price.cost(1_000_000, 1_000_000, 500_000);
        let expected = 500_000.0 * 3.0 / 1e6 + 500_000.0 * 0.3 / 1e6 + 1_000_000.0 * 15.0 / 1e6;
        assert!((cost - expected).abs() < 1e-9);
        assert_eq!(price.describe(), "$3.00/$15.00 per 1M tokens (cached $0.30)");
    }

    #[test]
    fn an_unpriced_model_costs_nothing_named_rather_than_zero() {
        assert_eq!(cost_of(None, 10, 10), None);
        let free = Pricing::default();
        assert_eq!(cost_of(Some(&free), 1000, 1000), Some(0.0));
        assert!(free.is_free());
        assert_eq!(free.describe(), "free");
    }

    #[test]
    fn a_handle_carries_its_price() {
        let handle = json!({"pricing": {"input_per_million": 1.0, "output_per_million": 2.0}});
        let price = price_from_handle(&handle).unwrap();
        assert_eq!(price.input_per_million, 1.0);
        assert_eq!(price.currency, "USD");
        assert!(price_from_handle(&json!({})).is_none());
    }
}
