// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! Every declaration the plugin serves, as JSON on standard output: what CI
//! hands to `weave-lint`.

fn main() {
    println!("{}", serde_json::Value::Array(silk_weave::kinds::declarations()));
}
