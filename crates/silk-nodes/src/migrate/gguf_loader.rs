// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `silk.gguf_loader`'s V6 table (§18), for `GGUFLNode`.
//!
//! `node_state_api = 5` and `node_version = 1`, and the class repaired its own
//! docstring in the code, which is the clearest statement of what the four
//! steps were:
//!
//! ```text
//! api 1 → 2: the optional `inference_settings` inlet (a *port*, not a value).
//! api 2 → 3: the vision-projector switch + file.
//! api 3 → 4: the MTP switch + draft count.
//! api 4 → 5: the three companion sliders, so the mirror panel syncs them.
//! ```
//!
//! Its `migrate_state` is `return state` and every one of those steps is
//! **additive**: a name a state does not have restores to its control's own
//! default, which is exactly what a new control should do, and no saved name was
//! ever renamed. So the table lists all twenty-seven names — the seven
//! `*_slider` mirror ports and the `btn_load` button included, because V6 wrote
//! them and each is a control of this kind — and `migrate_state` has no version
//! to branch on.
//!
//! Two V6 names are *not* in the table because they are not values a kind can
//! use: `btn_load`'s saved label (`"Load GGUF Pool"`) is a button's caption, and
//! it is here anyway — the declaration carries the button as a `widget` control,
//! so the caption is a value it can hold, and dropping it would make a restored
//! node show a nameless button.

use serde_json::Value;

use super::WidgetTable;

/// V6 name → control name: all twenty-seven keep their name.
pub const TABLE: WidgetTable = &[
    ("model_path", "model_path"),
    ("mode", "mode"),
    ("gpu_layers_slider", "gpu_layers_slider"),
    ("gpu_layers", "gpu_layers"),
    ("n_ctx_slider", "n_ctx_slider"),
    ("n_ctx", "n_ctx"),
    ("pool_size", "pool_size"),
    ("n_threads_slider", "n_threads_slider"),
    ("n_threads", "n_threads"),
    ("seed", "seed"),
    ("n_batch", "n_batch"),
    ("embedding", "embedding"),
    ("enable_mmproj", "enable_mmproj"),
    ("mmproj_path", "mmproj_path"),
    ("enable_mtp", "enable_mtp"),
    ("mtp_draft_tokens", "mtp_draft_tokens"),
    ("flash_attn", "flash_attn"),
    ("use_mmap", "use_mmap"),
    ("type_k", "type_k"),
    ("type_v", "type_v"),
    ("prompt_cache", "prompt_cache"),
    ("prompt_cache_all", "prompt_cache_all"),
    ("prompt_cache_ro", "prompt_cache_ro"),
    ("clear_on_return", "clear_on_return"),
    ("session_affinity", "session_affinity"),
    ("cram", "cram"),
    ("btn_load", "btn_load"),
];

/// A V6 GGUF Loader node's state as this kind's state.
///
/// `_from_version` is unused on purpose: every version step added a name and
/// renamed none, so an older state is the same table with fewer entries — which
/// is what a control's default is for.
pub fn migrate_state(_from_version: u32, state: &Value) -> Value {
    Value::Object(super::migrate_widgets(state, TABLE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The fresh-instance fixture, `fixtures/v6/kinds/GGUFLNode.json`.
    fn fixture() -> Value {
        json!({"widget_data": {
            "model_path": "",
            "mode": "simple",
            "gpu_layers_slider": 256,
            "gpu_layers": 256,
            "n_ctx_slider": 4096,
            "n_ctx": 4096,
            "pool_size": 2,
            "n_threads_slider": 32,
            "n_threads": 32,
            "seed": -1,
            "n_batch": 512,
            "embedding": false,
            "enable_mmproj": false,
            "mmproj_path": "",
            "enable_mtp": false,
            "mtp_draft_tokens": 2,
            "flash_attn": false,
            "use_mmap": true,
            "type_k": "f16",
            "type_v": "f16",
            "prompt_cache": "",
            "prompt_cache_all": false,
            "prompt_cache_ro": false,
            "clear_on_return": true,
            "session_affinity": true,
            "cram": 0,
            "btn_load": "Load GGUF Pool",
        }})
    }

    #[test]
    fn the_fixture_migrates_every_saved_name() {
        let migrated = migrate_state(5, &fixture());
        assert_eq!(migrated.as_object().unwrap().len(), TABLE.len());
        assert_eq!(migrated["gpu_layers"], json!(256));
        assert_eq!(migrated["n_ctx"], json!(4096));
        assert_eq!(migrated["type_k"], "f16");
        assert_eq!(migrated["btn_load"], "Load GGUF Pool", "a button's caption is its value");
    }

    #[test]
    fn an_older_api_is_the_same_table_with_fewer_names() {
        // api 2 knew no projector, no MTP and no sliders: what it saved lands,
        // and the rest restore to their own defaults.
        let old = json!({"widget_data": {
            "model_path": "C:/models/m.gguf",
            "mode": "advanced",
            "gpu_layers": 12,
            "n_ctx": 8192,
            "pool_size": 4,
            "n_threads": -1,
            "seed": -1,
            "n_batch": 512,
            "embedding": true,
            "flash_attn": true,
            "use_mmap": true,
            "type_k": "q8_0",
            "type_v": "q8_0",
            "prompt_cache": "",
            "prompt_cache_all": false,
            "prompt_cache_ro": false,
            "clear_on_return": true,
            "session_affinity": true,
            "cram": 0,
        }});
        let migrated = migrate_state(2, &old);
        assert_eq!(migrated["n_ctx"], json!(8192));
        assert_eq!(migrated["embedding"], json!(true));
        assert!(migrated.get("enable_mmproj").is_none(), "api 2 had no such control");
        assert!(migrated.get("n_ctx_slider").is_none(), "api 4 had no slider mirror");
    }

    #[test]
    fn a_name_the_table_does_not_list_is_dropped() {
        let state = json!({"widget_data": {"model_path": "m.gguf", "kv_progress": 60, "status": "x"}});
        assert_eq!(migrate_state(5, &state), json!({"model_path": "m.gguf"}));
    }

    #[test]
    fn a_node_that_was_never_recorded_migrates_to_nothing() {
        assert_eq!(migrate_state(1, &json!({"id": "x"})), json!({}));
        assert_eq!(migrate_state(1, &Value::Null), json!({}));
    }

    #[test]
    fn every_saved_name_is_a_control_of_the_declaration() {
        use crate::kernel::SilkKernel;

        let declaration = crate::kinds::GGUFLoaderKernel::declaration();
        for (saved, control) in TABLE {
            let found = crate::declaration::control(&declaration, control)
                .unwrap_or_else(|| panic!("{saved} → {control}: not a control"));
            assert!(found.persisted, "{saved} → {control}: V6 persisted it");
        }
    }
}
