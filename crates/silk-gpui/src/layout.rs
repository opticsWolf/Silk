// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The sizes every view and control draws at, in one place, so `weave-silk` can
//! ask a node how big it wants to be instead of guessing a rectangle and
//! watching the contents bleed out of it.
//!
//! A control's `PREFERRED_WIDTH` and `PREFERRED_HEIGHT` are the *rendered*
//! footprint -- the frame's padding, its header, its search box, its item box
//! and the gaps between them -- plus [`HEADROOM`], which is the margin an
//! ellipsised label or a wrapped word borrows so nothing ever clips. They are
//! built from the parts below, so a view that changes its rows changes its
//! total in the same edit:
//!
//! ```text
//! PREFERRED_HEIGHT = 2 * FRAME_PADDING + HEADER_HEIGHT + CONTROL_HEIGHT
//!                  + item box + n * GAP + hint rows + HEADROOM
//! ```
//!
//! The narrowest node a control is asked to survive is [`NARROW_WIDTH`], the
//! width `Silk Role` and `Silk ToolSet` ask for; every control lays its rows
//! out to fit it with no horizontal overflow, and its item view's columns are
//! declared in this module (`tool_tree_columns` and its siblings) so a wide
//! column and a compact one never fight over the same pixels.

use lace_widgets::views::Column;

/// `frame`'s `p_2`: the padding inside a control's box, on all four sides.
pub const FRAME_PADDING: f64 = 8.0;

/// The gap between a frame's rows (`gap_2`), and between a header's title and
/// its actions.
pub const GAP: f64 = 8.0;

/// A header row: a `text_sm` title and the `PushButton`/`Tag` actions beside
/// it, which are Lace's own [`CONTROL_HEIGHT`].
pub const HEADER_HEIGHT: f64 = CONTROL_HEIGHT;

/// Lace's `LaceStyle::control_height`: what a button, a combo box and a line
/// edit are drawn at.
pub const CONTROL_HEIGHT: f64 = 24.0;

/// A one-line `text_xs` hint under an item box (measured, not guessed: Lace's
/// `small_font_size` line is 19.5px tall at style scale 1).
pub const HINT_HEIGHT: f64 = 20.0;

/// What every preferred size leaves over, so a label that is ellipsised still
/// has its last glyph, and a row of buttons that wraps still has its border.
pub const HEADROOM: f64 = 10.0;

/// The narrowest node a control is drawn in. A control that fits here fits
/// anywhere; `Silk Role` and `Silk ToolSet` are the nodes that ask this much.
pub const NARROW_WIDTH: f64 = 320.0;

/// The width a control asks for: a title, a search box and an item view with
/// two or three columns all read comfortably here.
pub const PREFERRED_WIDTH: f64 = 340.0;

/// The height of `ToolTree`'s item box: a heading and a few grouped tools.
pub const TOOL_TREE_ITEMS: f64 = 192.0;

/// The height of `ModelPicker`'s item box.
pub const MODEL_PICKER_ITEMS: f64 = 156.0;

/// The height of `BandsTable`'s item box.
pub const BANDS_TABLE_ITEMS: f64 = 140.0;

/// The height of `ToolchainList`'s item box.
pub const TOOLCHAIN_LIST_ITEMS: f64 = 140.0;

/// The height of `HookPopover`'s hook list.
pub const HOOK_POPOVER_ITEMS: f64 = 110.0;

/// One row of `HookPopover`'s generated form: a title and its editor.
pub const HOOK_ROW_HEIGHT: f64 = CONTROL_HEIGHT + 2.0;

/// `HookPopover`'s form titles: wide enough for `Log path`, narrow enough to
/// leave the editor the rest of a 340px box.
pub const HOOK_TITLE_WIDTH: f64 = 110.0;

/// `ToolTree`'s compact floor column: `read`, `write`, `exec`, `net`, `mcp`.
pub const FLOOR_COLUMN: f32 = 68.0;

/// `BandsTable`'s two threshold columns: `0.30`, `12.00`.
pub const THRESHOLD_COLUMN: f32 = 64.0;

/// `ToolchainList`'s probe column: `untested`, `missing`, `failed`.
pub const PROBE_COLUMN: f32 = 72.0;

/// `ToolchainList`'s name column: `nightly`.
pub const TOOLCHAIN_NAME_COLUMN: f32 = 84.0;

/// `ModelPicker`'s context column: `128k`, `1.0M`.
pub const CONTEXT_COLUMN: f32 = 56.0;

/// `ModelPicker`'s price column: `$3.00 / $15.00`.
pub const PRICE_COLUMN: f32 = 96.0;

/// `PromptComposer`'s textarea: tall enough for three lines, short enough to
/// leave the mode control and the buttons in the same box.
pub const PROMPT_TEXTAREA: f64 = 88.0;

/// `PromptComposer`'s textarea at its tallest: a draft that grows stops here
/// and the text engine scrolls instead of pushing the buttons out.
pub const PROMPT_TEXTAREA_MAX: f64 = 96.0;

/// `AgentBodyView`'s transcript: how tall the streamed Markdown is drawn before
/// it scrolls, so a long stream never pushes the strip and the queue out.
pub const TRANSCRIPT_HEIGHT: f64 = 240.0;

/// What `AgentBodyView` is capped at: the header, the transcript's bounded
/// box, a decision strip with one decision open and the queue's first row.
/// Anything taller scrolls inside the transcript's place.
pub const AGENT_BODY_HEIGHT: f64 =
    2.0 * FRAME_PADDING + HEADER_HEIGHT + 2.0 * GAP + TRANSCRIPT_HEIGHT + DECISION_STRIP_HEIGHT + HINT_HEIGHT;

/// `DecisionStrip`'s height with one decision open, at [`NARROW_WIDTH`]: its
/// box's padding, the tool, the arguments and the reason, and the four answer
/// buttons wrapped onto two rows (`[Deny (1)] [Allow once (2)]` over
/// `[Allow this run (3)] [Always allow (4)]`), which is 135.5px drawn plus
/// [`HEADROOM`]. The buttons wrap rather than overflow, so this is the height
/// the strip asks for instead of the width its four labels would need.
pub const DECISION_STRIP_HEIGHT: f64 = 146.0;

/// `PromptComposer`'s own size: the textarea, the mode control and the three
/// buttons, in a box as wide as a node body gets.
pub const PROMPT_COMPOSER_WIDTH: f64 = 360.0;

/// Its rendered height: padding, the textarea, the mode control, the button
/// row `[Send (Enter)] [Stop] [Clear]` and the hint under them, plus
/// [`HEADROOM`].
pub const PROMPT_COMPOSER_HEIGHT: f64 =
    2.0 * FRAME_PADDING + PROMPT_TEXTAREA_MAX + 4.0 * GAP + 2.0 * CONTROL_HEIGHT + HINT_HEIGHT + HEADROOM;

/// A `ToolTree`'s columns: the tool's name takes whatever the compact floor
/// badge leaves, so `read_file` is never squeezed to `nat…`.
pub fn tool_tree_columns() -> [(usize, Column); 2] {
    [(0, Column::stretch()), (1, Column::fixed(FLOOR_COLUMN))]
}

/// `BandsTable`'s columns: the band's name stretches, its two thresholds are
/// compact.
pub fn bands_table_columns() -> [(usize, Column); 3] {
    [(0, Column::stretch()), (1, Column::fixed(THRESHOLD_COLUMN)), (2, Column::fixed(THRESHOLD_COLUMN))]
}

/// `ToolchainList`'s columns: the command it runs stretches, the name and the
/// probe's verdict are compact.
pub fn toolchain_list_columns() -> [(usize, Column); 3] {
    [(0, Column::fixed(TOOLCHAIN_NAME_COLUMN)), (1, Column::stretch()), (2, Column::fixed(PROBE_COLUMN))]
}

/// `ModelPicker`'s columns: the model's id stretches, its context window and
/// its price are compact.
pub fn model_picker_columns() -> [(usize, Column); 3] {
    [(0, Column::stretch()), (1, Column::fixed(CONTEXT_COLUMN)), (2, Column::fixed(PRICE_COLUMN))]
}

#[cfg(test)]
mod tests {
    use super::*;
    use lace_widgets::views::Resize;

    #[test]
    fn every_table_puts_its_stretch_on_the_readable_column() {
        for (name, columns) in [
            ("tool_tree", &tool_tree_columns()[..]),
            ("bands_table", &bands_table_columns()[..]),
            ("toolchain_list", &toolchain_list_columns()[..]),
            ("model_picker", &model_picker_columns()[..]),
        ] {
            let stretched: Vec<usize> = columns
                .iter()
                .filter(|(_, column)| column.resize == Resize::Stretch)
                .map(|(index, _)| *index)
                .collect();
            assert_eq!(stretched.len(), 1, "{name}: exactly one column shares the spare width");
            let readable = stretched.first().copied();
            let compact = columns
                .iter()
                .filter(|(index, _)| Some(*index) != readable)
                .all(|(_, column)| matches!(column.resize, Resize::Fixed(_)));
            assert!(compact, "{name}: every other column is compact and fixed");
        }
    }

    #[test]
    fn a_compact_column_leaves_room_for_the_stretched_one() {
        // What a tree's first cell needs before its text is cut: a check box,
        // its indent, and a name such as `read_file` or `run_command`.
        const READABLE: f32 = 140.0;
        let avail = (NARROW_WIDTH - 2.0 * FRAME_PADDING) as f32;
        for (name, compact) in [
            ("tool_tree", FLOOR_COLUMN),
            ("bands_table", 2.0 * THRESHOLD_COLUMN),
            ("toolchain_list", TOOLCHAIN_NAME_COLUMN + PROBE_COLUMN),
            ("model_picker", CONTEXT_COLUMN + PRICE_COLUMN),
        ] {
            let stretched = avail - compact;
            assert!(
                stretched >= READABLE,
                "{name}: the readable column gets {stretched} of {avail}px, less than {READABLE}"
            );
        }
    }
}
