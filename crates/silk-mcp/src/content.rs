// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! What a tool result says to the model (Python `_map_mcp_tool_result`).
//!
//! An MCP result is a list of content blocks, and Silk's tools answer with
//! text. Three rules make the translation honest:
//!
//! * **Structured content wins** when the server sent it: it is the
//!   server's own machine-readable answer, and re-joining text blocks would
//!   lose its shape.
//! * **Binary content is referred to, not inlined.** An image block is
//!   base64 in the protocol and a hundred kilobytes in the transcript; the
//!   answer carries a [picture reference](silk_core::pictures) and the bytes
//!   are kept beside it. What is no picture is described
//!   (`[audio: audio/wav, 4 MiB]`).
//! * **One budget for the whole result.** A server can send megabytes; the
//!   [cap](CONTENT_CAP) keeps one call from turning into a context
//!   explosion, and the truncation says so.

use base64::Engine as _;
use rmcp::model::{CallToolResult, ContentBlock, ResourceContents};

/// The most text one MCP call may put in front of the model.
pub const CONTENT_CAP: usize = 1024 * 1024;

/// A result, ready for `ToolResult::result` / `error_message`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rendered {
    pub text: String,
    /// The server said the call failed (`isError: true`).
    pub is_error: bool,
    /// Text was cut at [`CONTENT_CAP`].
    pub truncated: bool,
}

impl Rendered {
    pub fn into_result(self, tool: &str) -> Result<String, String> {
        if self.is_error {
            Err(if self.text.trim().is_empty() {
                format!("The MCP tool '{tool}' reported a failure with no message.")
            } else {
                self.text
            })
        } else {
            Ok(self.text)
        }
    }
}

/// Render one `tools/call` result.
pub fn render(result: &CallToolResult) -> Rendered {
    let is_error = result.is_error.unwrap_or(false);
    if let Some(structured) = &result.structured_content {
        let text = match serde_json::to_string(structured) {
            Ok(text) => text,
            Err(_) => structured.to_string(),
        };
        return cap(text, is_error);
    }
    let mut parts: Vec<String> = Vec::new();
    for block in &result.content {
        parts.push(block_text(block));
    }
    // A result with no blocks and no structured content is not an error;
    // it is a tool that did what it was told and had nothing to say.
    let text = if parts.is_empty() {
        String::new()
    } else if parts.len() == 1 {
        parts.into_iter().next().unwrap_or_default()
    } else {
        parts.join("\n\n")
    };
    cap(text, is_error)
}

/// One resource's contents, as text: a text resource is its text, a blob is
/// a line saying what it is.
pub fn resource_text(contents: &ResourceContents) -> String {
    match contents {
        ResourceContents::TextResourceContents { text, .. } => text.clone(),
        ResourceContents::BlobResourceContents { blob, mime_type, uri, .. } => picture_text(uri, blob)
            .unwrap_or_else(|| {
                format!(
                    "[{} resource {uri}: {} bytes of base64]",
                    mime_type.as_deref().unwrap_or("binary"),
                    blob.len()
                )
            }),
        // A protocol version newer than this build's: say what it is rather
        // than pretend it is empty.
        _ => "[a resource kind this build does not know]".to_string(),
    }
}

/// One prompt message's content, as text: the same rendering a tool result
/// gets, block by block (a prompt is a message, not a result, so it is never
/// capped here: `mcp-check` trims what it prints).
pub fn render_prompt_content(block: &ContentBlock) -> String {
    block_text(block)
}

/// Keep a picture a server sent; the reference that stands for it. `None` when
/// the bytes are no picture Silk shows, or too large a one.
fn picture_text(name: &str, encoded: &str) -> Option<String> {
    // Checked before decoding: a server's megabytes are its own idea.
    if encoded.len() / 4 * 3 > silk_core::pictures::MAX_BYTES + 3 {
        return None;
    }
    let bytes = base64::engine::general_purpose::STANDARD.decode(encoded.trim()).ok()?;
    silk_core::pictures::put(name, &bytes).ok().map(|picture| picture.reference())
}

fn block_text(block: &ContentBlock) -> String {
    match block {
        ContentBlock::Text(text) => text.text.clone(),
        ContentBlock::Image(image) => {
            let kind = image.mime_type.rsplit('/').next().unwrap_or("png");
            let kind = if kind.starts_with("svg") { "svg" } else { kind };
            picture_text(&format!("picture.{kind}"), &image.data).unwrap_or_else(|| {
                format!("[image: {}{}]", image.mime_type, size_hint(image.data.len(), 4, 3))
            })
        }
        ContentBlock::Audio(audio) => {
            format!("[audio: {}{}]", audio.mime_type, size_hint(audio.data.len(), 4, 3))
        }
        ContentBlock::Resource(embedded) => resource_text(&embedded.resource),
        ContentBlock::ResourceLink(resource) => match &resource.mime_type {
            Some(mime) => format!("[resource {} ({mime})]", resource.uri),
            None => format!("[resource {}]", resource.uri),
        },
        _ => "[a content kind this build does not know]".to_string(),
    }
}

/// Base64 inflates by 4/3: say what the decoded bytes are, not what the
/// wire took.
fn size_hint(encoded_len: usize, numerator: usize, denominator: usize) -> String {
    let bytes = encoded_len * denominator / numerator;
    format!(", {}", human(bytes))
}

fn human(bytes: usize) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.1} MiB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.1} KiB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

fn cap(text: String, is_error: bool) -> Rendered {
    let (text, truncated) = capped(text);
    Rendered { text, is_error, truncated }
}

/// Cut text at [`CONTENT_CAP`], on a character boundary, and say so. The
/// same budget covers a tool result and a resource read (M-S10): both are
/// someone else's bytes arriving in the model's context.
pub(crate) fn capped(text: String) -> (String, bool) {
    if text.len() <= CONTENT_CAP {
        return (text, false);
    }
    // Cut on a character boundary: a UTF-8 cut in the middle of a
    // character would corrupt the transcript.
    let mut end = CONTENT_CAP;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    let mut cut = text[..end].to_string();
    cut.push_str(&format!(
        "\n\n[truncated: the result was {} and only the first {} is shown]",
        human(text.len()),
        human(end)
    ));
    (cut, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rmcp::model::{CallToolResult, ContentBlock, EmbeddedResource, Resource, TextContent};

    fn text_result(blocks: Vec<ContentBlock>) -> CallToolResult {
        CallToolResult::success(blocks)
    }

    #[test]
    fn one_text_block_is_the_answer_verbatim() {
        let result = text_result(vec![ContentBlock::Text(TextContent::new("{\"ok\": true}"))]);
        let rendered = render(&result);
        assert_eq!(rendered.text, "{\"ok\": true}");
        assert!(!rendered.is_error);
        assert_eq!(rendered.into_result("mcp__x"), Ok("{\"ok\": true}".to_string()));
    }

    #[test]
    fn several_blocks_are_joined_and_named() {
        let result = text_result(vec![
            ContentBlock::Text(TextContent::new("first")),
            ContentBlock::Text(TextContent::new("second")),
        ]);
        assert_eq!(render(&result).text, "first\n\nsecond");
        let empty = text_result(vec![]);
        assert_eq!(render(&empty).text, "");
    }

    #[test]
    fn structured_content_wins_and_keeps_its_shape() {
        let mut result = text_result(vec![ContentBlock::Text(TextContent::new("ignored"))]);
        result.structured_content = Some(serde_json::json!({"rows": [1, 2], "total": 2}));
        let rendered = render(&result);
        assert!(rendered.text.contains("\"rows\""));
        assert!(!rendered.text.contains("ignored"));
    }

    #[test]
    fn binary_content_is_described_not_inlined() {
        // Four base64 characters are three bytes.
        let image = ContentBlock::Image(rmcp::model::ImageContent::new("AAAA", "image/png"));
        let rendered = render(&text_result(vec![image]));
        assert_eq!(rendered.text, "[image: image/png, 3 B]");
        let audio = ContentBlock::Audio(rmcp::model::AudioContent::new("AAAA", "audio/wav"));
        assert_eq!(render(&text_result(vec![audio])).text, "[audio: audio/wav, 3 B]");
    }

    #[test]
    fn a_picture_is_kept_and_referred_to() {
        let data = base64::engine::general_purpose::STANDARD.encode(silk_core::pictures::ONE_PIXEL);
        let image = ContentBlock::Image(rmcp::model::ImageContent::new(data, "image/png"));
        let text = render(&text_result(vec![image])).text;
        let found = silk_core::pictures::find(&text);
        assert_eq!((found[0].name.as_str(), found[0].mime.as_str()), ("picture.png", "image/png"));
        assert_eq!(
            silk_core::pictures::bytes(&found[0].blob).unwrap().as_slice(),
            silk_core::pictures::ONE_PIXEL
        );
    }

    #[test]
    fn resources_are_named_and_text_resources_are_their_text() {
        let link = ContentBlock::ResourceLink(Resource::new("file:///a.txt", "a.txt"));
        assert_eq!(render(&text_result(vec![link])).text, "[resource file:///a.txt]");
        let embedded = EmbeddedResource::new(ResourceContents::text("body", "file:///b.txt"));
        assert_eq!(render(&text_result(vec![ContentBlock::Resource(embedded)])).text, "body");
        let blob = ResourceContents::BlobResourceContents {
            uri: "file:///c.bin".into(),
            mime_type: Some("application/octet-stream".into()),
            blob: "AAAA".into(),
            meta: None,
        };
        assert!(resource_text(&blob).contains("4 bytes of base64"));
    }

    #[test]
    fn an_error_result_is_an_error_with_the_servers_words() {
        let mut result = text_result(vec![ContentBlock::Text(TextContent::new("no such row"))]);
        result.is_error = Some(true);
        let rendered = render(&result);
        assert!(rendered.is_error);
        assert_eq!(rendered.into_result("mcp__x"), Err("no such row".to_string()));
        let mut silent = text_result(vec![]);
        silent.is_error = Some(true);
        let err = render(&silent).into_result("mcp__x").unwrap_err();
        assert!(err.contains("mcp__x"), "{err}");
    }

    #[test]
    fn a_huge_result_is_cut_on_a_character_boundary() {
        // Multibyte characters right at the cap: the cut must not split one.
        let chunk = "é".repeat(CONTENT_CAP / 2 + 1);
        let rendered = render(&text_result(vec![ContentBlock::Text(TextContent::new(chunk))]));
        assert!(rendered.truncated);
        assert!(rendered.text.len() <= CONTENT_CAP + 200);
        assert!(rendered.text.contains("[truncated:"));
        assert!(std::str::from_utf8(rendered.text.as_bytes()).is_ok());
    }
}
