// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! The programs an ACP Agent node offers, and the spec each one starts with.
//!
//! One node, four programs: Claude Code and OpenCode through their own ACP
//! servers, Silk's own `silk-cli acp`, and a custom command a person types.
//! [`launch`] turns the node's controls into the [`AgentSpec`] the client
//! starts, and [`mode_of`] names the mode a preset means by an approval, for
//! the presets that have modes at all.

use std::path::{Path, PathBuf};

use serde_json::json;
use silk_acp::client::AgentSpec;

/// Which program an ACP Agent node talks to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    /// Claude Code, through its ACP server on `npx`.
    ClaudeCode,
    /// OpenCode, through its own `acp` subcommand.
    OpenCode,
    /// Silk's own ACP server, `silk-cli acp`.
    Silk,
    /// The command and arguments the node's own controls name.
    Custom,
}

/// How much the agent may do without asking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Approval {
    /// Changes and commands are questions first.
    Ask,
    /// File edits go ahead; everything else asks.
    AcceptEdits,
    /// The agent plans and never changes anything.
    Plan,
    /// The agent keeps the mode its own settings give it.
    AgentDecides,
}

impl Preset {
    /// Every preset, in the order the declaration's choice lists them.
    pub const ALL: &[Self] = &[Self::ClaudeCode, Self::OpenCode, Self::Silk, Self::Custom];

    /// The id the declaration's choice carries.
    pub fn id(self) -> &'static str {
        match self {
            Self::ClaudeCode => "claude-code",
            Self::OpenCode => "opencode",
            Self::Silk => "silk",
            Self::Custom => "custom",
        }
    }

    /// The name a person sees.
    pub fn label(self) -> &'static str {
        match self {
            Self::ClaudeCode => "Claude Code",
            Self::OpenCode => "OpenCode",
            Self::Silk => "Silk",
            Self::Custom => "Custom",
        }
    }

    /// The preset *text* names, trimmed and case ignored.
    pub fn parse(text: &str) -> Option<Self> {
        let text = text.trim();
        Self::ALL.iter().find(|preset| preset.id().eq_ignore_ascii_case(text)).copied()
    }
}

impl Approval {
    /// Every approval, in the order the declaration's choice lists them.
    pub const ALL: &[Self] = &[Self::Ask, Self::AcceptEdits, Self::Plan, Self::AgentDecides];

    /// The id the declaration's choice carries.
    pub fn id(self) -> &'static str {
        match self {
            Self::Ask => "ask",
            Self::AcceptEdits => "accept-edits",
            Self::Plan => "plan",
            Self::AgentDecides => "agent",
        }
    }

    /// The approval *text* names, trimmed and case ignored.
    pub fn parse(text: &str) -> Option<Self> {
        let text = text.trim();
        Self::ALL.iter().find(|approval| approval.id().eq_ignore_ascii_case(text)).copied()
    }
}

/// The mode of *preset* that means *approval*; `None` when it has none.
pub fn mode_of(preset: Preset, approval: Approval) -> Option<&'static str> {
    match preset {
        Preset::ClaudeCode | Preset::Custom => match approval {
            Approval::Ask => Some("default"),
            Approval::AcceptEdits => Some("acceptEdits"),
            Approval::Plan => Some("plan"),
            Approval::AgentDecides => None,
        },
        Preset::OpenCode => match approval {
            Approval::Ask | Approval::AcceptEdits => Some("build"),
            Approval::Plan => Some("plan"),
            Approval::AgentDecides => None,
        },
        Preset::Silk => None,
    }
}

/// The program to start for *preset*. `command` and `args` are the node's own
/// and used by `Custom` only; `env` are variable names to pass on, used by
/// every preset.
pub fn launch(
    preset: Preset,
    approval: Approval,
    command: &str,
    args: &str,
    env: &str,
) -> Result<AgentSpec, String> {
    let spec = match preset {
        Preset::ClaudeCode => AgentSpec::new("npx").args(["-y", "@agentclientprotocol/claude-agent-acp"]),
        Preset::OpenCode => {
            let spec = AgentSpec::new(opencode_program()).args(["acp"]);
            match approval {
                Approval::Ask => spec.env(
                    "OPENCODE_CONFIG_CONTENT",
                    json!({"permission": {"edit": "ask", "bash": "ask", "webfetch": "ask"}}).to_string(),
                ),
                Approval::AcceptEdits => spec.env(
                    "OPENCODE_CONFIG_CONTENT",
                    json!({"permission": {"edit": "allow", "bash": "ask", "webfetch": "ask"}}).to_string(),
                ),
                // Its plan mode changes no files, but would run commands.
                Approval::Plan => spec.env(
                    "OPENCODE_CONFIG_CONTENT",
                    json!({"permission": {"edit": "deny", "bash": "ask", "webfetch": "ask"}}).to_string(),
                ),
                Approval::AgentDecides => spec,
            }
        }
        Preset::Silk => AgentSpec::silk(),
        Preset::Custom => {
            let command = command.trim();
            if command.is_empty() {
                return Err("Choose the program to start in Command, or pick another agent.".to_string());
            }
            AgentSpec::new(command).args(AgentSpec::split_args(args))
        }
    };
    Ok(spec.passthrough(AgentSpec::names(env)))
}

/// The OpenCode program to start: the one on `PATH`, or the desktop app's own.
fn opencode_program() -> PathBuf {
    let folders: Vec<PathBuf> =
        std::env::var_os("PATH").map(|path| std::env::split_paths(&path).collect()).unwrap_or_default();
    let local = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
    opencode_in(&folders, local.as_deref())
}

/// Where OpenCode is, given the folders of `PATH` and the local app data folder:
/// its plain name when a folder of `PATH` has it, which the client resolves to
/// the file this system can start; else on Windows the desktop app's own program
/// when it exists; else the plain name, so that the error names it.
fn opencode_in(folders: &[PathBuf], local_app_data: Option<&Path>) -> PathBuf {
    let names = ["opencode", "opencode.exe", "opencode.cmd"];
    if folders.iter().any(|folder| names.iter().any(|name| folder.join(name).is_file())) {
        return PathBuf::from("opencode");
    }
    #[cfg(windows)]
    if let Some(local) = local_app_data {
        let cli = local.join("Programs").join("@opencodedesktop").join("resources").join("opencode-cli.exe");
        if cli.is_file() {
            return cli;
        }
    }
    #[cfg(not(windows))]
    let _ = local_app_data;
    PathBuf::from("opencode")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_parse_back_to_themselves() {
        for preset in Preset::ALL {
            assert_eq!(Preset::parse(preset.id()), Some(*preset));
            let padded = format!("  {}  ", preset.id().to_uppercase());
            assert_eq!(Preset::parse(&padded), Some(*preset), "case and padding are ignored");
        }
        for approval in Approval::ALL {
            assert_eq!(Approval::parse(approval.id()), Some(*approval));
            let padded = format!("  {}  ", approval.id().to_uppercase());
            assert_eq!(Approval::parse(&padded), Some(*approval), "case and padding are ignored");
        }
        assert_eq!(Preset::parse("codex"), None);
        assert_eq!(Preset::parse(""), None);
        assert_eq!(Approval::parse("allow"), None);
        assert_eq!(Approval::parse(""), None);
    }

    #[test]
    fn labels_are_the_names_a_person_sees() {
        let labels: Vec<&str> = Preset::ALL.iter().map(|preset| preset.label()).collect();
        assert_eq!(labels, ["Claude Code", "OpenCode", "Silk", "Custom"]);
    }

    #[test]
    fn the_whole_mode_table() {
        use Approval::*;
        use Preset::*;
        let expected = [
            (ClaudeCode, Ask, Some("default")),
            (ClaudeCode, AcceptEdits, Some("acceptEdits")),
            (ClaudeCode, Plan, Some("plan")),
            (ClaudeCode, AgentDecides, None),
            (OpenCode, Ask, Some("build")),
            (OpenCode, AcceptEdits, Some("build")),
            (OpenCode, Plan, Some("plan")),
            (OpenCode, AgentDecides, None),
            (Silk, Ask, None),
            (Silk, AcceptEdits, None),
            (Silk, Plan, None),
            (Silk, AgentDecides, None),
            (Custom, Ask, Some("default")),
            (Custom, AcceptEdits, Some("acceptEdits")),
            (Custom, Plan, Some("plan")),
            (Custom, AgentDecides, None),
        ];
        for (preset, approval, mode) in expected {
            assert_eq!(mode_of(preset, approval), mode, "{preset:?} {approval:?}");
        }
    }

    #[test]
    fn claude_code_launches_through_npx() {
        let spec = launch(Preset::ClaudeCode, Approval::Ask, "", "", "ANTHROPIC_API_KEY, GH_TOKEN")
            .expect("Claude Code needs no command of its own");
        assert_eq!(spec.command, PathBuf::from("npx"));
        assert_eq!(spec.args, ["-y", "@agentclientprotocol/claude-agent-acp"]);
        assert_eq!(spec.env_passthrough, ["ANTHROPIC_API_KEY", "GH_TOKEN"]);
        assert!(spec.env.is_empty(), "a name is inherited, never a value");
    }

    #[test]
    fn silk_launches_silks_own_acp_server() {
        let spec = launch(Preset::Silk, Approval::Plan, "", "", "GH_TOKEN").expect("Silk needs no command");
        assert_eq!(spec, AgentSpec::silk().passthrough(AgentSpec::names("GH_TOKEN")));
    }

    #[test]
    fn custom_launches_the_command_and_arguments_the_node_names() {
        let spec = launch(Preset::Custom, Approval::Ask, "  codex  ", "acp --flag", "GH_TOKEN")
            .expect("a named command launches");
        assert_eq!(spec.command, PathBuf::from("codex"));
        assert_eq!(spec.args, ["acp", "--flag"]);
        assert_eq!(spec.env_passthrough, ["GH_TOKEN"]);
        let bare = launch(Preset::Custom, Approval::Ask, "codex", "", "").expect("no arguments is fine");
        assert!(bare.args.is_empty());
        assert!(bare.env_passthrough.is_empty());
    }

    #[test]
    fn a_custom_command_that_is_blank_is_refused() {
        for command in ["", "   "] {
            let error = launch(Preset::Custom, Approval::Ask, command, "", "").unwrap_err();
            assert_eq!(error, "Choose the program to start in Command, or pick another agent.");
        }
    }

    #[test]
    fn opencode_gets_its_permissions_unless_the_agent_decides() {
        let ask = json!({"permission": {"edit": "ask", "bash": "ask", "webfetch": "ask"}}).to_string();
        let allow = json!({"permission": {"edit": "allow", "bash": "ask", "webfetch": "ask"}}).to_string();
        let plan = json!({"permission": {"edit": "deny", "bash": "ask", "webfetch": "ask"}}).to_string();
        for (approval, expected) in [
            (Approval::Ask, Some(ask.as_str())),
            (Approval::AcceptEdits, Some(allow.as_str())),
            (Approval::Plan, Some(plan.as_str())),
            (Approval::AgentDecides, None),
        ] {
            let spec = launch(Preset::OpenCode, approval, "", "", "GH_TOKEN")
                .expect("OpenCode needs no command of its own");
            assert_eq!(spec.args, ["acp"], "{approval:?}");
            // Where the program was found depends on this machine, so the test
            // reads only what every answer has in common: its name.
            let name = spec.command.file_name().expect("a program name").to_string_lossy();
            assert!(name.starts_with("opencode"), "{approval:?}: {name}");
            match expected {
                Some(value) => assert_eq!(
                    spec.env.get("OPENCODE_CONFIG_CONTENT").map(String::as_str),
                    Some(value),
                    "{approval:?}"
                ),
                None => assert!(
                    !spec.env.contains_key("OPENCODE_CONFIG_CONTENT"),
                    "{approval:?} sets no variable"
                ),
            }
            assert_eq!(spec.env_passthrough, ["GH_TOKEN"], "{approval:?}");
        }
    }

    #[test]
    fn opencode_on_path_wins_over_the_desktop_app() {
        let root = tempfile::tempdir().expect("a temporary folder");
        let on_path = root.path().join("bin");
        std::fs::create_dir_all(&on_path).expect("a PATH folder");
        std::fs::write(on_path.join("opencode.cmd"), "").expect("an opencode on PATH");
        let local = root.path().join("local");
        let cli = local.join("Programs").join("@opencodedesktop").join("resources");
        std::fs::create_dir_all(&cli).expect("the desktop app's folder");
        std::fs::write(cli.join("opencode-cli.exe"), "").expect("the desktop app's CLI");
        let found = opencode_in(std::slice::from_ref(&on_path), Some(&local));
        assert_eq!(found, PathBuf::from("opencode"), "PATH comes first");
    }

    #[test]
    fn opencode_falls_back_to_the_bare_name() {
        let root = tempfile::tempdir().expect("a temporary folder");
        let empty = root.path().join("empty");
        std::fs::create_dir_all(&empty).expect("an empty PATH folder");
        assert_eq!(opencode_in(std::slice::from_ref(&empty), None), PathBuf::from("opencode"));
        let local = root.path().join("local");
        assert_eq!(
            opencode_in(&[empty], Some(&local)),
            PathBuf::from("opencode"),
            "a desktop folder without the CLI changes nothing"
        );
    }

    #[cfg(windows)]
    #[test]
    fn opencode_falls_back_to_the_desktop_apps_own_cli() {
        let root = tempfile::tempdir().expect("a temporary folder");
        let empty = root.path().join("empty");
        std::fs::create_dir_all(&empty).expect("an empty PATH folder");
        let local = root.path().join("local");
        let cli = local.join("Programs").join("@opencodedesktop").join("resources");
        std::fs::create_dir_all(&cli).expect("the desktop app's folder");
        std::fs::write(cli.join("opencode-cli.exe"), "").expect("the desktop app's CLI");
        assert_eq!(
            opencode_in(&[empty], Some(&local)),
            cli.join("opencode-cli.exe"),
            "the desktop app's own CLI when PATH has none"
        );
    }
}
