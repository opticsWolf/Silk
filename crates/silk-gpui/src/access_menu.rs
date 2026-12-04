// Copyright (c) 2026 opticsWolf
// SPDX-License-Identifier: AGPL-3.0-only

//! `AgentAccessMenu` (§16.2): the context-menu contribution that says what
//! agents may do with a node, and does it (`widgets/agent_access_menu.py`).
//!
//! It is a menu, not a control: `weave-silk` adds these entries to a node's
//! context menu, and an entry's action becomes a
//! [`ParamCallback`](crate::backend::ParamCallback)-shaped write or a
//! `node.set` on the node's `agent_access` parameter. Both are here:
//!
//! * [`AgentAccessMenu::entries`] is what a menu draws -- a label, whether it
//!   is ticked now, and the access it would set;
//! * [`AgentAccessMenu::value_for`] is the parameter value an entry writes, so
//!   the host needs no table of its own;
//! * [`AgentAccessMenu::menu`] is the whole thing as a Lace `Menu`, for a
//!   panel that opens one directly.
//!
//! The four entries are Python's: let agents read, let agents write, let them
//! do both, and let them do neither. `Execute` is not among them: a node an
//! agent may run is a grant, which the Grant Manager owns and a human signs --
//! a context menu is too cheap a place to hand out execution.

use gpui_kit::{AnyElement, App, ElementId, IntoElement, SharedString, Window};
use lace_widgets::controls::{Menu, MenuAction, MenuEntry, MenuNav};
use serde_json::{Value as J, json};

/// What an entry grants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AgentAccess {
    /// Agents may read the node's value.
    Read,
    /// Agents may write it.
    Write,
    /// Both.
    ReadWrite,
    /// Neither: the node is the human's.
    None,
}

impl AgentAccess {
    /// Every access, in the menu's order.
    pub const ALL: [AgentAccess; 4] =
        [AgentAccess::Read, AgentAccess::Write, AgentAccess::ReadWrite, AgentAccess::None];

    /// The menu entry's label.
    pub fn label(self) -> &'static str {
        match self {
            AgentAccess::Read => "Let agents read this node",
            AgentAccess::Write => "Let agents write this node",
            AgentAccess::ReadWrite => "Let agents read and write this node",
            AgentAccess::None => "Let no agent touch this node",
        }
    }

    /// The value a node's `agent_access` parameter takes ("rw", "r", "w",
    /// "none").
    pub fn value(self) -> &'static str {
        match self {
            AgentAccess::Read => "r",
            AgentAccess::Write => "w",
            AgentAccess::ReadWrite => "rw",
            AgentAccess::None => "none",
        }
    }

    /// The access a parameter value names.
    pub fn parse(value: &str) -> Option<AgentAccess> {
        Some(match value {
            "r" | "read" => AgentAccess::Read,
            "w" | "write" => AgentAccess::Write,
            "rw" | "readwrite" | "read+write" => AgentAccess::ReadWrite,
            "none" | "" => AgentAccess::None,
            _ => return None,
        })
    }
}

/// One entry: its label, its access and whether it is ticked now.
#[derive(Clone, Debug, PartialEq)]
pub struct AccessEntry {
    /// What the menu says.
    pub label: String,
    /// What it would set.
    pub access: AgentAccess,
    /// Whether the node has it now (the tick).
    pub checked: bool,
}

/// The context menu of one node's agent access.
#[derive(Clone, Debug, PartialEq)]
pub struct AgentAccessMenu {
    /// The node.
    pub uid: String,
    /// What it allows now.
    pub current: AgentAccess,
    /// The menu's state, which a Lace `Menu` needs to draw.
    nav: MenuNav,
}

impl AgentAccessMenu {
    /// The menu of node *uid*, whose `agent_access` parameter is *current*.
    pub fn new(uid: impl Into<String>, current: impl AsRef<str>) -> Self {
        let current = AgentAccess::parse(current.as_ref()).unwrap_or(AgentAccess::None);
        Self { uid: uid.into(), current, nav: MenuNav::new() }
    }

    /// The node.
    pub fn uid(&self) -> &str {
        &self.uid
    }

    /// What the node allows now.
    pub fn current(&self) -> AgentAccess {
        self.current
    }

    /// The entries a menu draws, in order.
    pub fn entries(&self) -> Vec<AccessEntry> {
        AgentAccess::ALL
            .iter()
            .map(|access| AccessEntry {
                label: access.label().to_string(),
                access: *access,
                checked: *access == self.current,
            })
            .collect()
    }

    /// The entries as Lace's own menu items.
    pub fn menu_entries(&self) -> Vec<MenuEntry> {
        AgentAccess::ALL
            .iter()
            .map(|access| {
                let action = MenuAction::new(access.label()).checked(*access == self.current);
                MenuEntry::action(action)
            })
            .collect()
    }

    /// The parameter value an access writes: `{"agent_access": "rw"}`, which is
    /// what `ExtensionHost::set_param` takes for the node's own parameter.
    pub fn value_for(&self, access: AgentAccess) -> J {
        json!({"agent_access": access.value()})
    }

    /// The whole node parameter a menu write is, for a host that logs it.
    pub fn write(&self, access: AgentAccess) -> J {
        json!({"node": self.uid, "agent_access": access.value()})
    }

    /// The access an activated menu path names: `None` when the path is not
    /// one of the four.
    pub fn access_at(&self, path: &[usize]) -> Option<AgentAccess> {
        match path {
            [index] => AgentAccess::ALL.get(*index).copied(),
            _ => None,
        }
    }

    /// The menu itself, as a Lace `Menu`; *activate* is called with the access
    /// a human chose, and the menu state lives in this value.
    pub fn menu(
        &self,
        id: &'static str,
        activate: impl Fn(AgentAccess, &mut Window, &mut App) + 'static,
    ) -> AnyElement {
        let menu = self.clone();
        Menu::new(ElementId::Name(SharedString::from(id)), self.menu_entries(), self.nav.clone())
            .on_activate(move |path, window, cx| {
                let Some(access) = menu.access_at(path) else { return };
                activate(access, window, cx);
            })
            .into_any_element()
    }
}

/// The `silk.agent_access` parameter name a node carries.
pub const PARAM: &str = "agent_access";
