// Re-reads of lines the model already has: a Read result loses the runs of
// lines that the live history already shows, unchanged, for the same file.
//
// A local model re-read the same file in small pieces (30 reads of one file in
// 122 tool calls), filling its context and triggering compactions, after
// which it read again. The check runs against the history the model is about
// to see, so it holds by construction: a compaction or a cleared tool result
// removes the lines from the history and they are returned again; an edited
// line has a new text and is returned; a sub-agent has its own history.

use std::collections::{HashMap, HashSet};

use claurst_core::types::{ContentBlock, Message, ToolResultContent};

/// Shortest run of already-seen lines replaced by a marker: shorter runs cost
/// less than the marker and keep the result readable.
const MIN_RUN: usize = 6;

/// Tools whose results show numbered file lines (`"{n:>w}\t{text}"`).
fn shows_numbered_lines(tool: &str) -> bool {
    tool == claurst_core::constants::TOOL_NAME_FILE_READ || tool == claurst_core::constants::TOOL_NAME_FILE_EDIT
}

fn same_file(a: &str, b: &str) -> bool {
    let norm = |p: &str| {
        let p = p.trim().replace('\\', "/");
        if cfg!(windows) { p.to_lowercase() } else { p }
    };
    norm(a) == norm(b)
}

/// `(number, text)` of a numbered line, as Read and the edit snippet print it.
fn numbered(line: &str) -> Option<(usize, &str)> {
    let (n, text) = line.split_once('\t')?;
    Some((n.trim_start().parse().ok()?, text))
}

/// The numbered lines of `file_path` that the history shows in Read and Edit results.
fn seen_lines(messages: &[Message], file_path: &str) -> HashSet<(usize, String)> {
    let mut calls: HashMap<&str, bool> = HashMap::new(); // tool_use id → about this file
    let mut seen = HashSet::new();
    for message in messages {
        let claurst_core::types::MessageContent::Blocks(blocks) = &message.content else { continue };
        for block in blocks {
            match block {
                ContentBlock::ToolUse { id, name, input, .. } => {
                    let path = input.get("file_path").and_then(|p| p.as_str()).unwrap_or("");
                    calls.insert(id.as_str(), shows_numbered_lines(name) && same_file(path, file_path));
                }
                ContentBlock::ToolResult { tool_use_id, content, is_error } => {
                    if is_error == &Some(true) || !calls.get(tool_use_id.as_str()).copied().unwrap_or(false) {
                        continue;
                    }
                    let texts: Vec<&str> = match content {
                        ToolResultContent::Text(t) => vec![t.as_str()],
                        ToolResultContent::Blocks(bs) => bs
                            .iter()
                            .filter_map(|b| if let ContentBlock::Text { text } = b { Some(text.as_str()) } else { None })
                            .collect(),
                    };
                    for line in texts.iter().flat_map(|t| t.lines()) {
                        if let Some((n, text)) = numbered(line) {
                            seen.insert((n, text.to_string()));
                        }
                    }
                }
                _ => {}
            }
        }
    }
    seen
}

/// A successful Read result with the lines the history already shows removed
/// (see [`elide_seen_lines`]); other tools and errors are left as they are.
pub(crate) fn trim_reread(tool: &str, input: &serde_json::Value, result: &mut claurst_tools::ToolResult, messages: &[Message]) {
    if result.is_error || tool != claurst_core::constants::TOOL_NAME_FILE_READ {
        return;
    }
    let Some(path) = input.get("file_path").and_then(|p| p.as_str()) else { return };
    result.content = elide_seen_lines(&result.content, path, messages);
}

/// `output` of a Read of `file_path`, with each run of at least [`MIN_RUN`]
/// lines that `messages` already shows unchanged replaced by one marker line.
/// Returned unchanged when nothing qualifies.
pub(crate) fn elide_seen_lines(output: &str, file_path: &str, messages: &[Message]) -> String {
    let lines: Vec<&str> = output.split_inclusive('\n').collect();
    let total = lines.iter().filter(|l| numbered(l.trim_end_matches(['\n', '\r'])).is_some()).count();
    if total < MIN_RUN {
        return output.to_string();
    }
    let seen = seen_lines(messages, file_path);
    if seen.is_empty() {
        return output.to_string();
    }
    let is_seen = |l: &str| numbered(l.trim_end_matches(['\n', '\r'])).is_some_and(|(n, t)| seen.contains(&(n, t.to_string())));

    let mut out = String::with_capacity(output.len());
    let mut elided = 0usize;
    let mut i = 0;
    while i < lines.len() {
        if !is_seen(lines[i]) {
            out.push_str(lines[i]);
            i += 1;
            continue;
        }
        let start = i;
        while i < lines.len() && is_seen(lines[i]) {
            i += 1;
        }
        if i - start < MIN_RUN {
            lines[start..i].iter().for_each(|l| out.push_str(l));
            continue;
        }
        let first = numbered(lines[start].trim_end_matches(['\n', '\r'])).map(|(n, _)| n).unwrap_or(0);
        let last = numbered(lines[i - 1].trim_end_matches(['\n', '\r'])).map(|(n, _)| n).unwrap_or(0);
        out.push_str(&format!(
            "[lines {first}-{last}: unchanged and already shown above in this conversation; not repeated]\n"
        ));
        elided += i - start;
    }
    if elided == 0 {
        return output.to_string();
    }
    if elided == total {
        return format!(
            "{}(Every line of this range is unchanged and already shown above in this conversation: use what you already have instead of reading it again.)\n",
            out
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn read_turn(id: &str, path: &str, result: &str) -> Vec<Message> {
        vec![
            Message::assistant_blocks(vec![ContentBlock::ToolUse {
                id: id.into(),
                name: "Read".into(),
                input: json!({ "file_path": path }),
                thought_signature: None,
            }]),
            Message::user_blocks(vec![ContentBlock::ToolResult {
                tool_use_id: id.into(),
                content: ToolResultContent::Text(result.into()),
                is_error: None,
            }]),
        ]
    }

    fn page(from: usize, to: usize, word: &str) -> String {
        let w = format!("{}", to).len();
        (from..=to).map(|i| format!("{:>w$}\t{} {}\n", i, word, i, w = w)).collect()
    }

    #[test]
    fn a_range_already_shown_unchanged_is_not_repeated() {
        let history = read_turn("r1", "/p/ui.rs", &page(1, 40, "code"));
        let out = elide_seen_lines(&page(10, 30, "code"), "/p/ui.rs", &history);
        assert!(out.starts_with("[lines 10-30: unchanged and already shown above"), "{out}");
        assert!(out.contains("use what you already have"), "{out}");
        assert!(!out.contains("\tcode 15"), "{out}");
    }

    #[test]
    fn only_the_new_lines_are_returned_and_changed_lines_come_back() {
        let history = read_turn("r1", "/p/ui.rs", &page(1, 20, "code"));
        // Lines 1-20 seen; 21-30 new; line 5 changed since.
        let mut now = page(1, 30, "code");
        now = now.replace(" 5\tcode 5\n", " 5\tedited 5\n");
        let out = elide_seen_lines(&now, "/p/ui.rs", &history);
        assert!(out.contains(" 5\tedited 5\n"), "{out}");
        assert!(out.contains("[lines 6-20: unchanged"), "{out}");
        assert!(out.contains("21\tcode 21\n") && out.contains("30\tcode 30\n"), "{out}");
        // Lines 1-4: a run shorter than MIN_RUN stays.
        assert!(out.contains(" 1\tcode 1\n"), "{out}");
        assert!(!out.contains("use what you already have"), "{out}");
    }

    #[test]
    fn another_file_a_failed_read_or_an_empty_history_change_nothing() {
        let other = read_turn("r1", "/p/other.rs", &page(1, 40, "code"));
        let text = page(1, 40, "code");
        assert_eq!(elide_seen_lines(&text, "/p/ui.rs", &other), text);
        assert_eq!(elide_seen_lines(&text, "/p/ui.rs", &[]), text);
        let mut failed = read_turn("r1", "/p/ui.rs", &page(1, 40, "code"));
        if let claurst_core::types::MessageContent::Blocks(b) = &mut failed[1].content {
            if let ContentBlock::ToolResult { is_error, .. } = &mut b[0] {
                *is_error = Some(true);
            }
        }
        assert_eq!(elide_seen_lines(&text, "/p/ui.rs", &failed), text);
    }

    #[test]
    fn an_edit_snippet_counts_as_seen() {
        let history = vec![
            Message::assistant_blocks(vec![ContentBlock::ToolUse {
                id: "e1".into(),
                name: "Edit".into(),
                input: json!({ "file_path": "/p/ui.rs", "old_string": "a", "new_string": "b" }),
                thought_signature: None,
            }]),
            Message::user_blocks(vec![ContentBlock::ToolResult {
                tool_use_id: "e1".into(),
                content: ToolResultContent::Text(format!("Successfully edited /p/ui.rs (1 replacement).\nThe file now reads …:\n{}", page(7, 14, "code"))),
                is_error: None,
            }]),
        ];
        let out = elide_seen_lines(&page(7, 14, "code"), "/p/ui.rs", &history);
        assert!(out.starts_with("[lines 7-14: unchanged"), "{out}");
    }
}
