// What an edit changed, shown back to the model: the changed lines and a few
// around them, numbered exactly as Read numbers them.
//
// Without it the edit tools answered only "Successfully edited …", so a model
// re-read the file after nearly every edit to see the result and the shifted
// line numbers (12 re-reads out of 122 tool calls in one measured session).

/// Unchanged lines shown before and after each changed region.
const CONTEXT: usize = 3;
/// Most lines shown for one file; a larger change ends with a note.
const MAX_LINES: usize = 60;

/// The changed regions of `after` (versus `before`) with `CONTEXT` lines
/// around them, as `Read` prints lines (`"{n:>w}\t{text}"`), regions separated
/// by `...`. `None` when nothing changed.
pub(crate) fn changed_snippet(before: &str, after: &str) -> Option<String> {
    let before = before.strip_prefix('\u{feff}').unwrap_or(before).replace("\r\n", "\n");
    let after = after.strip_prefix('\u{feff}').unwrap_or(after).replace("\r\n", "\n");
    if before == after {
        return None;
    }
    let lines: Vec<&str> = after.split('\n').collect();
    // A trailing newline yields an empty last element that Read never shows.
    let line_count = if after.ends_with('\n') { lines.len() - 1 } else { lines.len() };

    let diff = similar::TextDiff::from_lines(&before, &after);
    let mut ranges: Vec<(usize, usize)> = Vec::new(); // 0-based, end exclusive, in `after`
    for group in diff.grouped_ops(CONTEXT) {
        let (Some(first), Some(last)) = (group.first(), group.last()) else { continue };
        let start = first.new_range().start;
        let end = last.new_range().end.min(line_count);
        // A pure deletion leaves an empty range: show the lines around it.
        let (start, end) = if start >= end {
            (start.saturating_sub(CONTEXT), (start + CONTEXT).min(line_count))
        } else {
            (start, end)
        };
        if start < end {
            ranges.push((start, end));
        }
    }
    if ranges.is_empty() {
        return Some("(the change removed the end of the file)".to_string());
    }

    let width = format!("{}", ranges.last().map(|r| r.1).unwrap_or(1)).len();
    let mut out = String::new();
    let mut shown = 0usize;
    let mut hidden = 0usize;
    for (k, (start, end)) in ranges.iter().enumerate() {
        if shown >= MAX_LINES {
            hidden += end - start;
            continue;
        }
        if k > 0 {
            out.push_str("...\n");
        }
        for i in *start..*end {
            if shown >= MAX_LINES {
                hidden += end - i;
                break;
            }
            let text = crate::file_read::cut_line(lines[i]);
            out.push_str(&format!("{:>width$}\t{}\n", i + 1, text, width = width));
            shown += 1;
        }
    }
    if hidden > 0 {
        out.push_str(&format!("[{} more changed or nearby lines not shown; Read them if you need them]\n", hidden));
    }
    Some(out)
}

/// The success message of an edit followed by what the file now reads around
/// the change, so the model does not need to read it again.
pub(crate) fn with_snippet(message: String, before: &str, after: &str) -> String {
    match changed_snippet(before, after) {
        Some(snippet) => format!(
            "{}\nThe file now reads (changed lines with {} lines around them, numbered as Read numbers them; no need to read them again):\n{}",
            message, CONTEXT, snippet
        ),
        None => message,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numbered(n: usize) -> String {
        (1..=n).map(|i| format!("line {}\n", i)).collect()
    }

    #[test]
    fn shows_the_changed_line_numbered_with_context() {
        let before = numbered(20);
        let after = before.replace("line 10\n", "changed 10\nadded\n");
        let s = changed_snippet(&before, &after).unwrap();
        assert_eq!(s, " 7\tline 7\n 8\tline 8\n 9\tline 9\n10\tchanged 10\n11\tadded\n12\tline 11\n13\tline 12\n14\tline 13\n");
    }

    #[test]
    fn separate_changes_are_separate_regions() {
        let before = numbered(40);
        let after = before.replace("line 5\n", "five\n").replace("line 35\n", "thirty-five\n");
        let s = changed_snippet(&before, &after).unwrap();
        assert!(s.contains(" 5\tfive\n"), "{s}");
        assert!(s.contains("35\tthirty-five\n"), "{s}");
        assert!(s.contains("...\n"), "{s}");
        assert!(!s.contains("\tline 20\n"), "{s}");
    }

    #[test]
    fn crlf_and_bom_are_ignored_and_deletions_show_their_surroundings() {
        let before = "\u{feff}a\r\nb\r\nc\r\nd\r\n";
        let after = "\u{feff}a\r\nb\r\nd\r\n";
        let s = changed_snippet(before, after).unwrap();
        assert!(s.contains("2\tb\n") && s.contains("3\td\n"), "{s:?}");
        assert!(!s.contains('\r'), "{s:?}");
        assert_eq!(changed_snippet("x\n", "x\r\n"), None);
    }

    #[test]
    fn a_large_change_is_capped_with_a_note() {
        let before = numbered(200);
        let after: String = (1..=200).map(|i| format!("new {}\n", i)).collect();
        let s = changed_snippet(&before, &after).unwrap();
        assert!(s.lines().count() <= MAX_LINES + 1, "{}", s.lines().count());
        assert!(s.contains("more changed or nearby lines not shown"), "{s}");
    }
}
