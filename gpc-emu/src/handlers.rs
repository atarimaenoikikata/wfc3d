use std::collections::HashMap;
use std::io;
use std::path::Path;
use std::process::Command;

/// Reproduce gpc64io's `def_handlers`: run `cpp` on the header and extract
/// `const unsigned int event_<name> = <line>;` entries.
pub fn parse_handlers_file(path: &Path) -> io::Result<HashMap<String, u64>> {
    let out = Command::new("cpp").arg(path).output()?;
    if !out.status.success() {
        return Err(io::Error::other(format!(
            "cpp failed on {}: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    let text = String::from_utf8_lossy(&out.stdout);
    Ok(parse_handlers_text(&text))
}

pub fn parse_handlers_text(text: &str) -> HashMap<String, u64> {
    let mut map = HashMap::new();
    for line in text.lines() {
        let Some(pos) = line.find("const unsigned int event_") else {
            continue;
        };
        let rest = &line[pos + "const unsigned int event_".len()..];
        let name: String = rest
            .chars()
            .take_while(|c| !c.is_whitespace() && *c != '=')
            .collect();
        let Some(eq) = rest.find('=') else {
            continue;
        };
        let after = rest[eq + 1..].trim_start();
        let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
        if name.is_empty() || digits.is_empty() {
            continue;
        }
        if let Ok(id) = digits.parse::<u64>() {
            map.insert(name, id);
        }
    }
    map
}
