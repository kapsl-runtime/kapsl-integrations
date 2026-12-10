//! Finding the pack's Python: the operator's override alone, or the pack's
//! own environment next to the adapter and then `python3` on `PATH`, each
//! checked by the adapter's own probe.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// Where Python is looked for, in order. `explicit` (the adapter's
/// `KAPSL_<BACKEND>_PYTHON`) replaces every other candidate.
pub fn candidates(explicit: Option<PathBuf>, adapter_dir: Option<&Path>) -> Vec<PathBuf> {
    if let Some(python) = explicit {
        return vec![python];
    }
    let mut candidates = Vec::new();
    if let Some(dir) = adapter_dir {
        candidates.push(dir.join("python"));
        candidates.push(dir.join("python3"));
        candidates.push(dir.join("../bin/python"));
    }
    candidates.push(PathBuf::from("python3"));
    let mut seen = HashSet::new();
    candidates
        .into_iter()
        .filter(|candidate| seen.insert(candidate.clone()))
        .collect()
}

/// The directory holding the running adapter, where its pack keeps Python.
pub fn adapter_dir() -> Option<PathBuf> {
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
}

/// The first candidate `probe` accepts, with what the probe found; else
/// one `<candidate>: <reason>` line per rejection. Runs Python: call it from
/// a blocking task.
pub fn first_passing<T>(
    candidates: Vec<PathBuf>,
    probe: impl Fn(&Path) -> Result<T, String>,
) -> Result<(PathBuf, T), Vec<String>> {
    let mut failures = Vec::new();
    for candidate in candidates {
        match probe(&candidate) {
            Ok(found) => return Ok((candidate, found)),
            Err(error) => failures.push(format!("{}: {error}", candidate.display())),
        }
    }
    Err(failures)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidates_prefer_the_override_then_the_pack() {
        assert_eq!(
            candidates(Some(PathBuf::from("/opt/py")), Some(Path::new("/pack/bin"))),
            vec![PathBuf::from("/opt/py")]
        );
        let found = candidates(None, Some(Path::new("/pack/bin")));
        assert_eq!(found[0], Path::new("/pack/bin").join("python"));
        assert_eq!(found.last().unwrap(), &PathBuf::from("python3"));
        assert_eq!(candidates(None, None), vec![PathBuf::from("python3")]);
    }

    #[test]
    fn the_first_accepted_candidate_wins_and_rejections_are_kept() {
        let probe = |path: &Path| {
            if path.ends_with("good") {
                Ok(path.to_string_lossy().len())
            } else {
                Err("not certified".to_string())
            }
        };
        let (python, found) = first_passing(
            vec![
                PathBuf::from("bad"),
                PathBuf::from("good"),
                PathBuf::from("later"),
            ],
            probe,
        )
        .unwrap();
        assert_eq!((python, found), (PathBuf::from("good"), 4));
        let failures = first_passing(vec![PathBuf::from("bad")], probe).unwrap_err();
        assert_eq!(failures, vec!["bad: not certified".to_string()]);
    }
}
