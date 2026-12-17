//! Check results: printed as they happen, optionally written as JSON.

use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct Check {
    pub id: String,
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Default, Serialize)]
pub struct Report {
    pub checks: Vec<Check>,
}

impl Report {
    /// Record one check. `Ok` carries a note, `Err` the reason it failed.
    pub fn record(&mut self, id: &str, outcome: Result<String, String>) -> bool {
        let (passed, detail) = match outcome {
            Ok(detail) => (true, detail),
            Err(detail) => (false, detail),
        };
        println!(
            "{}  {id}{}{detail}",
            if passed { "PASS" } else { "FAIL" },
            if detail.is_empty() { "" } else { "  " }
        );
        self.checks.push(Check {
            id: id.to_string(),
            passed,
            detail,
        });
        passed
    }

    pub fn pass(&mut self, id: &str, detail: impl Into<String>) -> bool {
        self.record(id, Ok(detail.into()))
    }

    pub fn fail(&mut self, id: &str, detail: impl Into<String>) -> bool {
        self.record(id, Err(detail.into()))
    }

    pub fn passed(&self) -> bool {
        self.checks.iter().all(|check| check.passed)
    }

    pub fn failed(&self) -> usize {
        self.checks.iter().filter(|check| !check.passed).count()
    }
}
