//! `kapsl-conformance`: check a backend pack against the Kapsl backend
//! contract (`contract/CONTRACT.md`) without an engine and without a GPU.
//!
//! ```text
//! kapsl-conformance --manifest <signed manifest JSON> --root <pack directory>
//!                   --case <case JSON> [--json <report path>]
//! ```
//!
//! Exit status: 0 when every check passed, 1 when one failed, 2 on bad
//! arguments, 3 when a pack call hung.

mod case;
mod container;
mod elastic;
mod managed;
mod manifest;
#[cfg(test)]
mod methods;
mod native;
mod report;
mod suite;
mod watchdog;

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use case::Case;
use manifest::PackManifest;
use report::Report;

const USAGE: &str = "usage: kapsl-conformance --manifest <manifest.json> --root <pack dir> --case <case.json> [--json <report.json>]";

/// No single pack call may take longer than this.
const CALL_LIMIT: Duration = Duration::from_secs(120);

struct Arguments {
    manifest: PathBuf,
    root: PathBuf,
    case: PathBuf,
    json: Option<PathBuf>,
}

fn arguments() -> Result<Arguments, String> {
    let mut manifest = None;
    let mut root = None;
    let mut case = None;
    let mut json = None;
    let mut words = std::env::args_os().skip(1);
    while let Some(word) = words.next() {
        let slot = match word.to_str() {
            Some("--manifest") => &mut manifest,
            Some("--root") => &mut root,
            Some("--case") => &mut case,
            Some("--json") => &mut json,
            _ => return Err(format!("unknown argument {}", word.to_string_lossy())),
        };
        *slot = Some(PathBuf::from(
            words.next().ok_or("an option is missing its value")?,
        ));
    }
    Ok(Arguments {
        manifest: manifest.ok_or("--manifest is required")?,
        root: root.ok_or("--root is required")?,
        case: case.ok_or("--case is required")?,
        json,
    })
}

fn run(arguments: &Arguments, report: &mut Report) -> Result<(), String> {
    let manifest = PackManifest::load(&arguments.manifest)?;
    let case = Case::load(&arguments.case)?;
    println!(
        "pack {} {} {} ({}, {})",
        manifest.backend,
        manifest.profile,
        manifest.pack_version,
        manifest.adapter_abi,
        manifest.execution_mode
    );
    manifest::check_files(&manifest, &arguments.root, report);
    manifest::check_payload(&manifest, &arguments.root, report);
    if manifest.is_native() {
        if let Some(pack) = native::open(&manifest, &arguments.root, &case, report) {
            suite::run(&pack, &manifest, &case, report);
        }
    } else if manifest.is_managed() {
        if let Some(pack) = managed::open(&manifest, &arguments.root, &case, report) {
            suite::run(&pack, &manifest, &case, report);
            if manifest.capabilities.elastic_memory {
                elastic::run(&pack, &manifest, &case, report);
            }
            if manifest.container.is_some() {
                managed::stop_during_request(&pack, &case, report);
            }
        }
    } else {
        report.fail(
            "transport",
            format!(
                "adapter_abi `{}` with execution_mode `{}` is neither kapsl-backend-v1/native nor kapsl-managed-v1/managed",
                manifest.adapter_abi, manifest.execution_mode
            ),
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let arguments = match arguments() {
        Ok(arguments) => arguments,
        Err(error) => {
            eprintln!("{error}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    watchdog::start(CALL_LIMIT);
    let mut report = Report::default();
    if let Err(error) = run(&arguments, &mut report) {
        eprintln!("{error}");
        return ExitCode::from(2);
    }
    if let Some(path) = &arguments.json {
        let json = serde_json::to_vec_pretty(&report).expect("the report serializes");
        if let Err(error) = std::fs::write(path, json) {
            eprintln!("write {}: {error}", path.display());
            return ExitCode::from(2);
        }
    }
    let total = report.checks.len();
    if report.passed() {
        println!("conformance: all {total} checks passed");
        ExitCode::SUCCESS
    } else {
        println!("conformance: {} of {total} checks failed", report.failed());
        ExitCode::from(1)
    }
}
