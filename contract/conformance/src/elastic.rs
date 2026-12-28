//! Elastic memory: a managed pack that declares `elastic_memory`, on an
//! instance whose model package turns it on (CONTRACT.md section 3).

use std::time::{Duration, Instant};

use kapsl_engine_api::{InferenceRequest, MemoryReport};
use kapsl_managed_abi::{Command, ElasticAllocation, Response};

use crate::case::Case;
use crate::managed::{ManagedInstance, ManagedPack};
use crate::manifest::PackManifest;
use crate::report::Report;
use crate::suite::{expect_error, expected_output, ok, total_bytes, Ids, Instance, Kind};

/// How long a waiting request has to show in the memory demand.
const DEMAND_TIMEOUT: Duration = Duration::from_secs(10);

fn smallest(row: &ElasticAllocation) -> usize {
    row.steps[0]
}

fn largest(row: &ElasticAllocation) -> usize {
    row.steps[row.steps.len() - 1]
}

/// The bytes of an elastic allocation in a memory report.
fn bytes_in(report: &MemoryReport, row: &ElasticAllocation) -> Option<usize> {
    report
        .allocations
        .iter()
        .find(|a| a.allocation_id == row.allocation_id && a.domain == row.domain)
        .map(|allocation| allocation.bytes)
}

/// The planned grant with another size for each elastic allocation.
fn grant(
    planned: &MemoryReport,
    rows: &[ElasticAllocation],
    size: impl Fn(&ElasticAllocation) -> usize,
) -> MemoryReport {
    let mut limits = planned.clone();
    for allocation in &mut limits.allocations {
        if let Some(row) = rows
            .iter()
            .find(|r| r.allocation_id == allocation.allocation_id && r.domain == allocation.domain)
        {
            allocation.bytes = size(row);
        }
    }
    limits
}

/// Every elastic allocation was planned at its smallest step and holds it.
fn at_smallest(
    instance: &mut ManagedInstance,
    planned: &MemoryReport,
) -> Result<Vec<ElasticAllocation>, String> {
    let rows = ok(instance.memory_demand())?;
    if !rows.iter().any(|row| row.steps.len() > 1) {
        return Err("the loaded model has no elastic allocation that can grow".into());
    }
    for row in &rows {
        if bytes_in(planned, row) != Some(smallest(row)) {
            return Err(format!(
                "{} was planned with {:?} bytes, its smallest step is {}",
                row.allocation_id,
                bytes_in(planned, row),
                smallest(row)
            ));
        }
    }
    held_at_most(instance, &rows, smallest)?;
    Ok(rows)
}

/// Neither the demand report nor live memory shows more than `size`, and the
/// steps are still the ones the model was loaded with.
fn held_at_most(
    instance: &mut ManagedInstance,
    rows: &[ElasticAllocation],
    size: impl Fn(&ElasticAllocation) -> usize,
) -> Result<String, String> {
    let now = ok(instance.memory_demand())?;
    let live = ok(instance.actual_memory())?;
    if now.len() != rows.len() {
        return Err(format!(
            "{} elastic allocation(s), {} when the model was loaded",
            now.len(),
            rows.len()
        ));
    }
    for row in rows {
        let id = &row.allocation_id;
        let Some(current) = now
            .iter()
            .find(|current| current.allocation_id == *id && current.domain == row.domain)
        else {
            return Err(format!("{id} is missing from the memory demand"));
        };
        if current.steps != row.steps {
            return Err(format!("the steps of {id} changed to {:?}", current.steps));
        }
        let most = size(row);
        if current.held > most {
            return Err(format!(
                "{id} says it holds {} bytes, {most} are granted",
                current.held
            ));
        }
        // An allocation that holds nothing yet may have no row.
        let bytes = bytes_in(&live, row).unwrap_or(0);
        if bytes > most {
            return Err(format!(
                "live memory has {bytes} bytes for {id}, {most} are granted"
            ));
        }
    }
    Ok(format!("live memory {} bytes", total_bytes(&live)))
}

fn serve(instance: &mut ManagedInstance, ids: &mut Ids, case: &Case) -> Result<String, String> {
    expected_output(instance.infer(ids.next(), &case.request), case)
}

/// Grant every elastic allocation its largest step and serve with it. A pack
/// may take the memory only when a request needs it, so send one that does.
fn grow(
    instance: &mut ManagedInstance,
    ids: &mut Ids,
    case: &Case,
    most: &MemoryReport,
) -> Result<(), String> {
    ok(instance.resize(most))?;
    serve(instance, ids, case)?;
    if let Some(request) = &case.elastic_request {
        ok(instance.infer(ids.next(), request))?;
    }
    Ok(())
}

/// A request that does not fit shows as `required`, waits, and is served once
/// the memory it needs is granted. `beside` sends one that fits meanwhile.
fn waits_for_growth(
    instance: &mut ManagedInstance,
    ids: &mut Ids,
    case: &Case,
    request: &InferenceRequest,
    planned: &MemoryReport,
    beside: bool,
) -> Result<String, String> {
    let command = instance.infer_command(ids.next(), request);
    let (call, receiver) = ok(instance.client.send(&command))?;
    let deadline = Instant::now() + DEMAND_TIMEOUT;
    let rows = loop {
        let rows = ok(instance.memory_demand())?;
        if let Ok((_, answer)) = receiver.try_recv() {
            return Err(match answer {
                Response::Error { error } => {
                    format!("the request failed instead of waiting: {}", error.message)
                }
                _ => "the request did not need more than the smallest step".into(),
            });
        }
        if rows.iter().any(|row| row.required > row.held) {
            break rows;
        }
        if Instant::now() > deadline {
            return Err("the request waits, but the demand does not require more memory".into());
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    if beside {
        serve(instance, ids, case).map_err(|error| {
            format!("a request that fits did not go on while another waited: {error}")
        })?;
    }
    ok(instance.resize(&grant(planned, &rows, |row| row.required)))?;
    let response = ok(instance.client.receive(&command, call, &receiver))?;
    ok(instance.result(response))?;
    Ok(format!("served at {} bytes", rows[0].required))
}

/// Requests, a shrink and a demand report overlap, and all of them succeed.
fn overlaps(
    instance: &mut ManagedInstance,
    ids: &mut Ids,
    case: &Case,
    limits: &MemoryReport,
    requests: usize,
) -> Result<String, String> {
    let mut commands: Vec<Command> = (0..requests)
        .map(|_| instance.infer_command(ids.next(), &case.request))
        .collect();
    commands.push(instance.resize_command(limits));
    commands.push(Command::MemoryDemand);
    let sent: Vec<_> = commands
        .iter()
        .map(|command| ok(instance.client.send(command)))
        .collect::<Result<_, _>>()?;
    for (command, (call, receiver)) in commands.iter().zip(sent) {
        instance
            .client
            .receive(command, call, &receiver)
            .map_err(|error| format!("{:?}: {error}", command.method()))?;
    }
    Ok(format!(
        "{requests} request(s), a shrink and a demand report"
    ))
}

fn too_small(
    instance: &mut ManagedInstance,
    rows: &[ElasticAllocation],
    planned: &MemoryReport,
) -> Result<String, String> {
    let before = ok(instance.memory_demand())?;
    let outcome = instance.resize(&grant(planned, rows, |row| smallest(row) - 1));
    match &outcome {
        Err(error) if error.kind != Kind::ResourceExhausted && error.kind != Kind::Protocol => {
            return Err(format!("the resize failed with {error}, not as exhausted"));
        }
        _ => {}
    }
    let message = expect_error(outcome, "a grant below the smallest step")?;
    let after = ok(instance.memory_demand())?;
    for (before, after) in before.iter().zip(&after) {
        if before.held != after.held {
            return Err(format!(
                "{} went from {} to {} bytes although the resize failed",
                before.allocation_id, before.held, after.held
            ));
        }
    }
    Ok(message)
}

pub fn run(pack: &ManagedPack, manifest: &PackManifest, case: &Case, report: &mut Report) {
    let mut instance = match pack.instance(&case.settings, true) {
        Ok(instance) => instance,
        Err(error) => {
            report.fail("elastic.initialize", error.to_string());
            return;
        }
    };
    report.pass("elastic.initialize", "");
    checks(&mut instance, manifest, case, report);
    report.record("elastic.protocol-clean", instance.client.clean());
    report.record("elastic.shutdown", Box::new(instance).shutdown());
}

fn checks(
    instance: &mut ManagedInstance,
    manifest: &PackManifest,
    case: &Case,
    report: &mut Report,
) {
    let mut ids = Ids::new();
    let before = ok(instance.actual_memory()).map(|memory| total_bytes(&memory));
    report.record(
        "elastic.before-load",
        ok(instance.memory_demand()).and_then(|rows| {
            if !rows.is_empty() {
                return Err("the memory demand names allocations without a model".into());
            }
            expect_error(
                instance.resize(&MemoryReport::default()),
                "resizing without a model",
            )
        }),
    );

    let planned = match instance.planned_memory(&case.model) {
        Ok(planned) => planned,
        Err(error) => {
            report.fail("elastic.load", error.to_string());
            return;
        }
    };
    let loaded = ok(instance.load(&case.model, &planned))
        .and_then(|()| at_smallest(instance, &planned))
        .and_then(|rows| serve(instance, &mut ids, case).map(|_| rows));
    let rows = match loaded {
        Ok(rows) => rows,
        Err(error) => {
            report.fail("elastic.load", error);
            return;
        }
    };
    report.pass(
        "elastic.load",
        format!(
            "{} elastic allocation(s), {} bytes in all",
            rows.len(),
            total_bytes(&planned)
        ),
    );

    let concurrent = manifest.capabilities.concurrent_inference;
    if let Some(request) = &case.elastic_request {
        report.record(
            "elastic.waits-for-growth",
            waits_for_growth(instance, &mut ids, case, request, &planned, concurrent),
        );
    }

    let most = grant(&planned, &rows, largest);
    let least = grant(&planned, &rows, smallest);
    report.record(
        "elastic.grow",
        grow(instance, &mut ids, case, &most).and_then(|()| held_at_most(instance, &rows, largest)),
    );
    let requests = if concurrent { 4 } else { 1 };
    report.record(
        "elastic.overlaps-inference",
        overlaps(instance, &mut ids, case, &least, requests),
    );
    report.record(
        "elastic.shrink",
        grow(instance, &mut ids, case, &most)
            .and_then(|()| ok(instance.resize(&least)))
            .and_then(|_| held_at_most(instance, &rows, smallest))
            .and_then(|held| serve(instance, &mut ids, case).map(|_| held)),
    );
    report.record(
        "elastic.too-small-fails",
        too_small(instance, &rows, &planned)
            .and_then(|message| serve(instance, &mut ids, case).map(|_| message)),
    );

    // What a model had grown to does not outlive it.
    report.record(
        "elastic.reload",
        grow(instance, &mut ids, case, &most)
            .and_then(|()| ok(instance.unload()))
            .and_then(|()| {
                let after = total_bytes(&ok(instance.actual_memory())?);
                let before = before?;
                if after > before {
                    return Err(format!(
                        "{after} bytes still live after unload; {before} before load"
                    ));
                }
                ok(instance.load(&case.model, &planned))
            })
            .and_then(|()| at_smallest(instance, &planned))
            .and_then(|_| serve(instance, &mut ids, case))
            .and_then(|_| ok(instance.unload()))
            .map(|()| "loads again at the smallest step".into()),
    );
}
