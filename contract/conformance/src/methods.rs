//! The contract's method table (CONTRACT.md section 2) against the two
//! transports.
//!
//! The contract promises the same methods on either transport. These tests
//! hold it to that: a method added to the native table or to the managed
//! protocol fails here until the table gives it a row, for both transports
//! or as a named exception of one.

use std::collections::BTreeSet;

use kapsl_backend_abi::KapslBackendApiV1;
use kapsl_managed_abi::Method;

const CONTRACT: &str = include_str!("../../CONTRACT.md");
const TABLE_HEADER: &str = "| Method | Required | Native table field | Managed command |";

/// How the *Required* column marks a method that one transport does not have.
const MANAGED_ONLY: &str = "managed only";
const NATIVE_ONLY: &str = "native only";

/// The methods of `kapsl-managed-v1`.
///
/// The `match` is exhaustive on purpose: a method added to
/// `kapsl-managed-abi` does not compile here until it is added to the list.
macro_rules! managed_methods {
    ($($variant:ident),* $(,)?) => {
        const MANAGED_METHODS: &[Method] = &[$(Method::$variant),*];
        const _: fn(Method) = |method| match method {
            $(Method::$variant => {})*
        };
    };
}

managed_methods!(
    Describe,
    Initialize,
    PlannedMemory,
    Load,
    PlannedRequestMemory,
    Infer,
    InferBatch,
    InferStream,
    Cancel,
    ActualMemory,
    MemoryDemand,
    ResizeMemory,
    Metrics,
    ModelInfo,
    BatchingPolicy,
    KvCapabilities,
    KvTopology,
    Health,
    Unload,
    Shutdown,
);

/// The fields of the native table `kapsl_backend_v1`: its methods, and the
/// fields that are no methods (the header, and the calls that hand a result's
/// memory back to the pack).
///
/// The pattern has no `..` on purpose: a field appended to the table does not
/// compile here until it is put in one of the two lists.
macro_rules! native_table {
    (
        no_methods: [$($other:ident),* $(,)?],
        methods: [$($method:ident),* $(,)?] $(,)?
    ) => {
        const NATIVE_METHODS: &[&str] = &[$(stringify!($method)),*];
        const _: fn(&KapslBackendApiV1) = |table| {
            let KapslBackendApiV1 { $($other: _,)* $($method: _,)* } = table;
        };
    };
}

native_table!(
    no_methods: [
        magic,
        abi_version,
        struct_size,
        wire_format,
        capabilities,
        release_result,
        release_batch_result,
        free_buffer,
    ],
    methods: [
        describe,
        initialize,
        planned_memory,
        load_model,
        planned_request_memory,
        infer,
        infer_batch,
        infer_stream,
        cancel,
        actual_memory,
        metrics,
        model_info,
        kv_capabilities,
        kv_topology,
        batching_policy,
        health_check,
        unload,
        shutdown,
    ],
);

/// One row of the contract's method table.
struct Row {
    required: String,
    native: Vec<String>,
    managed: Vec<String>,
}

/// The names a table cell gives in backticks. A cell that says `none` in
/// plain words gives no name.
fn names(cell: &str) -> Vec<String> {
    cell.split('`')
        .skip(1)
        .step_by(2)
        .map(str::to_string)
        .collect()
}

fn rows() -> Vec<Row> {
    let rows: Vec<Row> = CONTRACT
        .lines()
        .skip_while(|line| line.trim() != TABLE_HEADER)
        .skip(2)
        .take_while(|line| line.starts_with('|'))
        .map(|line| {
            let cells: Vec<&str> = line
                .trim()
                .trim_matches('|')
                .split('|')
                .map(str::trim)
                .collect();
            assert_eq!(cells.len(), 4, "row `{line}` of the method table");
            Row {
                required: cells[1].to_string(),
                native: names(cells[2]),
                managed: names(cells[3]),
            }
        })
        .collect();
    assert!(!rows.is_empty(), "CONTRACT.md has no method table");
    rows
}

/// The command name of a managed method, as it goes over the wire.
fn managed_command(method: Method) -> String {
    serde_json::to_value(method)
        .ok()
        .and_then(|name| name.as_str().map(str::to_string))
        .expect("a managed method serializes as its command name")
}

#[test]
fn every_managed_method_has_a_row() {
    let table: BTreeSet<String> = rows().into_iter().flat_map(|row| row.managed).collect();
    let protocol: BTreeSet<String> = MANAGED_METHODS
        .iter()
        .map(|method| managed_command(*method))
        .collect();
    assert_eq!(table, protocol);
}

#[test]
fn every_native_method_has_a_row() {
    let table: BTreeSet<String> = rows().into_iter().flat_map(|row| row.native).collect();
    let native: BTreeSet<String> = NATIVE_METHODS
        .iter()
        .map(|field| (*field).to_string())
        .collect();
    assert_eq!(table, native);
}

#[test]
fn a_method_of_one_transport_only_says_so() {
    for row in rows() {
        let Row {
            required,
            native,
            managed,
        } = row;
        if required.contains(MANAGED_ONLY) {
            assert!(
                native.is_empty() && !managed.is_empty(),
                "{managed:?} is marked `{MANAGED_ONLY}` but the row names {native:?} \
                 for the native table"
            );
        } else if required.contains(NATIVE_ONLY) {
            assert!(
                managed.is_empty() && !native.is_empty(),
                "{native:?} is marked `{NATIVE_ONLY}` but the row names {managed:?} \
                 for the managed transport"
            );
        } else {
            assert_eq!(
                native.len(),
                managed.len(),
                "the row of {native:?} / {managed:?} names a method on one transport only; \
                 give it on both, or mark it `{MANAGED_ONLY}` or `{NATIVE_ONLY}` with the reason"
            );
        }
    }
}
