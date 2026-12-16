//! The shared wire fixture against kapsl-managed-abi.
//!
//! Every frame in `tests/wire/frames.json` must be exactly what the ABI
//! crate reads and writes. The Python base package is checked against the
//! same file (`python/tests/test_wire.py`), so the two implementations
//! cannot drift apart without one of the two tests failing.

use std::collections::BTreeSet;
use std::io::Cursor;

use kapsl_managed_adapter::kapsl_managed_abi::{
    read_frame, write_frame, Command, Envelope, InstanceIdentity, Response,
};
use serde_json::Value;

const FRAMES: &str = include_str!("wire/frames.json");

fn frames() -> Value {
    serde_json::from_str(FRAMES).expect("frames.json is JSON")
}

#[test]
fn commands_round_trip_through_the_abi() {
    let frames = frames();
    let commands = frames["commands"].as_array().expect("commands");
    let mut methods = BTreeSet::new();
    for frame in commands {
        let envelope: Envelope<Command> = serde_json::from_value(frame.clone())
            .unwrap_or_else(|error| panic!("{frame}: {error}"));
        envelope
            .validate()
            .unwrap_or_else(|error| panic!("{frame}: {error}"));
        envelope
            .body
            .validate()
            .unwrap_or_else(|error| panic!("{frame}: {error}"));
        methods.insert(envelope.body.method());
        assert_eq!(&serde_json::to_value(&envelope).unwrap(), frame);
    }
    assert_eq!(methods.len(), 20, "the fixture covers every method");
}

#[test]
fn responses_round_trip_through_the_abi() {
    let frames = frames();
    let owner: InstanceIdentity = serde_json::from_value(frames["owner"].clone()).expect("owner");
    let responses = frames["responses"].as_object().expect("responses");
    let mut kinds = BTreeSet::new();
    for (name, body) in responses {
        let response: Response =
            serde_json::from_value(body.clone()).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(&serde_json::to_value(&response).unwrap(), body, "{name}");
        kinds.insert(body["kind"].as_str().expect("kind").to_string());

        // And through the bounded codec, as a frame on the wire.
        let mut wire = Vec::new();
        write_frame(&mut wire, &Envelope::new(owner.clone(), 9, response))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let read: Envelope<Response> = read_frame(&mut Cursor::new(wire))
            .unwrap_or_else(|error| panic!("{name}: {error}"))
            .expect("one frame");
        assert_eq!(&serde_json::to_value(&read.body).unwrap(), body, "{name}");
    }
    // Every response kind but kv_topology, which the Python side passes
    // through as the KV contract's own JSON.
    assert_eq!(kinds.len(), 15, "{kinds:?}");
}
