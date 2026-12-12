use super::*;
use std::ptr;

mod pack_settings;
mod task_parity;

const IDENTITY_EMBED_ONNX: &[u8] = &[
    0x08, 0x09, 0x3a, 0x8e, 0x01, 0x0a, 0x25, 0x0a, 0x06, 0x68, 0x69, 0x64, 0x64, 0x65, 0x6e, 0x12,
    0x11, 0x6c, 0x61, 0x73, 0x74, 0x5f, 0x68, 0x69, 0x64, 0x64, 0x65, 0x6e, 0x5f, 0x73, 0x74, 0x61,
    0x74, 0x65, 0x22, 0x08, 0x49, 0x64, 0x65, 0x6e, 0x74, 0x69, 0x74, 0x79, 0x12, 0x0e, 0x69, 0x64,
    0x65, 0x6e, 0x74, 0x69, 0x74, 0x79, 0x5f, 0x65, 0x6d, 0x62, 0x65, 0x64, 0x5a, 0x24, 0x0a, 0x06,
    0x68, 0x69, 0x64, 0x64, 0x65, 0x6e, 0x12, 0x1a, 0x0a, 0x18, 0x08, 0x01, 0x12, 0x14, 0x0a, 0x07,
    0x12, 0x05, 0x62, 0x61, 0x74, 0x63, 0x68, 0x0a, 0x05, 0x12, 0x03, 0x73, 0x65, 0x71, 0x0a, 0x02,
    0x08, 0x02, 0x62, 0x2f, 0x0a, 0x11, 0x6c, 0x61, 0x73, 0x74, 0x5f, 0x68, 0x69, 0x64, 0x64, 0x65,
    0x6e, 0x5f, 0x73, 0x74, 0x61, 0x74, 0x65, 0x12, 0x1a, 0x0a, 0x18, 0x08, 0x01, 0x12, 0x14, 0x0a,
    0x07, 0x12, 0x05, 0x62, 0x61, 0x74, 0x63, 0x68, 0x0a, 0x05, 0x12, 0x03, 0x73, 0x65, 0x71, 0x0a,
    0x02, 0x08, 0x02, 0x42, 0x04, 0x0a, 0x00, 0x10, 0x0d,
];

fn identity_onnx(shape: &[u64]) -> Vec<u8> {
    let mut tensor_shape = Vec::new();
    for dimension in shape {
        append_bytes(&mut tensor_shape, 1, &varint_field(1, *dimension));
    }
    let mut tensor_type = varint_field(1, 1); // TensorProto.FLOAT
    append_bytes(&mut tensor_type, 2, &tensor_shape);
    let mut value_type = Vec::new();
    append_bytes(&mut value_type, 1, &tensor_type);

    let value_info = |name: &[u8]| {
        let mut value = Vec::new();
        append_bytes(&mut value, 1, name);
        append_bytes(&mut value, 2, &value_type);
        value
    };
    let mut node = Vec::new();
    append_bytes(&mut node, 1, b"input");
    append_bytes(&mut node, 2, b"output");
    append_bytes(&mut node, 4, b"Identity");
    let mut graph = Vec::new();
    append_bytes(&mut graph, 1, &node);
    append_bytes(&mut graph, 2, b"identity");
    append_bytes(&mut graph, 11, &value_info(b"input"));
    append_bytes(&mut graph, 12, &value_info(b"output"));

    let mut model = varint_field(1, 9);
    append_bytes(&mut model, 7, &graph);
    let mut opset = Vec::new();
    append_bytes(&mut opset, 1, b"");
    opset.extend(varint_field(2, 13));
    append_bytes(&mut model, 8, &opset);
    model
}

fn one_hot_generation_onnx() -> Vec<u8> {
    include_bytes!("../tests/fixtures/generation/generation.onnx").to_vec()
}

fn one_hot_generation_with_sequence_length(sequence_length: Option<u64>) -> Vec<u8> {
    let dimension = |value: Option<u64>, parameter: Option<&[u8]>| {
        let mut dimension = Vec::new();
        if let Some(value) = value {
            dimension.extend(varint_field(1, value));
        }
        if let Some(parameter) = parameter {
            append_bytes(&mut dimension, 2, parameter);
        }
        dimension
    };
    let value_info = |name: &[u8], dtype: u64, dimensions: Vec<Vec<u8>>| {
        let mut shape = Vec::new();
        for dimension in dimensions {
            append_bytes(&mut shape, 1, &dimension);
        }
        let mut tensor_type = varint_field(1, dtype);
        append_bytes(&mut tensor_type, 2, &shape);
        let mut value_type = Vec::new();
        append_bytes(&mut value_type, 1, &tensor_type);
        let mut value = Vec::new();
        append_bytes(&mut value, 1, name);
        append_bytes(&mut value, 2, &value_type);
        value
    };
    let initializer = |name: &[u8], dtype: u64, dimensions: &[u64], raw: &[u8]| {
        let mut tensor = Vec::new();
        if !dimensions.is_empty() {
            let mut packed = Vec::new();
            for dimension in dimensions {
                append_varint(&mut packed, *dimension);
            }
            append_bytes(&mut tensor, 1, &packed);
        }
        tensor.extend(varint_field(2, dtype));
        append_bytes(&mut tensor, 8, name);
        append_bytes(&mut tensor, 9, raw);
        tensor
    };

    let mut node = Vec::new();
    for input in [b"input_ids".as_slice(), b"depth", b"values"] {
        append_bytes(&mut node, 1, input);
    }
    append_bytes(&mut node, 2, b"logits");
    append_bytes(&mut node, 4, b"OneHot");

    let mut graph = Vec::new();
    append_bytes(&mut graph, 1, &node);
    append_bytes(&mut graph, 2, b"one-hot-generation");
    append_bytes(
        &mut graph,
        5,
        &initializer(b"depth", 7, &[], &2_i64.to_le_bytes()),
    );
    let values = [0.0_f32, 10.0_f32]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    append_bytes(&mut graph, 5, &initializer(b"values", 1, &[2], &values));
    append_bytes(
        &mut graph,
        11,
        &value_info(
            b"input_ids",
            7,
            vec![
                dimension(None, Some(b"batch")),
                dimension(
                    sequence_length,
                    sequence_length.is_none().then_some(b"sequence"),
                ),
            ],
        ),
    );
    append_bytes(
        &mut graph,
        12,
        &value_info(
            b"logits",
            1,
            vec![
                dimension(None, Some(b"batch")),
                dimension(None, Some(b"sequence")),
                dimension(Some(2), None),
            ],
        ),
    );

    let mut model = varint_field(1, 9);
    append_bytes(&mut model, 7, &graph);
    let mut opset = Vec::new();
    append_bytes(&mut opset, 1, b"");
    opset.extend(varint_field(2, 13));
    append_bytes(&mut model, 8, &opset);
    model
}

fn varint_field(field: u64, value: u64) -> Vec<u8> {
    let mut output = Vec::new();
    append_varint(&mut output, field << 3);
    append_varint(&mut output, value);
    output
}

fn append_bytes(output: &mut Vec<u8>, field: u64, value: &[u8]) {
    append_varint(output, (field << 3) | 2);
    append_varint(output, value.len() as u64);
    output.extend_from_slice(value);
}

fn append_varint(output: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        output.push((value as u8 & 0x7f) | 0x80);
        value >>= 7;
    }
    output.push(value as u8);
}

#[derive(Default)]
struct StreamCapture {
    request_ids: Vec<u64>,
    chunks: Vec<Vec<u8>>,
}

unsafe extern "C" fn capture_stream_chunk(
    user_data: *mut c_void,
    request_id: u64,
    result: *const KapslInferenceResultV1,
) -> i32 {
    if user_data.is_null() || result.is_null() {
        return KAPSL_STATUS_INVALID_ARGUMENT;
    }
    // SAFETY: the test retains the capture and the adapter borrows one result
    // for the duration of this callback.
    let capture = unsafe { &mut *user_data.cast::<StreamCapture>() };
    let result = unsafe { &*result };
    if result.output_count != 1 || result.outputs.is_null() {
        return KAPSL_STATUS_BACKEND_ERROR;
    }
    // SAFETY: the adapter retains the output and its bytes for this callback.
    let output = unsafe { &*result.outputs };
    if output.tensor.byte_len > 0 && output.tensor.data.is_null() {
        return KAPSL_STATUS_BACKEND_ERROR;
    }
    let bytes = if output.tensor.byte_len == 0 {
        Vec::new()
    } else {
        unsafe {
            std::slice::from_raw_parts(
                output.tensor.data.cast::<u8>(),
                output.tensor.byte_len as usize,
            )
        }
        .to_vec()
    };
    capture.request_ids.push(request_id);
    capture.chunks.push(bytes);
    KAPSL_STATUS_OK
}

unsafe extern "C" fn capture_one_stream_chunk_then_cancel(
    user_data: *mut c_void,
    request_id: u64,
    result: *const KapslInferenceResultV1,
) -> i32 {
    let status = unsafe { capture_stream_chunk(user_data, request_id, result) };
    if status == KAPSL_STATUS_OK {
        KAPSL_STATUS_CANCELLED
    } else {
        status
    }
}

struct HookCancelCapture {
    stream: StreamCapture,
    handle: *mut c_void,
    cancel: KapslBackendCancelFn,
}

unsafe extern "C" fn capture_one_stream_chunk_then_call_cancel_hook(
    user_data: *mut c_void,
    request_id: u64,
    result: *const KapslInferenceResultV1,
) -> i32 {
    if user_data.is_null() {
        return KAPSL_STATUS_INVALID_ARGUMENT;
    }
    // SAFETY: the test retains this callback context until infer_stream returns.
    let capture = unsafe { &mut *user_data.cast::<HookCancelCapture>() };
    // SAFETY: the nested capture and borrowed result remain live for this call.
    let status = unsafe {
        capture_stream_chunk(
            (&mut capture.stream as *mut StreamCapture).cast(),
            request_id,
            result,
        )
    };
    if status != KAPSL_STATUS_OK {
        return status;
    }
    // SAFETY: the adapter handle remains active and this is its published
    // request-ID cancellation hook.
    unsafe { (capture.cancel)(capture.handle, request_id) }
}

#[test]
fn api_table_is_backend_abi_v1_compatible() {
    // SAFETY: the exported entrypoint returns a process-lifetime static table.
    let api = unsafe { &*kapsl_backend_v1() };
    assert!(api.is_compatible());
    assert!(api.has_required_functions());
    assert!(api.capabilities_are_consistent());
    assert_eq!(api.capabilities, CAPABILITIES);
    assert!(api.capabilities & KAPSL_BACKEND_CAP_BATCHING != 0);
    assert!(api.capabilities & KAPSL_BACKEND_CAP_CANCELLATION != 0);
    assert!(api.capabilities & KAPSL_BACKEND_CAP_CONCURRENT_INFERENCE != 0);
    assert!(api.capabilities & KAPSL_BACKEND_CAP_STREAMING != 0);
    assert!(api.infer_batch.is_some());
    assert!(api.infer_stream.is_some());
    assert!(api.cancel.is_some());
    assert!(api.release_batch_result.is_some());
}

#[test]
fn descriptor_is_backend_neutral_and_released_by_the_pack() {
    let api = api();
    let mut descriptor = KapslOwnedBuffer::empty();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: output buffers are writable for the duration of the call.
    let status = unsafe { api.describe.expect("describe")(&mut descriptor, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    let bytes = take_buffer(api, descriptor);
    let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(value["backend"], "onnx");
    assert_eq!(value["runtime"], "onnxruntime");
    assert_eq!(value["runtime_version"], "1.23.2");
    assert_eq!(value["binding"], "ort");
    assert_eq!(value["binding_version"], "2.0.0-rc.11");
    assert_eq!(value["schema_version"], KAPSL_BACKEND_DESCRIPTOR_SCHEMA_V1);
    assert_eq!(value["phase"], "stable-pack-qualification");
    assert_eq!(value["cancellation"], "ort-run-termination");
    assert_eq!(value["streaming"], "abi-v1-borrowed-chunks");
    assert_eq!(value["profiles"], serde_json::json!(["cpu"]));
    assert_eq!(
        value["build_profiles"],
        serde_json::json!(["cpu", "cuda12", "tensorrt10"])
    );
    assert_eq!(
        value["tasks"],
        serde_json::json!([
            "forward",
            "embed",
            "classify",
            "detect",
            "transcribe",
            "generate"
        ])
    );
    assert_eq!(value["formats"], serde_json::json!(["onnx"]));
    assert_eq!(value["generation"]["cpu"], true);
    assert_eq!(value["generation"]["accelerator"], false);
    assert!(value["generation"]["allocation_scope"].is_null());
    assert_eq!(
        value["preprocessing"],
        serde_json::json!(["tensor", "vision", "audio"])
    );
    assert_eq!(value["governed_device_memory"], false);
}

#[test]
fn initialization_rejects_incoherent_manifests_and_accepts_cpu_generation() {
    let api = api();
    let invalid = InitFixture::with_manifest(
        0,
        1,
        serde_json::json!({
            "project_name": "invalid",
            "framework": "onnx",
            "version": "0.1.0",
            "created_at": "2026-09-01T00:00:00Z",
            "model_file": "invalid.onnx",
            "format": "onnx",
            "model_type": "opaque",
            "task": "classify"
        }),
    );
    let mut handle = ptr::null_mut();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: fixture storage outlives this synchronous initialization call.
    let status =
        unsafe { api.initialize.expect("initialize")(&invalid.config, &mut handle, &mut error) };
    assert_eq!(status, KAPSL_STATUS_INVALID_ARGUMENT);
    assert!(handle.is_null());
    assert!(take_error(api, error).contains("not valid for model_type"));

    let generation = InitFixture::with_task(0, 1, "generate", "causal-lm", None);
    let mut error = KapslOwnedBuffer::empty();
    let status =
        unsafe { api.initialize.expect("initialize")(&generation.config, &mut handle, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    assert!(!handle.is_null());
    let policy: serde_json::Value =
        json_report(api, api.batching_policy.expect("batching policy"), handle);
    assert_eq!(policy["mode"], "continuous");
    assert_eq!(policy["max_requests"], 1);
    assert_eq!(policy["self_batches"], true);
    assert_eq!(policy["supports_priority"], true);
    // SAFETY: initialization returned this live handle.
    unsafe { api.shutdown.expect("shutdown")(handle) };
    handle = ptr::null_mut();

    let unknown_preprocessing = InitFixture::with_task(
        0,
        1,
        "forward",
        "opaque",
        Some(serde_json::json!({"preprocess": {"kind": "video"}})),
    );
    let mut error = KapslOwnedBuffer::empty();
    let status = unsafe {
        api.initialize.expect("initialize")(&unknown_preprocessing.config, &mut handle, &mut error)
    };
    assert_eq!(status, KAPSL_STATUS_INVALID_ARGUMENT);
    assert!(handle.is_null());
    assert!(take_error(api, error).contains("unknown metadata.preprocess kind"));

    let generation_preprocessing = InitFixture::with_task(
        0,
        1,
        "generate",
        "causal-lm",
        Some(serde_json::json!({"preprocess": {"kind": "vision"}})),
    );
    let mut error = KapslOwnedBuffer::empty();
    let status = unsafe {
        api.initialize.expect("initialize")(
            &generation_preprocessing.config,
            &mut handle,
            &mut error,
        )
    };
    assert_eq!(status, KAPSL_STATUS_INVALID_ARGUMENT);
    assert!(handle.is_null());
    assert!(take_error(api, error).contains("accepts UTF-8 prompts"));
}

#[test]
fn cpu_adapter_rejects_governed_device_configuration() {
    let fixture = InitFixture::new(1);
    let api = api();
    let mut handle = ptr::null_mut();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: fixture storage outlives this synchronous initialization call.
    let status =
        unsafe { api.initialize.expect("initialize")(&fixture.config, &mut handle, &mut error) };
    assert_eq!(status, KAPSL_STATUS_INVALID_ARGUMENT);
    assert!(handle.is_null());
    assert!(take_error(api, error).contains("governed device memory"));
}

#[test]
fn cancellation_rejects_a_request_id_the_adapter_has_never_seen() {
    let fixture = InitFixture::new(0);
    let api = api();
    let mut handle = ptr::null_mut();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: fixture storage outlives initialization.
    let status =
        unsafe { api.initialize.expect("initialize")(&fixture.config, &mut handle, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));

    // SAFETY: the initialized handle remains live through the cancel call.
    let status = unsafe { api.cancel.expect("cancel")(handle, 9_999) };
    unsafe { api.shutdown.expect("shutdown")(handle) };
    assert_ne!(status, KAPSL_STATUS_OK, "request 9999 was never submitted");
}

#[test]
fn real_ort_vision_preprocessing_runs_through_abi() {
    let api = api();
    let fixture = InitFixture::with_task(
        0,
        1,
        "forward",
        "opaque",
        Some(serde_json::json!({
            "preprocess": {
                "kind": "vision",
                "width": 2,
                "height": 1,
                "resize": "stretch",
                "layout": "nchw",
                "scale": 1.0
            }
        })),
    );
    let mut handle = ptr::null_mut();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: fixture storage outlives initialization.
    let status =
        unsafe { api.initialize.expect("initialize")(&fixture.config, &mut handle, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));

    let model_path = fixture.root.path().join("identity-vision.onnx");
    std::fs::write(&model_path, identity_onnx(&[1, 3, 1, 2])).unwrap();
    let model_text = model_path.to_str().unwrap().as_bytes();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: handle and model path storage remain live.
    let status = unsafe {
        api.load_model.expect("load")(handle, KapslSlice::from_bytes(model_text), &mut error)
    };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));

    let image = image::RgbImage::from_fn(2, 1, |x, _| {
        if x == 0 {
            image::Rgb([255, 0, 0])
        } else {
            image::Rgb([0, 255, 0])
        }
    });
    let mut encoded = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(image)
        .write_to(&mut encoded, image::ImageFormat::Png)
        .unwrap();
    let encoded = encoded.into_inner();
    let shape = [encoded.len() as i64];
    let input = tensor_view("input", KAPSL_DTYPE_U8, &shape, &encoded);
    let request = KapslInferenceRequestV1 {
        struct_size: std::mem::size_of::<KapslInferenceRequestV1>() as u32,
        wire_format: KAPSL_BACKEND_WIRE_FORMAT_TENSORS_V1,
        request_id: 9,
        inputs: &input,
        input_count: 1,
        reserved: 0,
        metadata_json: KapslSlice::empty(),
        cancellation_context: ptr::null_mut(),
        is_cancelled: None,
    };
    let mut result = KapslInferenceResultV1::empty();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: request and result storage remain live for synchronous inference.
    let status = unsafe { api.infer.expect("infer")(handle, &request, &mut result, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    // SAFETY: adapter result storage remains live until release_result.
    let output = unsafe { &*result.outputs };
    let output_shape =
        unsafe { std::slice::from_raw_parts(output.tensor.shape, output.tensor.rank as usize) };
    let output_data = unsafe {
        std::slice::from_raw_parts(
            output.tensor.data.cast::<u8>(),
            output.tensor.byte_len as usize,
        )
    };
    let values = output_data
        .chunks_exact(4)
        .map(|bytes| f32::from_ne_bytes(bytes.try_into().unwrap()))
        .collect::<Vec<_>>();
    assert_eq!(output_shape, [1, 3, 1, 2]);
    assert_eq!(values, [255.0, 0.0, 0.0, 255.0, 0.0, 0.0]);
    // SAFETY: these are the matching one-time lifecycle operations.
    unsafe {
        api.release_result.expect("release")(handle, &mut result);
        api.shutdown.expect("shutdown")(handle);
    }
}

#[test]
fn preprocessing_model_contract_mismatch_rolls_back_load() {
    let api = api();
    let fixture = InitFixture::with_task(
        0,
        1,
        "forward",
        "opaque",
        Some(serde_json::json!({
            "preprocess": {"kind": "vision", "width": 2, "height": 1}
        })),
    );
    let mut handle = ptr::null_mut();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: fixture storage outlives initialization.
    let status =
        unsafe { api.initialize.expect("initialize")(&fixture.config, &mut handle, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));

    let model_path = fixture.root.path().join("wrong-rank.onnx");
    std::fs::write(&model_path, IDENTITY_EMBED_ONNX).unwrap();
    let model_text = model_path.to_str().unwrap().as_bytes();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: handle and model path storage remain live.
    let status = unsafe {
        api.load_model.expect("load")(handle, KapslSlice::from_bytes(model_text), &mut error)
    };
    assert_eq!(status, KAPSL_STATUS_INVALID_ARGUMENT);
    assert!(take_error(api, error).contains("emits shape"));
    assert_unloaded_stateless_model_info(api, handle);
    let memory: MemoryReport = json_report(api, api.actual_memory.expect("memory"), handle);
    assert!(memory.allocations.is_empty());
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: the handle remains valid after the transactional load failure.
    let status = unsafe { api.health_check.expect("health")(handle, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    // SAFETY: shutdown consumes the adapter after the failed load.
    unsafe { api.shutdown.expect("shutdown")(handle) };
}

#[test]
fn real_ort_audio_preprocessing_runs_through_abi_and_is_memory_planned() {
    let api = api();
    let fixture = InitFixture::with_task(
        0,
        1,
        "forward",
        "opaque",
        Some(serde_json::json!({
            "preprocess": {
                "kind": "audio",
                "sample_rate": 16000,
                "n_fft": 4,
                "hop_length": 2,
                "n_mels": 2,
                "f_min": 0.0,
                "f_max": 8000.0,
                "log": "none",
                "center": false,
                "layout": "time_mel"
            }
        })),
    );
    let mut handle = ptr::null_mut();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: fixture storage outlives initialization.
    let status =
        unsafe { api.initialize.expect("initialize")(&fixture.config, &mut handle, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));

    let model_path = fixture.root.path().join("identity-audio.onnx");
    std::fs::write(&model_path, IDENTITY_EMBED_ONNX).unwrap();
    let model_text = model_path.to_str().unwrap().as_bytes();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: handle and model path storage remain live.
    let status = unsafe {
        api.load_model.expect("load")(handle, KapslSlice::from_bytes(model_text), &mut error)
    };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    let resident: MemoryReport = json_report(api, api.actual_memory.expect("memory"), handle);
    assert!(resident.allocations.iter().any(|allocation| allocation
        .allocation_id
        .ends_with(":preprocessor")
        && allocation.bytes > 0));

    let shape = [6_i64];
    let input_bytes = [1.0_f32, 0.5, 0.0, -0.5, -1.0, 0.0]
        .iter()
        .flat_map(|sample| sample.to_ne_bytes())
        .collect::<Vec<_>>();
    let input = tensor_view("input", KAPSL_DTYPE_F32, &shape, &input_bytes);
    let request = KapslInferenceRequestV1 {
        struct_size: std::mem::size_of::<KapslInferenceRequestV1>() as u32,
        wire_format: KAPSL_BACKEND_WIRE_FORMAT_TENSORS_V1,
        request_id: 8,
        inputs: &input,
        input_count: 1,
        reserved: 0,
        metadata_json: KapslSlice::empty(),
        cancellation_context: ptr::null_mut(),
        is_cancelled: None,
    };

    let mut memory = KapslOwnedBuffer::empty();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: request storage remains live for the synchronous report.
    let status = unsafe {
        api.planned_request_memory.expect("request memory")(
            handle,
            &request,
            &mut memory,
            &mut error,
        )
    };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    let memory: MemoryReport = serde_json::from_slice(&take_buffer(api, memory)).unwrap();
    assert!(memory.allocations[0].bytes > input_bytes.len());

    let mut result = KapslInferenceResultV1::empty();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: request and output storage remain live for synchronous inference.
    let status = unsafe { api.infer.expect("infer")(handle, &request, &mut result, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    // SAFETY: adapter result storage remains live until release_result.
    let output = unsafe { &*result.outputs };
    let output_shape =
        unsafe { std::slice::from_raw_parts(output.tensor.shape, output.tensor.rank as usize) };
    let output_data = unsafe {
        std::slice::from_raw_parts(
            output.tensor.data.cast::<u8>(),
            output.tensor.byte_len as usize,
        )
    };
    assert_eq!(output_shape, [1, 2, 2]);
    assert_eq!(output_data.len(), 4 * std::mem::size_of::<f32>());
    assert!(output_data
        .chunks_exact(4)
        .map(|bytes| f32::from_ne_bytes(bytes.try_into().unwrap()))
        .all(f32::is_finite));
    // SAFETY: this is the matching one-time result release.
    unsafe { api.release_result.expect("release")(handle, &mut result) };

    let batch_shapes = [[6_i64], [6_i64]];
    let batch_data = [
        input_bytes,
        [0.0_f32, 0.25, 0.5, 0.75, 1.0, 0.0]
            .iter()
            .flat_map(|sample| sample.to_ne_bytes())
            .collect::<Vec<_>>(),
    ];
    let batch_inputs = std::array::from_fn::<_, 2, _>(|index| {
        tensor_view(
            "input",
            KAPSL_DTYPE_F32,
            &batch_shapes[index],
            &batch_data[index],
        )
    });
    let batch_requests = std::array::from_fn::<_, 2, _>(|index| KapslInferenceRequestV1 {
        struct_size: std::mem::size_of::<KapslInferenceRequestV1>() as u32,
        wire_format: KAPSL_BACKEND_WIRE_FORMAT_TENSORS_V1,
        request_id: 80 + index as u64,
        inputs: &batch_inputs[index],
        input_count: 1,
        reserved: 0,
        metadata_json: KapslSlice::empty(),
        cancellation_context: ptr::null_mut(),
        is_cancelled: None,
    });
    let batch = KapslInferenceBatchV1 {
        struct_size: std::mem::size_of::<KapslInferenceBatchV1>() as u32,
        request_count: batch_requests.len() as u32,
        requests: batch_requests.as_ptr(),
    };
    let mut batch_result = KapslInferenceBatchResultV1::empty();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: every batch input remains live through synchronous inference.
    let status = unsafe {
        api.infer_batch.expect("infer batch")(handle, &batch, &mut batch_result, &mut error)
    };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    assert_eq!(batch_result.result_count, 2);
    // SAFETY: batch result storage remains live until its matching release.
    let outputs = unsafe { std::slice::from_raw_parts(batch_result.results, 2) };
    for output in outputs {
        let tensor = unsafe { &*output.outputs };
        let shape =
            unsafe { std::slice::from_raw_parts(tensor.tensor.shape, tensor.tensor.rank as usize) };
        assert_eq!(shape, [1, 2, 2]);
    }
    // SAFETY: this is the matching one-time batch release.
    unsafe { api.release_batch_result.expect("release batch")(handle, &mut batch_result) };
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: the handle remains live through unload and the report below.
    let status = unsafe { api.unload.expect("unload")(handle, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    let after_unload: MemoryReport = json_report(api, api.actual_memory.expect("memory"), handle);
    assert_eq!(after_unload.allocations.len(), 1);
    assert!(after_unload.allocations[0]
        .allocation_id
        .ends_with(":preprocessor"));
    // SAFETY: shutdown consumes the remaining adapter state.
    unsafe { api.shutdown.expect("shutdown")(handle) };
}

#[test]
fn real_ort_cpu_session_round_trips_borrowed_tensor_views() {
    let api = api();
    let fixture = InitFixture::new(0);
    let mut handle = ptr::null_mut();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: fixture storage outlives initialization.
    let status =
        unsafe { api.initialize.expect("initialize")(&fixture.config, &mut handle, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    assert!(!handle.is_null());

    let model_path = fixture.root.path().join("identity.onnx");
    std::fs::write(&model_path, IDENTITY_EMBED_ONNX).unwrap();
    let model_text = model_path.to_str().unwrap().as_bytes();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: handle and model path storage are live.
    let status = unsafe {
        api.load_model.expect("load")(handle, KapslSlice::from_bytes(model_text), &mut error)
    };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));

    let shape = [1_i64, 2, 2];
    let values = [1.0_f32, 2.0, 3.0, 4.0];
    let input_bytes = values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect::<Vec<_>>();
    let input = KapslNamedTensorViewV1 {
        struct_size: std::mem::size_of::<KapslNamedTensorViewV1>() as u32,
        reserved: 0,
        name: KapslSlice::from_bytes(b"input"),
        tensor: KapslTensorViewV1 {
            struct_size: std::mem::size_of::<KapslTensorViewV1>() as u32,
            dtype: KAPSL_DTYPE_F32,
            memory_kind: KAPSL_MEMORY_HOST,
            flags: KAPSL_TENSOR_FLAG_CONTIGUOUS | KAPSL_TENSOR_FLAG_READ_ONLY,
            device_id: -1,
            rank: shape.len() as u32,
            shape: shape.as_ptr(),
            strides: ptr::null(),
            data: input_bytes.as_ptr().cast(),
            byte_len: input_bytes.len() as u64,
        },
    };
    let request = KapslInferenceRequestV1 {
        struct_size: std::mem::size_of::<KapslInferenceRequestV1>() as u32,
        wire_format: KAPSL_BACKEND_WIRE_FORMAT_TENSORS_V1,
        request_id: 7,
        inputs: &input,
        input_count: 1,
        reserved: 0,
        metadata_json: KapslSlice::empty(),
        cancellation_context: ptr::null_mut(),
        is_cancelled: None,
    };
    let mut result = KapslInferenceResultV1::empty();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: all request storage remains live through synchronous inference.
    let status = unsafe { api.infer.expect("infer")(handle, &request, &mut result, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    assert_eq!(result.output_count, 1);
    assert!(!result.outputs.is_null());
    // SAFETY: result storage remains adapter-owned until release_result.
    let output = unsafe { &*result.outputs };
    assert_eq!(output.tensor.dtype, KAPSL_DTYPE_F32);
    assert_eq!(output.tensor.rank, 3);
    // SAFETY: output shape and data are retained by owner_context.
    let output_shape = unsafe { std::slice::from_raw_parts(output.tensor.shape, 3) };
    let output_data = unsafe {
        std::slice::from_raw_parts(
            output.tensor.data.cast::<u8>(),
            output.tensor.byte_len as usize,
        )
    };
    assert_eq!(output_shape, shape);
    assert_eq!(output_data, input_bytes);
    // SAFETY: release, unload, and shutdown each consume their matching live state.
    unsafe {
        api.release_result.expect("release result")(handle, &mut result);
    }
    assert!(result.owner_context.is_null());

    let mut capture = StreamCapture::default();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: request and callback storage remain live until the synchronous
    // stream function returns; the callback copies its borrowed chunk.
    let status = unsafe {
        api.infer_stream.expect("infer stream")(
            handle,
            &request,
            (&mut capture as *mut StreamCapture).cast(),
            Some(capture_stream_chunk),
            &mut error,
        )
    };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    assert_eq!(capture.request_ids, vec![7]);
    assert_eq!(capture.chunks, vec![input_bytes.clone()]);

    let mut capture = HookCancelCapture {
        stream: StreamCapture::default(),
        handle,
        cancel: api.cancel.unwrap(),
    };
    let mut error = KapslOwnedBuffer::empty();
    let status = unsafe {
        api.infer_stream.unwrap()(
            handle,
            &request,
            (&mut capture as *mut HookCancelCapture).cast(),
            Some(capture_one_stream_chunk_then_call_cancel_hook),
            &mut error,
        )
    };
    assert_eq!(status, KAPSL_STATUS_CANCELLED, "{}", take_error(api, error));
    assert!(take_error(api, error).contains("cancelled during streaming"));
    assert_eq!(capture.stream.request_ids, [7]);

    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: handle remains live until shutdown below.
    let status = unsafe { api.unload.expect("unload")(handle, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    unsafe { api.shutdown.expect("shutdown")(handle) };
}

/// Manual diagnostic only: the same fixed MatMul graph as the Linux bridge
/// comparison, called directly through the adapter ABI without the engine.
#[test]
#[ignore = "manual CPU timing diagnostic; no performance qualification gates"]
fn profile_cpu_adapter_without_engine() {
    unsafe extern "C" fn print_log(_context: *mut c_void, _level: u32, message: KapslSlice) {
        // SAFETY: the synchronous log callback borrows the adapter's message.
        let bytes = unsafe { std::slice::from_raw_parts(message.ptr, message.len) };
        println!("{}", String::from_utf8_lossy(bytes));
    }
    let api = api();
    let mut fixture = InitFixture::with_peak_concurrency(0, 4);
    fixture._host.log = Some(print_log);
    let model = fixture.root.path().join("profile-matmul.onnx");
    std::fs::write(
        &model,
        include_bytes!("../tests/fixtures/profile-matmul.onnx"),
    )
    .unwrap();
    let model_text = model.to_str().unwrap();
    let mut handle = ptr::null_mut();
    let mut error = KapslOwnedBuffer::empty();
    let started = Instant::now();
    // SAFETY: all fixture storage remains live until terminal shutdown below.
    let status = unsafe { api.initialize.unwrap()(&fixture.config, &mut handle, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    let status = unsafe {
        api.load_model.unwrap()(
            handle,
            KapslSlice::from_bytes(model_text.as_bytes()),
            &mut error,
        )
    };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    println!(
        "KAPSL_ADAPTER_CPU_LOAD_SECONDS {}",
        started.elapsed().as_secs_f64()
    );
    let shape = [1_i64, 4];
    let bytes = [1.0_f32, 2.0, 3.0, 4.0]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect::<Vec<_>>();
    let expected = [2.0_f32, 4.0, 6.0, 8.0]
        .into_iter()
        .flat_map(f32::to_ne_bytes)
        .collect::<Vec<_>>();
    let input = tensor_view("input", KAPSL_DTYPE_F32, &shape, &bytes);
    let mut request = KapslInferenceRequestV1 {
        struct_size: std::mem::size_of::<KapslInferenceRequestV1>() as u32,
        wire_format: KAPSL_BACKEND_WIRE_FORMAT_TENSORS_V1,
        request_id: 0,
        inputs: &input,
        input_count: 1,
        reserved: 0,
        metadata_json: KapslSlice::empty(),
        cancellation_context: ptr::null_mut(),
        is_cancelled: None,
    };
    let mut next_id = 1;
    let mut run = || {
        request.request_id = next_id;
        next_id += 1;
        let mut output = KapslInferenceResultV1::empty();
        let mut error = KapslOwnedBuffer::empty();
        let started = Instant::now();
        // SAFETY: request/result storage remains live through inference/release.
        let status = unsafe { api.infer.unwrap()(handle, &request, &mut output, &mut error) };
        assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
        assert_eq!(output.output_count, 1);
        let tensor = unsafe { &(*output.outputs).tensor };
        let actual = unsafe {
            std::slice::from_raw_parts(tensor.data.cast::<u8>(), tensor.byte_len as usize)
        };
        assert_eq!(actual, expected);
        unsafe { api.release_result.unwrap()(handle, &mut output) };
        started.elapsed().as_nanos() as u64
    };
    for _ in 0..40 {
        run();
    }
    for trial in 1..=3 {
        let started = Instant::now();
        let latencies_ns = (0..1000).map(|_| run()).collect::<Vec<_>>();
        println!(
            "KAPSL_ADAPTER_CPU_TRIAL {}",
            serde_json::json!({
                "trial": trial, "requests": 1000, "concurrency": 1,
                "duration_seconds": started.elapsed().as_secs_f64(),
                "latencies_ns": latencies_ns,
            })
        );
        std::thread::sleep(std::time::Duration::from_millis(250));
    }
    let mut error = KapslOwnedBuffer::empty();
    let status = unsafe { api.unload.unwrap()(handle, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    unsafe { api.shutdown.unwrap()(handle) };
}

#[test]
fn real_ort_cpu_generation_streams_utf8_deltas_through_abi_v1() {
    let api = api();
    let fixture = InitFixture::with_task(0, 1, "generate", "causal-lm", None);
    let mut handle = ptr::null_mut();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: fixture storage outlives initialization.
    let status =
        unsafe { api.initialize.expect("initialize")(&fixture.config, &mut handle, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));

    assert_generation_model_info(api, handle);
    let model_path = write_generation_fixture(fixture.root.path(), &one_hot_generation_onnx());

    let model_text = model_path.to_str().unwrap().as_bytes();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: handle and model-path storage remain live for the load call.
    let status = unsafe {
        api.load_model.expect("load")(handle, KapslSlice::from_bytes(model_text), &mut error)
    };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));

    generation_success_and_lifecycle(api, handle, model_text);
}

#[test]
fn generation_execution_failure_is_an_abi_error_after_partial_output_and_recovers_on_reload() {
    let api = api();
    let fixture = InitFixture::with_task(0, 1, "generate", "causal-lm", None);
    let mut handle = ptr::null_mut();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: the fixture and handle storage remain live for initialization.
    let status =
        unsafe { api.initialize.expect("initialize")(&fixture.config, &mut handle, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));

    // Prefill of one token succeeds. The next decode uses two tokens, which
    // the fixed input dimension rejects inside ORT after one real output.
    let model_path = write_generation_fixture(
        fixture.root.path(),
        &one_hot_generation_with_sequence_length(Some(1)),
    );
    let model_text = model_path.to_str().unwrap().as_bytes();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: path storage and handle remain live for the synchronous call.
    let status = unsafe {
        api.load_model.expect("load")(handle, KapslSlice::from_bytes(model_text), &mut error)
    };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));

    let prompt = b"hello";
    let shape = [1_i64, prompt.len() as i64];
    let input = tensor_view("input", KAPSL_DTYPE_UTF8, &shape, prompt);
    for (request_id, streaming) in [(51, true), (52, false)] {
        let metadata = serde_json::to_vec(&serde_json::json!({
            "session_id": format!("failing-generation-{request_id}"),
            "metadata": {"max_new_tokens": 2, "temperature": 0.0}
        }))
        .unwrap();
        let request = KapslInferenceRequestV1 {
            struct_size: std::mem::size_of::<KapslInferenceRequestV1>() as u32,
            wire_format: KAPSL_BACKEND_WIRE_FORMAT_TENSORS_V1,
            request_id,
            inputs: &input,
            input_count: 1,
            reserved: 0,
            metadata_json: KapslSlice::from_bytes(&metadata),
            cancellation_context: ptr::null_mut(),
            is_cancelled: None,
        };
        let mut error = KapslOwnedBuffer::empty();
        let status = if streaming {
            let mut capture = StreamCapture::default();
            // SAFETY: callback and request storage outlive this synchronous call.
            let status = unsafe {
                api.infer_stream.expect("infer stream")(
                    handle,
                    &request,
                    (&mut capture as *mut StreamCapture).cast(),
                    Some(capture_stream_chunk),
                    &mut error,
                )
            };
            assert_eq!(capture.request_ids, [request_id]);
            assert_eq!(capture.chunks.concat(), b"hello");
            status
        } else {
            let mut result = KapslInferenceResultV1::empty();
            // SAFETY: all request/output storage remains live for inference.
            let status =
                unsafe { api.infer.expect("infer")(handle, &request, &mut result, &mut error) };
            assert_eq!(result.output_count, 0);
            assert!(result.owner_context.is_null());
            status
        };
        assert_eq!(status, KAPSL_STATUS_BACKEND_ERROR);
        let message = take_error(api, error);
        assert!(message.contains("Expected: 1"), "{message}");
    }

    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: unload drains the failed model before replacing its file.
    let status = unsafe { api.unload.expect("unload")(handle, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    std::fs::write(&model_path, one_hot_generation_onnx()).unwrap();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: the original adapter and borrowed model path are still live.
    let status = unsafe {
        api.load_model.expect("reload")(handle, KapslSlice::from_bytes(model_text), &mut error)
    };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    generation_success_and_lifecycle(api, handle, model_text);
}

#[test]
fn generation_load_and_reload_reject_missing_model_profiles_before_provider_execution() {
    use kapsl_engine_api::Engine;
    use kapsl_llm::llm_backend::LLMBackend;
    use std::sync::Arc;

    // Keep the normal shared CPU environment live. No CUDA/TensorRT provider
    // may be invoked: profile selection must fail before provider registration.
    let _environment = OrtBackend::new_cpu(OrtTuning::default()).unwrap();
    let root = tempfile::tempdir().unwrap();
    let model = write_generation_fixture(root.path(), b"not an ONNX graph");
    let metadata = serde_yaml::from_str(
        r#"
ort:
  tensorrt:
    version: 1
    models:
      other/generation.onnx:
        - min: {input_ids: [1, 1]}
          opt: {input_ids: [1, 1]}
          max: {input_ids: [1, 16]}
"#,
    )
    .unwrap();
    let profiles =
        crate::tensorrt_profiles::GenerationProfiles::from_metadata(Some(&metadata)).unwrap();
    let configurator = crate::generation_session::GenerationSessionConfigurator::new(
        Arc::new(profiles),
        root.path(),
        2,
    )
    .unwrap();
    let mut engine = LLMBackend::with_device("tensorrt".into(), 2)
        .with_onnx_session_configurator(Arc::new(configurator));
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    for _ in 0..2 {
        let error = runtime.block_on(engine.load(&model)).unwrap_err();
        assert!(
            error.to_string().contains(
                "no explicit TensorRT generation profiles for model file generation.onnx"
            ),
            "{error}"
        );
        engine.unload();
    }
}

fn write_generation_fixture(root: &std::path::Path, model: &[u8]) -> std::path::PathBuf {
    let model_path = root.join("generation.onnx");
    std::fs::write(&model_path, model).unwrap();
    std::fs::write(
        root.join("tokenizer.json"),
        include_bytes!("../tests/fixtures/generation/tokenizer.json"),
    )
    .unwrap();
    std::fs::write(
        root.join("generation_config.json"),
        include_bytes!("../tests/fixtures/generation/generation_config.json"),
    )
    .unwrap();
    std::fs::write(
        root.join("metadata.json"),
        include_bytes!("../tests/fixtures/generation/metadata.json"),
    )
    .unwrap();

    model_path
}

fn assert_generation_model_info(api: &KapslBackendApiV1, handle: *mut c_void) {
    let info: kapsl_engine_api::EngineModelInfo =
        json_report(api, api.model_info.expect("model info"), handle);
    assert_eq!(info.input_names, ["input"]);
    assert_eq!(info.output_names, ["token"]);
    assert_eq!(info.input_dtypes, ["string"]);
    assert_eq!(info.output_dtypes, ["string"]);
}

fn generation_success_and_lifecycle(
    api: &KapslBackendApiV1,
    handle: *mut c_void,
    model_text: &[u8],
) {
    assert_generation_model_info(api, handle);

    let prompt = b"hello";
    let shape = [1_i64, prompt.len() as i64];
    let input = tensor_view("input", KAPSL_DTYPE_UTF8, &shape, prompt);
    let metadata = serde_json::to_vec(&serde_json::json!({
        "session_id": "generation-session",
        "metadata": {
            "request_id": "generation-stream",
            "max_new_tokens": 2,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "repetition_penalty": 1.0
        }
    }))
    .unwrap();
    let request = |request_id| KapslInferenceRequestV1 {
        struct_size: std::mem::size_of::<KapslInferenceRequestV1>() as u32,
        wire_format: KAPSL_BACKEND_WIRE_FORMAT_TENSORS_V1,
        request_id,
        inputs: &input,
        input_count: 1,
        reserved: 0,
        metadata_json: KapslSlice::from_bytes(&metadata),
        cancellation_context: ptr::null_mut(),
        is_cancelled: None,
    };

    let request_41 = request(41);
    let mut request_memory = KapslOwnedBuffer::empty();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: request storage remains live for this synchronous report call.
    let status = unsafe {
        api.planned_request_memory.expect("request memory")(
            handle,
            &request_41,
            &mut request_memory,
            &mut error,
        )
    };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    let request_memory: MemoryReport =
        serde_json::from_slice(&take_buffer(api, request_memory)).unwrap();
    assert_eq!(request_memory.allocations[0].bytes, prompt.len());

    let mut capture = StreamCapture::default();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: callback and request storage remain live until streaming returns.
    let status = unsafe {
        api.infer_stream.expect("infer stream")(
            handle,
            &request_41,
            (&mut capture as *mut StreamCapture).cast(),
            Some(capture_stream_chunk),
            &mut error,
        )
    };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    assert_eq!(capture.request_ids, vec![41, 41]);
    assert_eq!(capture.chunks.concat(), b"hello hello");

    let request_42 = request(42);
    let mut cancelled_capture = StreamCapture::default();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: callback and request storage remain live until streaming returns.
    let status = unsafe {
        api.infer_stream.expect("infer stream")(
            handle,
            &request_42,
            (&mut cancelled_capture as *mut StreamCapture).cast(),
            Some(capture_one_stream_chunk_then_cancel),
            &mut error,
        )
    };
    assert_eq!(status, KAPSL_STATUS_CANCELLED);
    assert!(take_error(api, error).contains("consumer returned status"));
    assert_eq!(cancelled_capture.request_ids, vec![42]);

    let request_43 = request(43);
    let mut hook_capture = HookCancelCapture {
        stream: StreamCapture::default(),
        handle,
        cancel: api.cancel.expect("cancel hook"),
    };
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: callback and request storage remain live until streaming returns.
    let status = unsafe {
        api.infer_stream.expect("infer stream")(
            handle,
            &request_43,
            (&mut hook_capture as *mut HookCancelCapture).cast(),
            Some(capture_one_stream_chunk_then_call_cancel_hook),
            &mut error,
        )
    };
    assert_eq!(status, KAPSL_STATUS_CANCELLED);
    assert!(take_error(api, error).contains("cancelled during execution"));
    assert_eq!(hook_capture.stream.request_ids, vec![43]);

    let request_44 = request(44);
    let mut result = KapslInferenceResultV1::empty();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: request and result storage remain live until inference returns.
    let status = unsafe { api.infer.expect("infer")(handle, &request_44, &mut result, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    // SAFETY: the adapter retains the output until release_result.
    let output = unsafe { &*result.outputs };
    let output_bytes = unsafe {
        std::slice::from_raw_parts(
            output.tensor.data.cast::<u8>(),
            output.tensor.byte_len as usize,
        )
    };
    assert_eq!(output.tensor.dtype, KAPSL_DTYPE_UTF8);
    assert_eq!(output_bytes, b"hello hello");
    // SAFETY: this is the matching release function for the live result.
    unsafe { api.release_result.expect("release result")(handle, &mut result) };
    // SAFETY: request 44 has completed, and the handle is still live.
    assert_eq!(unsafe { api.cancel.unwrap()(handle, 44) }, KAPSL_STATUS_OK);
    assert_eq!(
        unsafe { api.cancel.unwrap()(handle, 9_999) },
        KAPSL_STATUS_INVALID_ARGUMENT
    );

    let actual: MemoryReport = json_report(api, api.actual_memory.expect("memory"), handle);
    assert!(actual
        .allocations
        .iter()
        .any(|allocation| allocation.bytes >= one_hot_generation_onnx().len()));
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: handle remains live until shutdown.
    let status = unsafe { api.health_check.expect("health")(handle, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    let mut error = KapslOwnedBuffer::empty();
    let status = unsafe { api.unload.expect("unload")(handle, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    assert_generation_model_info(api, handle);
    let actual_after_unload: MemoryReport =
        json_report(api, api.actual_memory.expect("memory"), handle);
    assert!(actual_after_unload
        .allocations
        .iter()
        .all(|allocation| allocation.bytes == 0));

    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: generation unload is synchronous, so the same model may be loaded
    // again into the retained adapter instance.
    let status = unsafe {
        api.load_model.expect("reload")(handle, KapslSlice::from_bytes(model_text), &mut error)
    };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    let request_46 = request(46);
    let mut reload_capture = StreamCapture::default();
    let mut error = KapslOwnedBuffer::empty();
    let status = unsafe {
        api.infer_stream.expect("infer stream after reload")(
            handle,
            &request_46,
            (&mut reload_capture as *mut StreamCapture).cast(),
            Some(capture_stream_chunk),
            &mut error,
        )
    };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    assert_eq!(reload_capture.chunks.concat(), b"hello hello");
    let short_metadata = br#"{"metadata":{"max_new_tokens":1,"temperature":0.0}}"#;
    for count in [1, 2] {
        let mut requests = [request(60 + count * 2), request(61 + count * 2)];
        requests[1].metadata_json = KapslSlice::from_bytes(short_metadata);
        let batch = KapslInferenceBatchV1 {
            struct_size: std::mem::size_of::<KapslInferenceBatchV1>() as u32,
            request_count: count as u32,
            requests: requests.as_ptr(),
        };
        let mut batch_result = KapslInferenceBatchResultV1::empty();
        let mut error = KapslOwnedBuffer::empty();
        // SAFETY: all request storage lives through the synchronous call.
        let status =
            unsafe { api.infer_batch.unwrap()(handle, &batch, &mut batch_result, &mut error) };
        assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
        assert_eq!(batch_result.result_count, batch.request_count);
        // SAFETY: result storage is live up to the matching release below.
        let results = unsafe { std::slice::from_raw_parts(batch_result.results, count as usize) };
        for (result, expected) in results.iter().zip([b"hello hello".as_slice(), b"hello"]) {
            assert_eq!(result.output_count, 1);
            let output = unsafe { &(*result.outputs).tensor };
            let bytes = unsafe {
                std::slice::from_raw_parts(output.data.cast::<u8>(), output.byte_len as usize)
            };
            assert_eq!(bytes, expected);
        }
        unsafe { api.release_batch_result.unwrap()(handle, &mut batch_result) };
    }
    let mut error = KapslOwnedBuffer::empty();
    let status = unsafe { api.unload.expect("final unload")(handle, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    // SAFETY: shutdown consumes the initialized handle.
    unsafe { api.shutdown.expect("shutdown")(handle) };
}

#[test]
fn real_ort_batch_stacks_splits_postprocesses_and_reloads_with_pool_accounting() {
    assert_real_ort_batch_model_contract(IDENTITY_EMBED_ONNX, MAX_BATCH_REQUESTS);
}

#[test]
fn fixed_batch_graphs_report_no_coalescing_and_serve_batches_without_extra_sessions() {
    assert_real_ort_batch_model_contract(&identity_onnx(&[1, 2, 2]), 1);
}

fn assert_unloaded_stateless_model_info(api: &KapslBackendApiV1, handle: *mut c_void) {
    let info: kapsl_engine_api::EngineModelInfo = json_report(api, api.model_info.unwrap(), handle);
    assert_eq!(info.framework.as_deref(), Some("onnx"));
    assert!(info.input_names.is_empty() && info.output_names.is_empty());
    assert!(info.input_shapes.is_empty() && info.output_shapes.is_empty());
    assert!(info.input_dtypes.is_empty() && info.output_dtypes.is_empty());
}

fn assert_real_ort_batch_model_contract(model_bytes: &[u8], expected_max_requests: usize) {
    let api = api();
    let fixture = InitFixture::with_task(
        0,
        2,
        "embed",
        "embedding",
        Some(serde_json::json!({"embed": {"normalize": false}})),
    );
    let mut handle = ptr::null_mut();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: fixture storage outlives initialization.
    let status =
        unsafe { api.initialize.expect("initialize")(&fixture.config, &mut handle, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    assert_unloaded_stateless_model_info(api, handle);
    let policy: serde_json::Value =
        json_report(api, api.batching_policy.expect("batching policy"), handle);
    assert_eq!(policy["mode"], "none");
    assert_eq!(policy["max_requests"], 1);

    let model_path = fixture.root.path().join("identity-batch.onnx");
    std::fs::write(&model_path, model_bytes).unwrap();
    let model_text = model_path.to_str().unwrap().as_bytes();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: handle and model-path storage are live.
    let status = unsafe {
        api.load_model.expect("load")(handle, KapslSlice::from_bytes(model_text), &mut error)
    };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    let info: kapsl_engine_api::EngineModelInfo =
        json_report(api, api.model_info.expect("model info"), handle);
    assert_eq!(info.output_names, ["embedding"]);
    assert_eq!(
        info.output_shapes,
        [vec![if expected_max_requests == 1 { 1 } else { -1 }, 2]]
    );
    let policy: serde_json::Value =
        json_report(api, api.batching_policy.expect("batching policy"), handle);
    assert_eq!(
        policy["mode"],
        if expected_max_requests == 1 {
            "none"
        } else {
            "request_coalescing"
        }
    );
    assert_eq!(policy["max_requests"], expected_max_requests);
    assert_eq!(policy["self_batches"], false);

    let shapes = [[1_i64, 2, 2], [1_i64, 2, 2]];
    let input_bytes = [
        [1.0_f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect::<Vec<_>>(),
        [5.0_f32, 6.0, 7.0, 8.0]
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect::<Vec<_>>(),
    ];
    let inputs = std::array::from_fn::<_, 2, _>(|index| KapslNamedTensorViewV1 {
        struct_size: std::mem::size_of::<KapslNamedTensorViewV1>() as u32,
        reserved: 0,
        name: KapslSlice::from_bytes(b"input"),
        tensor: KapslTensorViewV1 {
            struct_size: std::mem::size_of::<KapslTensorViewV1>() as u32,
            dtype: KAPSL_DTYPE_F32,
            memory_kind: KAPSL_MEMORY_HOST,
            flags: KAPSL_TENSOR_FLAG_CONTIGUOUS | KAPSL_TENSOR_FLAG_READ_ONLY,
            device_id: -1,
            rank: shapes[index].len() as u32,
            shape: shapes[index].as_ptr(),
            strides: ptr::null(),
            data: input_bytes[index].as_ptr().cast(),
            byte_len: input_bytes[index].len() as u64,
        },
    });
    let requests = std::array::from_fn::<_, 2, _>(|index| KapslInferenceRequestV1 {
        struct_size: std::mem::size_of::<KapslInferenceRequestV1>() as u32,
        wire_format: KAPSL_BACKEND_WIRE_FORMAT_TENSORS_V1,
        request_id: 100 + index as u64,
        inputs: &inputs[index],
        input_count: 1,
        reserved: 0,
        metadata_json: KapslSlice::empty(),
        cancellation_context: ptr::null_mut(),
        is_cancelled: None,
    });

    let mut request_memory = KapslOwnedBuffer::empty();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: request and output storage remain live for this report call.
    let status = unsafe {
        api.planned_request_memory.expect("request memory")(
            handle,
            &requests[0],
            &mut request_memory,
            &mut error,
        )
    };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    let request_memory: MemoryReport =
        serde_json::from_slice(&take_buffer(api, request_memory)).unwrap();
    assert_eq!(request_memory.allocations.len(), 1);
    assert_eq!(request_memory.allocations[0].bytes, input_bytes[0].len());

    let batch = KapslInferenceBatchV1 {
        struct_size: std::mem::size_of::<KapslInferenceBatchV1>() as u32,
        request_count: requests.len() as u32,
        requests: requests.as_ptr(),
    };
    let mut result = KapslInferenceBatchResultV1::empty();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: all request storage remains live through synchronous inference.
    let status =
        unsafe { api.infer_batch.expect("infer batch")(handle, &batch, &mut result, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    assert_eq!(result.result_count, 2);
    // SAFETY: the batch owner retains the result array until release below.
    let results = unsafe { std::slice::from_raw_parts(result.results, 2) };
    for (index, nested) in results.iter().enumerate() {
        assert_eq!(nested.output_count, 1);
        // SAFETY: each nested output is retained by the batch owner.
        let output = unsafe { &*nested.outputs };
        let output_name = unsafe { output.name.as_bytes() }.unwrap();
        let output_shape =
            unsafe { std::slice::from_raw_parts(output.tensor.shape, output.tensor.rank as usize) };
        let output_data = unsafe {
            std::slice::from_raw_parts(
                output.tensor.data.cast::<u8>(),
                output.tensor.byte_len as usize,
            )
        };
        let expected_values = if index == 0 {
            [2.0_f32, 3.0]
        } else {
            [6.0_f32, 7.0]
        };
        let expected_data = expected_values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect::<Vec<_>>();
        assert_eq!(output_name, b"embedding");
        assert_eq!(output_shape, [1, 2]);
        assert_eq!(output_data, expected_data);
    }
    // SAFETY: this is the matching one-time batch result release.
    unsafe { api.release_batch_result.expect("release batch")(handle, &mut result) };
    assert!(result.owner_context.is_null());

    let metrics: EngineMetrics = json_report(api, api.metrics.expect("metrics"), handle);
    assert_eq!(metrics.batch_size, 2);
    assert_eq!(metrics.onnx_session_pool_total, 2);
    assert_eq!(metrics.onnx_session_pool_idle, 2);
    let memory: MemoryReport = json_report(api, api.actual_memory.expect("memory"), handle);
    assert_eq!(memory.allocations.len(), 1);
    assert_eq!(memory.allocations[0].bytes, model_bytes.len() * 2);

    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: lifecycle calls are serialized and handle remains live.
    let status = unsafe { api.unload.expect("unload")(handle, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    assert_unloaded_stateless_model_info(api, handle);
    let memory: MemoryReport = json_report(api, api.actual_memory.expect("memory"), handle);
    assert!(memory.allocations.is_empty());
    let policy: serde_json::Value =
        json_report(api, api.batching_policy.expect("batching policy"), handle);
    assert_eq!(policy["mode"], "none");
    assert_eq!(policy["max_requests"], 1);

    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: an unloaded handle may load the same model again.
    let status = unsafe {
        api.load_model.expect("reload")(handle, KapslSlice::from_bytes(model_text), &mut error)
    };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    let mut error = KapslOwnedBuffer::empty();
    let status = unsafe { api.health_check.expect("health")(handle, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    unsafe { api.shutdown.expect("shutdown")(handle) };
}

#[test]
fn concurrent_abi_calls_share_the_bounded_session_pool() {
    let api = api();
    let fixture = InitFixture::with_peak_concurrency(0, 2);
    let mut handle = ptr::null_mut();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: fixture storage outlives initialization.
    let status =
        unsafe { api.initialize.expect("initialize")(&fixture.config, &mut handle, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));

    let model_path = fixture.root.path().join("identity-concurrent.onnx");
    std::fs::write(&model_path, IDENTITY_EMBED_ONNX).unwrap();
    let model_text = model_path.to_str().unwrap().as_bytes();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: handle and model-path storage are live.
    let status = unsafe {
        api.load_model.expect("load")(handle, KapslSlice::from_bytes(model_text), &mut error)
    };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));

    let barrier = std::sync::Arc::new(std::sync::Barrier::new(8));
    let handle_address = handle as usize;
    let threads = (0..8)
        .map(|worker| {
            let barrier = std::sync::Arc::clone(&barrier);
            let api_table = api;
            std::thread::spawn(move || {
                let api = api_table;
                let handle = handle_address as *mut c_void;
                let shape = [1_i64, 2, 2];
                let input_bytes = [worker as f32, 2.0, 3.0, 4.0]
                    .iter()
                    .flat_map(|value| value.to_ne_bytes())
                    .collect::<Vec<_>>();
                let input = KapslNamedTensorViewV1 {
                    struct_size: std::mem::size_of::<KapslNamedTensorViewV1>() as u32,
                    reserved: 0,
                    name: KapslSlice::from_bytes(b"input"),
                    tensor: KapslTensorViewV1 {
                        struct_size: std::mem::size_of::<KapslTensorViewV1>() as u32,
                        dtype: KAPSL_DTYPE_F32,
                        memory_kind: KAPSL_MEMORY_HOST,
                        flags: KAPSL_TENSOR_FLAG_CONTIGUOUS | KAPSL_TENSOR_FLAG_READ_ONLY,
                        device_id: -1,
                        rank: shape.len() as u32,
                        shape: shape.as_ptr(),
                        strides: ptr::null(),
                        data: input_bytes.as_ptr().cast(),
                        byte_len: input_bytes.len() as u64,
                    },
                };
                let request = KapslInferenceRequestV1 {
                    struct_size: std::mem::size_of::<KapslInferenceRequestV1>() as u32,
                    wire_format: KAPSL_BACKEND_WIRE_FORMAT_TENSORS_V1,
                    request_id: 1_000 + worker,
                    inputs: &input,
                    input_count: 1,
                    reserved: 0,
                    metadata_json: KapslSlice::empty(),
                    cancellation_context: ptr::null_mut(),
                    is_cancelled: None,
                };
                barrier.wait();
                let mut result = KapslInferenceResultV1::empty();
                let mut error = KapslOwnedBuffer::empty();
                // SAFETY: this thread retains all request storage until infer returns.
                let status =
                    unsafe { api.infer.expect("infer")(handle, &request, &mut result, &mut error) };
                assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
                // SAFETY: result storage remains owned until this matching release.
                let output = unsafe { &*result.outputs };
                let output_data = unsafe {
                    std::slice::from_raw_parts(
                        output.tensor.data.cast::<u8>(),
                        output.tensor.byte_len as usize,
                    )
                };
                assert_eq!(output_data, input_bytes);
                unsafe { api.release_result.expect("release")(handle, &mut result) };
            })
        })
        .collect::<Vec<_>>();
    for thread in threads {
        thread.join().unwrap();
    }

    let metrics: EngineMetrics = json_report(api, api.metrics.expect("metrics"), handle);
    assert_eq!(metrics.onnx_session_pool_total, 2);
    assert_eq!(metrics.onnx_session_pool_idle, 2);
    assert_eq!(metrics.error_rate, 0.0);
    unsafe { api.shutdown.expect("shutdown")(handle) };
}

#[test]
fn cpu_shape_buckets_add_one_session_pool_per_distinct_length() {
    // CPU keeps a pool per length bucket (seq is rounded up to 64). The
    // accelerator profiles ignore session_buckets; see bucket_session_limit.
    let api = api();
    let fixture = InitFixture::with_peak_concurrency(0, 1).with_session_buckets(4);
    let mut handle = ptr::null_mut();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: fixture storage outlives initialization.
    let status =
        unsafe { api.initialize.expect("initialize")(&fixture.config, &mut handle, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));

    let model_path = fixture.root.path().join("identity-buckets.onnx");
    std::fs::write(&model_path, IDENTITY_EMBED_ONNX).unwrap();
    let model_text = model_path.to_str().unwrap().as_bytes();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: handle and model-path storage are live.
    let status = unsafe {
        api.load_model.expect("load")(handle, KapslSlice::from_bytes(model_text), &mut error)
    };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));

    // Lengths 2, 100 and 200 fall in the 64, 128 and 256 buckets; 60 reuses 64.
    for (request_id, seq) in [(1_u64, 2_i64), (2, 100), (3, 200), (4, 60)] {
        let shape = [1_i64, seq, 2];
        let input_bytes = (0..seq * 2)
            .flat_map(|value| (value as f32).to_ne_bytes())
            .collect::<Vec<_>>();
        let input = tensor_view("input", KAPSL_DTYPE_F32, &shape, &input_bytes);
        let request = KapslInferenceRequestV1 {
            struct_size: std::mem::size_of::<KapslInferenceRequestV1>() as u32,
            wire_format: KAPSL_BACKEND_WIRE_FORMAT_TENSORS_V1,
            request_id,
            inputs: &input,
            input_count: 1,
            reserved: 0,
            metadata_json: KapslSlice::empty(),
            cancellation_context: ptr::null_mut(),
            is_cancelled: None,
        };
        let mut result = KapslInferenceResultV1::empty();
        let mut error = KapslOwnedBuffer::empty();
        // SAFETY: request storage is live until infer returns.
        let status =
            unsafe { api.infer.expect("infer")(handle, &request, &mut result, &mut error) };
        assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
        // SAFETY: result storage remains owned until this matching release.
        let output = unsafe { &*result.outputs };
        let output_data = unsafe {
            std::slice::from_raw_parts(
                output.tensor.data.cast::<u8>(),
                output.tensor.byte_len as usize,
            )
        };
        assert_eq!(output_data, input_bytes);
        unsafe { api.release_result.expect("release")(handle, &mut result) };
    }

    let metrics: EngineMetrics = json_report(api, api.metrics.expect("metrics"), handle);
    assert_eq!(metrics.onnx_session_pool_total, 3);
    assert_eq!(metrics.error_rate, 0.0);
    unsafe { api.shutdown.expect("shutdown")(handle) };
}

fn api() -> &'static KapslBackendApiV1 {
    // SAFETY: the exported entrypoint returns a process-lifetime static table.
    unsafe { &*kapsl_backend_v1() }
}

fn tensor_view(name: &str, dtype: u32, shape: &[i64], data: &[u8]) -> KapslNamedTensorViewV1 {
    KapslNamedTensorViewV1 {
        struct_size: std::mem::size_of::<KapslNamedTensorViewV1>() as u32,
        reserved: 0,
        name: KapslSlice::from_bytes(name.as_bytes()),
        tensor: KapslTensorViewV1 {
            struct_size: std::mem::size_of::<KapslTensorViewV1>() as u32,
            dtype,
            memory_kind: KAPSL_MEMORY_HOST,
            flags: KAPSL_TENSOR_FLAG_CONTIGUOUS | KAPSL_TENSOR_FLAG_READ_ONLY,
            device_id: -1,
            rank: shape.len() as u32,
            shape: shape.as_ptr(),
            strides: ptr::null(),
            data: data.as_ptr().cast(),
            byte_len: data.len() as u64,
        },
    }
}

fn take_error(api: &KapslBackendApiV1, buffer: KapslOwnedBuffer) -> String {
    String::from_utf8(take_buffer(api, buffer)).unwrap_or_else(|_| "non-UTF-8 error".to_string())
}

fn take_buffer(api: &KapslBackendApiV1, buffer: KapslOwnedBuffer) -> Vec<u8> {
    if buffer.ptr.is_null() {
        return Vec::new();
    }
    // SAFETY: the adapter retains this readable allocation until free_buffer.
    let bytes = unsafe { std::slice::from_raw_parts(buffer.ptr, buffer.len) }.to_vec();
    // SAFETY: this is the matching table function and the one release.
    unsafe { api.free_buffer.expect("free buffer")(buffer) };
    bytes
}

fn json_report<T: serde::de::DeserializeOwned>(
    api: &KapslBackendApiV1,
    report: KapslBackendJsonReportFn,
    handle: *mut c_void,
) -> T {
    let mut output = KapslOwnedBuffer::empty();
    let mut error = KapslOwnedBuffer::empty();
    // SAFETY: handle is live and output slots are writable.
    let status = unsafe { report(handle, &mut output, &mut error) };
    assert_eq!(status, KAPSL_STATUS_OK, "{}", take_error(api, error));
    serde_json::from_slice(&take_buffer(api, output)).unwrap()
}

struct InitFixture {
    root: tempfile::TempDir,
    _profile: Vec<u8>,
    _manifest: Vec<u8>,
    _options: Vec<u8>,
    _host: Box<KapslBackendHostV1>,
    config: KapslBackendConfigV1,
}

impl InitFixture {
    fn new(require_governed_device_memory: u32) -> Self {
        Self::with_peak_concurrency(require_governed_device_memory, 1)
    }

    fn with_peak_concurrency(require_governed_device_memory: u32, peak_concurrency: u32) -> Self {
        Self::with_task(
            require_governed_device_memory,
            peak_concurrency,
            "forward",
            "opaque",
            None,
        )
    }

    fn with_task(
        require_governed_device_memory: u32,
        peak_concurrency: u32,
        task: &str,
        model_type: &str,
        metadata: Option<serde_json::Value>,
    ) -> Self {
        let mut manifest = serde_json::json!({
            "project_name": "identity",
            "framework": "onnx",
            "version": "0.1.0",
            "created_at": "2026-09-01T00:00:00Z",
            "model_file": "identity.onnx",
            "format": "onnx",
            "model_type": model_type,
            "task": task
        });
        if let Some(metadata) = metadata {
            manifest["metadata"] = metadata;
        }
        Self::with_manifest(require_governed_device_memory, peak_concurrency, manifest)
    }

    fn with_manifest(
        require_governed_device_memory: u32,
        peak_concurrency: u32,
        manifest: serde_json::Value,
    ) -> Self {
        let root = tempfile::tempdir().unwrap();
        let entrypoint = root.path().join("libkapsl_backend_ort.test");
        std::fs::write(&entrypoint, b"test entrypoint").unwrap();
        let profile = b"cpu".to_vec();
        let manifest = serde_json::to_vec(&manifest).unwrap();
        let options = serde_json::to_vec(&serde_json::json!({
            "provider": "CPU",
            "accelerator_profile": "cpu",
            "pack_version": "ort-2.0.0-rc.11",
            "pack_root": root.path(),
            "entrypoint": entrypoint,
            "onnx_tuning": {
                "memory_pattern": true,
                "disable_cpu_mem_arena": false,
                "session_buckets": 1,
                "bucket_dim_granularity": 64,
                "bucket_max_dims": 4,
                "peak_concurrency_hint": peak_concurrency
            }
        }))
        .unwrap();
        let host = Box::new(KapslBackendHostV1 {
            struct_size: std::mem::size_of::<KapslBackendHostV1>() as u32,
            abi_version: KAPSL_BACKEND_ABI_VERSION,
            user_data: ptr::null_mut(),
            log: None,
            allocate_device: None,
            free_device: None,
            synchronize_device: None,
        });
        let config = KapslBackendConfigV1 {
            struct_size: std::mem::size_of::<KapslBackendConfigV1>() as u32,
            device_id: 0,
            model_id: 11,
            replica_id: 2,
            require_governed_device_memory,
            reserved: 0,
            profile: KapslSlice::from_bytes(&profile),
            manifest_json: KapslSlice::from_bytes(&manifest),
            options_json: KapslSlice::from_bytes(&options),
            host: host.as_ref(),
        };
        Self {
            root,
            _profile: profile,
            _manifest: manifest,
            _options: options,
            _host: host,
            config,
        }
    }

    fn with_session_buckets(mut self, session_buckets: usize) -> Self {
        let mut options: serde_json::Value = serde_json::from_slice(&self._options).unwrap();
        options["onnx_tuning"]["session_buckets"] = session_buckets.into();
        self._options = serde_json::to_vec(&options).unwrap();
        self.config.options_json = KapslSlice::from_bytes(&self._options);
        self
    }
}
