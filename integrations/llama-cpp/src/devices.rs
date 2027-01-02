//! Which GPU the engine means by a device id.
//!
//! The engine numbers GPUs as the NVIDIA driver does (NVML), and that number is
//! the device id of the pack's configuration. CUDA numbers only the GPUs this
//! process can use, in an order of its own: `CUDA_VISIBLE_DEVICES` and
//! `CUDA_DEVICE_ORDER` change it. llama.cpp names its devices by CUDA's number.
//!
//! `kapsl-llm` joins the two numberings by PCI bus id, once it is given the
//! GPUs of the machine and CUDA's number for each. The engine has both for
//! itself, but this library has its own copy of `kapsl-llm` and has to give
//! them to that copy.

use kapsl_hal::device::{DeviceBackend, DeviceInfo};
// By way of `kapsl-llm`, so that the numbers reach the copy it reads.
use kapsl_llm::cuda_ordinal::{self, CudaOrdinalMap, EngineCudaDevice};
use kapsl_llm::gguf_placement::{register_engine_devices, EngineDeviceInfo};
use std::sync::Once;

static IDENTIFIED: Once = Once::new();

/// Tell `kapsl-llm` which GPU each of the engine's device ids is.
///
/// Call it before a model is planned or loaded, not in `initialize`: asking
/// llama.cpp for its devices makes CUDA open each of them, and `initialize`
/// must not take device memory. The GPUs of a process do not change, so only
/// the first call does the work.
pub(crate) fn identify() {
    IDENTIFIED.call_once(|| {
        let gpus = machine_gpus();
        if gpus.is_empty() {
            // The driver did not list any. `kapsl-llm` still takes a single
            // CUDA device for device 0.
            return;
        }
        let bus_ids = cuda_bus_ids();
        // No CUDA device at all is an error `kapsl-llm` reports by itself.
        if !bus_ids.is_empty() {
            cuda_ordinal::install(cuda_numbers(&gpus, &bus_ids));
        }
        register_engine_devices(gpus);
    });
}

/// The NVIDIA GPUs of this machine with the engine's device ids. The engine
/// takes its ids from the same probe.
fn machine_gpus() -> Vec<EngineDeviceInfo> {
    DeviceInfo::probe()
        .devices
        .into_iter()
        .filter(|device| device.backend == DeviceBackend::Cuda)
        .map(|device| EngineDeviceInfo {
            id: device.id,
            backend: device.backend.to_string(),
            pci_bus_id: device.pci_bus_id,
        })
        .collect()
}

/// The PCI bus id of each CUDA device of this process, in CUDA's order.
fn cuda_bus_ids() -> Vec<Option<String>> {
    // Usually llama.cpp's first work in this process. Until `kapsl-llm` has
    // set up its logging, which this repeats, it writes to standard error.
    if std::env::var_os("KAPSL_GGUF_NATIVE_LLAMA_LOGS").is_none() {
        llama_cpp_2::send_logs_to_tracing(llama_cpp_2::LogOptions::default());
    }
    llama_cpp_2::list_llama_ggml_backend_devices()
        .into_iter()
        .filter(|device| device.backend.eq_ignore_ascii_case("cuda"))
        .map(|device| device.pci_bus_id)
        .collect()
}

/// CUDA's number for each of `gpus`, given the bus id of each CUDA device.
fn cuda_numbers(gpus: &[EngineDeviceInfo], bus_ids: &[Option<String>]) -> CudaOrdinalMap {
    let gpus: Vec<_> = gpus
        .iter()
        .map(|gpu| EngineCudaDevice {
            id: gpu.id,
            pci_bus_id: gpu.pci_bus_id.clone(),
        })
        .collect();
    CudaOrdinalMap::build(&gpus, bus_ids)
}

#[cfg(all(test, kapsl_llama_external_pool_sdk))]
pub(crate) fn identified() -> bool {
    IDENTIFIED.is_completed()
}

#[cfg(test)]
mod tests {
    use super::*;
    use kapsl_llm::gguf_placement::{plan_cuda_llama_devices, LlamaDeviceInfo, LlamaDeviceKind};

    /// The llama.cpp device and the CUDA number a model for the engine's
    /// device `id` gets on a machine with two GPUs, when CUDA lists the GPUs
    /// on the buses `cuda`.
    fn placed(id: usize, cuda: &[&str]) -> Result<(String, usize), String> {
        // NVML writes a longer PCI domain than CUDA does.
        let gpus: Vec<_> = ["00000000:01:00.0", "00000000:41:00.0"]
            .iter()
            .enumerate()
            .map(|(id, bus_id)| EngineDeviceInfo {
                id,
                backend: "cuda".into(),
                pci_bus_id: Some(bus_id.to_string()),
            })
            .collect();
        let bus_ids: Vec<_> = cuda.iter().map(|bus| Some(bus.to_string())).collect();
        let llama: Vec<_> = bus_ids
            .iter()
            .enumerate()
            .map(|(number, bus_id)| LlamaDeviceInfo {
                name: format!("CUDA{number}"),
                backend: "CUDA".into(),
                kind: LlamaDeviceKind::Gpu,
                pci_bus_id: bus_id.clone(),
                unified_memory: false,
            })
            .collect();
        let number = cuda_numbers(&gpus, &bus_ids)
            .ordinal_or_error(id)
            .map_err(|error| error.to_string())?;
        let plan = plan_cuda_llama_devices(&llama, &gpus, id, number)?;
        Ok((llama[plan.llama_device].name.clone(), plan.cuda_ordinal))
    }

    const FIRST: &str = "0000:01:00.0";
    const SECOND: &str = "0000:41:00.0";

    #[test]
    fn a_model_goes_to_the_gpu_the_engine_names() {
        let cuda0 = || Ok(("CUDA0".to_string(), 0));
        let cuda1 = || Ok(("CUDA1".to_string(), 1));

        assert_eq!(placed(0, &[FIRST, SECOND]), cuda0());
        assert_eq!(placed(1, &[FIRST, SECOND]), cuda1());
        // CUDA lists the faster GPU first, or CUDA_VISIBLE_DEVICES=1,0.
        assert_eq!(placed(0, &[SECOND, FIRST]), cuda1());
        assert_eq!(placed(1, &[SECOND, FIRST]), cuda0());
    }

    #[test]
    fn a_hidden_gpu_is_refused_and_not_replaced_by_the_visible_one() {
        // CUDA_VISIBLE_DEVICES=1.
        assert_eq!(placed(1, &[SECOND]), Ok(("CUDA0".to_string(), 0)));
        let error = placed(0, &[SECOND]).unwrap_err();
        assert!(error.contains("not visible to this process"), "{error}");
    }
}
