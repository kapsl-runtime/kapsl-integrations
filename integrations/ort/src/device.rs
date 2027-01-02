//! Which GPU the engine means by a device id.
//!
//! The engine numbers GPUs as the NVIDIA driver does (NVML), and that number is
//! the `device_id` of the pack's configuration. CUDA numbers only the GPUs this
//! process can use, in an order of its own: `CUDA_VISIBLE_DEVICES` and
//! `CUDA_DEVICE_ORDER` change it. ONNX Runtime takes CUDA's number. The engine
//! matches the two by PCI bus id, and so does this module, because nothing of
//! what the engine knows reaches the pack's own copy of `kapsl-hal`.
//!
//! Do not install the match in `kapsl-hal` (`cuda_ordinal::install`).
//! `kapsl-llm` would use it to open its sessions, but would still ask ONNX
//! Runtime for KV memory under the number it was given. It is given CUDA's
//! number instead, and what it says about the device is translated back.

use crate::{backend_error, invalid_argument, FfiResult};
use kapsl_engine_api::{MemoryDomain, MemoryReport};
use kapsl_hal::cuda_ordinal::{CudaOrdinalMap, EngineCudaDevice};
use kapsl_hal::device::{DeviceBackend, DeviceInfo};
use std::ffi::{c_char, c_int, c_uint, CStr};

/// A GPU under both of its numbers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Device {
    /// The engine's, for everything that goes to the host.
    pub(crate) engine: i32,
    /// CUDA's, for ONNX Runtime and `kapsl-llm`.
    pub(crate) cuda: i32,
}

impl Device {
    /// The GPU the engine calls `id`. An error when this process cannot use
    /// it: another GPU must not take its place.
    pub(crate) fn find(id: u32) -> FfiResult<Self> {
        let gpus = machine_gpus();
        let bus_ids = cuda_bus_ids();
        Self::matched(id, &gpus, bus_ids.as_deref())
    }

    /// The GPU the engine calls `id` among the `gpus` of the machine, when
    /// CUDA lists the devices with `bus_ids`.
    fn matched(
        id: u32,
        gpus: &[EngineCudaDevice],
        bus_ids: Option<&[Option<String>]>,
    ) -> FfiResult<Self> {
        let engine =
            i32::try_from(id).map_err(|_| invalid_argument("ORT CUDA device ID exceeds i32"))?;
        let cuda = match bus_ids {
            Some(bus_ids) if !gpus.is_empty() => CudaOrdinalMap::build(gpus, bus_ids)
                .ordinal_or_error(id as usize)
                .map_err(|error| backend_error(error.to_string()))?,
            // The driver told nothing to match. As in the engine, the number
            // stays, and a GPU that is not there fails when a session opens.
            _ => id as usize,
        };
        let cuda = i32::try_from(cuda)
            .map_err(|_| backend_error(format!("CUDA device number {cuda} exceeds i32")))?;
        Ok(Self { engine, cuda })
    }

    /// A report of `kapsl-llm`, which has CUDA's number, with the engine's.
    pub(crate) fn report_to_engine(self, mut report: MemoryReport) -> MemoryReport {
        for allocation in &mut report.allocations {
            if let MemoryDomain::Cuda { device_id }
            | MemoryDomain::HostPinned {
                device_id: Some(device_id),
                ..
            }
            | MemoryDomain::HostMapped {
                device_id: Some(device_id),
                ..
            } = &mut allocation.domain
            {
                // A replica has one device, so every row means this one.
                *device_id = self.engine as usize;
            }
        }
        report
    }
}

/// The NVIDIA GPUs of this machine, from the probe the engine takes its device
/// ids from.
fn machine_gpus() -> Vec<EngineCudaDevice> {
    DeviceInfo::probe()
        .devices
        .into_iter()
        .filter(|device| device.backend == DeviceBackend::Cuda)
        .map(|device| EngineCudaDevice {
            id: device.id,
            pci_bus_id: device.pci_bus_id,
        })
        .collect()
}

/// The PCI bus id of each CUDA device of this process, in CUDA's order, or
/// `None` when the driver cannot be asked. No device is opened, so this takes
/// no device memory and may run while the pack is initialized.
fn cuda_bus_ids() -> Option<Vec<Option<String>>> {
    const CUDA_SUCCESS: c_int = 0;
    const CUDA_ERROR_NO_DEVICE: c_int = 100;

    // SAFETY: this is the CUDA driver, which ONNX Runtime loads by this name
    // too. Its initialisers have no requirement on the caller.
    let driver = unsafe { libloading::Library::new("libcuda.so.1") }.ok()?;
    // SAFETY: the signatures are those of the CUDA driver API. Every output is
    // a live local of the type the function writes, and the length passed with
    // the text buffer is its size, within which the driver ends the text.
    let bus_ids = unsafe {
        let init = driver
            .get::<unsafe extern "C" fn(c_uint) -> c_int>(b"cuInit\0")
            .ok()?;
        let count = driver
            .get::<unsafe extern "C" fn(*mut c_int) -> c_int>(b"cuDeviceGetCount\0")
            .ok()?;
        let get = driver
            .get::<unsafe extern "C" fn(*mut c_int, c_int) -> c_int>(b"cuDeviceGet\0")
            .ok()?;
        let bus_id = driver
            .get::<unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int>(
                b"cuDeviceGetPCIBusId\0",
            )
            .ok()?;
        let mut devices = 0;
        match init(0) {
            CUDA_SUCCESS if count(&mut devices) == CUDA_SUCCESS => {}
            // Every GPU is hidden. That is an answer: there are none.
            CUDA_ERROR_NO_DEVICE => {}
            _ => return None,
        }
        (0..devices)
            .map(|number| {
                let mut device = 0;
                let mut text = [0 as c_char; 32];
                (get(&mut device, number) == CUDA_SUCCESS
                    && bus_id(text.as_mut_ptr(), text.len() as c_int, device) == CUDA_SUCCESS)
                    .then(|| CStr::from_ptr(text.as_ptr()).to_string_lossy().into_owned())
            })
            .collect()
    };
    // ONNX Runtime goes on to use the driver that was just initialized.
    std::mem::forget(driver);
    Some(bus_ids)
}

/// A GPU with the same number on both sides.
#[cfg(test)]
pub(crate) const FIRST: Device = Device { engine: 0, cuda: 0 };

#[cfg(test)]
mod tests {
    use super::*;
    use kapsl_backend_abi::{KAPSL_STATUS_BACKEND_ERROR, KAPSL_STATUS_INVALID_ARGUMENT};
    use kapsl_engine_api::{MemoryAllocation, MemoryAllocationClass, MemoryAllocationSource};

    const ONE: &str = "0000:01:00.0";
    const TWO: &str = "0000:41:00.0";

    /// CUDA's number for the engine's GPU `id` on a machine with two GPUs,
    /// when CUDA lists the GPUs on the buses `cuda`.
    fn number(id: u32, cuda: &[&str]) -> FfiResult<i32> {
        // NVML writes a longer PCI domain than CUDA does.
        let gpus = ["00000000:01:00.0", "00000000:41:00.0"]
            .iter()
            .enumerate()
            .map(|(id, bus_id)| EngineCudaDevice {
                id,
                pci_bus_id: Some(bus_id.to_string()),
            })
            .collect::<Vec<_>>();
        let bus_ids = cuda
            .iter()
            .map(|bus_id| Some(bus_id.to_string()))
            .collect::<Vec<_>>();
        let device = Device::matched(id, &gpus, Some(&bus_ids))?;
        assert_eq!(device.engine, id as i32);
        Ok(device.cuda)
    }

    #[test]
    fn a_gpu_gets_the_number_cuda_has_for_it() {
        assert_eq!(number(0, &[ONE, TWO]), Ok(0));
        assert_eq!(number(1, &[ONE, TWO]), Ok(1));
        // CUDA lists the faster GPU first, or CUDA_VISIBLE_DEVICES=1,0.
        assert_eq!(number(0, &[TWO, ONE]), Ok(1));
        assert_eq!(number(1, &[TWO, ONE]), Ok(0));
        // CUDA_VISIBLE_DEVICES=1.
        assert_eq!(number(1, &[TWO]), Ok(0));
    }

    #[test]
    fn a_hidden_gpu_is_refused_and_not_replaced_by_a_visible_one() {
        for visible in [&[TWO][..], &[]] {
            let (status, error) = number(0, visible).unwrap_err();
            assert_eq!(status, KAPSL_STATUS_BACKEND_ERROR);
            assert!(error.contains("not visible to this process"), "{error}");
        }
    }

    #[test]
    fn the_number_stays_when_the_driver_tells_nothing() {
        let gpu = EngineCudaDevice {
            id: 1,
            pci_bus_id: Some(TWO.into()),
        };
        let same = Ok(Device { engine: 1, cuda: 1 });
        assert_eq!(Device::matched(1, &[gpu], None), same);
        assert_eq!(Device::matched(1, &[], Some(&[])), same);
        assert_eq!(
            Device::matched(u32::MAX, &[], None).unwrap_err().0,
            KAPSL_STATUS_INVALID_ARGUMENT
        );
    }

    #[test]
    fn a_report_names_the_engines_device() {
        let row = |domain| MemoryAllocation {
            allocation_id: "row".into(),
            domain,
            class: MemoryAllocationClass::RequestTransient,
            source: MemoryAllocationSource::RuntimeManaged,
            bytes: 1,
        };
        let pinned = |device_id| MemoryDomain::HostPinned {
            provider: "cuda".into(),
            device_id,
        };
        let rows = |id| MemoryReport {
            allocations: vec![
                row(MemoryDomain::Host),
                row(pinned(None)),
                row(pinned(Some(id))),
                row(MemoryDomain::Cuda { device_id: id }),
            ],
        };
        let device = Device { engine: 1, cuda: 0 };
        let domains = |report: MemoryReport| {
            report
                .allocations
                .into_iter()
                .map(|row| row.domain)
                .collect::<Vec<_>>()
        };
        assert_eq!(domains(device.report_to_engine(rows(0))), domains(rows(1)));
    }
}
