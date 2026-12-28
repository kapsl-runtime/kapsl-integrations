//! Where a server runs: the CUDA devices the engine assigned, the
//! `CUDA_VISIBLE_DEVICES` that names them, and whether the engine's
//! admission covers what the server will hold there.

use kapsl_engine_api::{MemoryDomain, MemoryReport};
use kapsl_managed_abi::{ErrorCode, Failure, Initialize};

use crate::failure;

/// The assigned devices, which must all be distinct CUDA devices; `backend`
/// names the server in errors.
pub fn cuda_devices(config: &Initialize, backend: &str) -> Result<Vec<usize>, Failure> {
    if config.devices.is_empty() {
        return Err(failure(
            ErrorCode::InvalidArgument,
            format!("{backend} needs at least one CUDA device"),
        ));
    }
    let mut ids = Vec::with_capacity(config.devices.len());
    for device in &config.devices {
        if device.kind != "cuda" {
            return Err(failure(
                ErrorCode::InvalidArgument,
                format!("{backend} runs on CUDA devices only, not {}", device.kind),
            ));
        }
        let id = device.device_id as usize;
        if ids.contains(&id) {
            return Err(failure(
                ErrorCode::InvalidArgument,
                format!("CUDA device {id} is assigned twice"),
            ));
        }
        ids.push(id);
    }
    Ok(ids)
}

/// `CUDA_VISIBLE_DEVICES` for the server. The assigned ids are positions in
/// the adapter's own visible devices (`inherited`, its
/// `CUDA_VISIBLE_DEVICES`), so they are mapped through it when it is set.
pub fn cuda_visibility(device_ids: &[usize], inherited: Option<&str>) -> Result<String, String> {
    let inherited = inherited
        .map(|value| {
            value
                .split(',')
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .collect::<Vec<_>>()
        })
        .filter(|values| !values.is_empty());
    match inherited {
        Some(physical) => device_ids
            .iter()
            .map(|device_id| {
                physical
                    .get(*device_id)
                    .map(|id| id.to_string())
                    .ok_or_else(|| {
                        format!(
                            "assigned CUDA device {device_id} is outside CUDA_VISIBLE_DEVICES={}",
                            physical.join(",")
                        )
                    })
            })
            .collect::<Result<Vec<_>, _>>()
            .map(|values| values.join(",")),
        None => Ok(device_ids
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",")),
    }
}

/// Refuses a load whose plan needs more on any memory domain than the
/// engine admitted there.
pub fn check_admission(planned: &MemoryReport, limits: &MemoryReport) -> Result<(), Failure> {
    let domains: Vec<&MemoryDomain> = planned
        .allocations
        .iter()
        .map(|allocation| &allocation.domain)
        .collect();
    for domain in domains {
        let needed = planned.bytes_for_domain(domain);
        let admitted = limits.bytes_for_domain(domain);
        if needed > admitted {
            return Err(failure(
                ErrorCode::ResourceExhausted,
                format!(
                    "the model needs {needed} bytes on {domain:?} and the grant admits {admitted}"
                ),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use kapsl_engine_api::{MemoryAllocation, MemoryAllocationClass, MemoryAllocationSource};
    use kapsl_managed_abi::DeviceAssignment;

    fn initialize(devices: &[(&str, u32)]) -> Initialize {
        Initialize {
            backend: "test".to_string(),
            profile: "cuda".to_string(),
            pack_version: "0.1.0".to_string(),
            devices: devices
                .iter()
                .map(|(kind, device_id)| DeviceAssignment {
                    kind: kind.to_string(),
                    device_id: *device_id,
                })
                .collect(),
            manifest: serde_json::json!({}),
            options: Default::default(),
            kv_connection: None,
            elastic_memory: false,
        }
    }

    fn report(device_id: usize, bytes: usize) -> MemoryReport {
        MemoryReport {
            allocations: vec![MemoryAllocation {
                allocation_id: format!("test:{device_id}"),
                domain: MemoryDomain::Cuda { device_id },
                class: MemoryAllocationClass::PersistentWeights,
                source: MemoryAllocationSource::BackendManaged,
                bytes,
            }],
        }
    }

    #[test]
    fn only_distinct_cuda_devices_are_accepted() {
        assert_eq!(
            cuda_devices(&initialize(&[("cuda", 2), ("cuda", 0)]), "vLLM").unwrap(),
            vec![2, 0]
        );
        let none = cuda_devices(&initialize(&[]), "SGLang").unwrap_err();
        assert_eq!(none.code, ErrorCode::InvalidArgument);
        assert!(none
            .message
            .contains("SGLang needs at least one CUDA device"));
        assert!(cuda_devices(&initialize(&[("cpu", 0)]), "vLLM").is_err());
        assert!(cuda_devices(&initialize(&[("cuda", 1), ("cuda", 1)]), "vLLM").is_err());
    }

    #[test]
    fn cuda_visibility_maps_through_the_inherited_devices() {
        assert_eq!(cuda_visibility(&[0, 2], None).unwrap(), "0,2");
        assert_eq!(cuda_visibility(&[0, 2], Some(" ")).unwrap(), "0,2");
        assert_eq!(cuda_visibility(&[1], Some("3, 5")).unwrap(), "5");
        assert!(cuda_visibility(&[2], Some("3,5"))
            .unwrap_err()
            .contains("outside CUDA_VISIBLE_DEVICES=3,5"));
    }

    #[test]
    fn a_plan_larger_than_the_admission_is_refused_per_device() {
        assert!(check_admission(&report(0, 10), &report(0, 10)).is_ok());
        let short = check_admission(&report(0, 11), &report(0, 10)).unwrap_err();
        assert_eq!(short.code, ErrorCode::ResourceExhausted);
        assert!(check_admission(&report(1, 10), &report(0, 10)).is_err());
    }
}
