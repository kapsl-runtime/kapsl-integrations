//! Adapt the versioned native KV extension to llama.cpp's external pool.

use kapsl_backend_abi::*;
use kapsl_engine_api::EngineError;
use kapsl_kv_abi::native::*;
use kapsl_llm::gguf_backend::{
    GgufExternalKvPool, GgufExternalKvPoolFactory, GgufExternalKvPoolGeometry,
};
use kapsl_llm::GgufSequenceAdmission;
use llama_cpp_sys_2::{llama_kapsl_kv_pool_desc, LLAMA_KAPSL_KV_DTYPE_F16};
use std::collections::{hash_map::Entry, HashMap};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

struct Host {
    table: KapslNativeKvHostV1,
    /// The ABI request that owns each llama.cpp sequence slot. The reserve
    /// callback names only the slot, and the host wants the request.
    requests: Mutex<HashMap<u32, u64>>,
    pending_destroy: Mutex<Vec<u64>>,
}

// The extension is immutable and its owner-bound callbacks are valid across
// worker threads until the synchronous adapter shutdown completes.
unsafe impl Send for Host {}
unsafe impl Sync for Host {}

#[derive(Clone)]
pub(crate) struct SharedPoolHost(Arc<Host>);

/// Holds a slot for one request until its KV use has ended.
struct SlotBinding {
    host: SharedPoolHost,
    slot: u32,
}

impl Drop for SlotBinding {
    fn drop(&mut self) {
        self.host.requests().remove(&self.slot);
    }
}

impl SharedPoolHost {
    pub(crate) unsafe fn query(config: &KapslBackendConfigV1) -> Result<Self, (i32, String)> {
        let ext = KapslBackendHostExtensionsV1::from_base(config.host).ok_or_else(|| {
            (
                KAPSL_STATUS_UNSUPPORTED,
                "shared KV requires host extension discovery".into(),
            )
        })?;
        let pointer = ext.query_extension.unwrap()(
            ext.extension_user_data,
            KapslSlice::from_bytes(KAPSL_NATIVE_KV_EXTENSION_NAME),
            KAPSL_NATIVE_KV_VERSION,
        );
        let table = KapslNativeKvHostV1::from_ptr(pointer).ok_or_else(|| {
            (
                KAPSL_STATUS_UNSUPPORTED,
                "missing or incompatible kapsl-kv-native v1".into(),
            )
        })?;
        if (table.model_id, table.replica_id, table.device_id)
            != (config.model_id, config.replica_id, config.device_id)
        {
            return Err((
                KAPSL_STATUS_INVALID_ARGUMENT,
                "native KV host owner differs from adapter configuration".into(),
            ));
        }
        Ok(Self(Arc::new(Host {
            table: *table,
            requests: Mutex::default(),
            pending_destroy: Mutex::default(),
        })))
    }

    fn requests(&self) -> std::sync::MutexGuard<'_, HashMap<u32, u64>> {
        self.0.requests.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Ties an ABI request to the slot the GGUF scheduler assigns it, so that
    /// requests running side by side reserve blocks under their own ids.
    pub(crate) fn admission(
        &self,
        request_id: u64,
    ) -> Result<GgufSequenceAdmission, (i32, String)> {
        if request_id == 0 {
            return Err((
                KAPSL_STATUS_INVALID_ARGUMENT,
                "native KV requires a nonzero request ID".into(),
            ));
        }
        let host = self.clone();
        Ok(GgufSequenceAdmission::new(move |slot| {
            host.bind(slot, request_id)
        }))
    }

    fn bind(&self, slot: u32, request_id: u64) -> Result<SlotBinding, EngineError> {
        match self.requests().entry(slot) {
            Entry::Occupied(entry) => Err(EngineError::backend(format!(
                "KV slot {slot} is still in use by request {}",
                entry.get()
            ))),
            Entry::Vacant(entry) => {
                entry.insert(request_id);
                Ok(SlotBinding {
                    host: self.clone(),
                    slot,
                })
            }
        }
    }

    pub(crate) fn ensure_released(&self) -> Result<(), (i32, String)> {
        if self
            .0
            .pending_destroy
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_empty()
        {
            Ok(())
        } else {
            Err((
                KAPSL_STATUS_BACKEND_ERROR,
                "native KV pool destruction is still pending".into(),
            ))
        }
    }

    pub(crate) fn retry_destroy(&self) -> Result<(), (i32, String)> {
        let t = &self.0.table;
        let mut pending = self
            .0
            .pending_destroy
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        pending.retain(|id| unsafe {
            t.destroy_pool.unwrap()(t.user_data, *id) != KAPSL_KV_STATUS_OK
        });
        if pending.is_empty() {
            Ok(())
        } else {
            Err((
                KAPSL_STATUS_BACKEND_ERROR,
                "native KV pool destruction is still pending".into(),
            ))
        }
    }

    pub(crate) fn factory(&self) -> GgufExternalKvPoolFactory {
        let host = self.clone();
        Arc::new(move |geometry| host.create(geometry))
    }

    fn create(&self, geometry: GgufExternalKvPoolGeometry) -> Result<GgufExternalKvPool, String> {
        self.retry_destroy().map_err(|(_, message)| message)?;
        let wire_geometry = KapslKvGeometryV1 {
            struct_size: std::mem::size_of::<KapslKvGeometryV1>() as u32,
            device_id: checked_u32(geometry.device_id, "device id")?,
            requested_blocks: u64::try_from(geometry.requested_blocks)
                .map_err(|_| "requested blocks exceed Kapsl ABI range".to_string())?,
            block_size_tokens: checked_u32(geometry.block_size_tokens, "block size")?,
            num_layers: checked_u32(geometry.num_layers, "layer count")?,
            num_kv_heads: checked_u32(geometry.num_kv_heads, "KV head count")?,
            key_head_dim: checked_u32(geometry.key_head_dim, "key head dimension")?,
            value_head_dim: checked_u32(geometry.value_head_dim, "value head dimension")?,
            element_bytes: 2,
            max_sequences: checked_u32(geometry.max_sequences, "sequence count")?,
            max_blocks_per_sequence: checked_u32(
                geometry.max_blocks_per_sequence,
                "per-sequence block count",
            )?,
            model_fingerprint: geometry.model_fingerprint,
            flags: 0,
            reserved: 0,
        };

        let t = &self.0.table;
        if !wire_geometry.is_well_formed() || t.device_id != wire_geometry.device_id {
            return Err("invalid native KV geometry or device".into());
        }
        let mut out = std::mem::MaybeUninit::zeroed();
        let status =
            unsafe { t.create_pool.unwrap()(t.user_data, &wire_geometry, out.as_mut_ptr()) };
        if status != KAPSL_KV_STATUS_OK {
            return Err(format!("native KV pool creation returned {status}"));
        }
        let descriptor: KapslKvPoolV1 = unsafe { out.assume_init() };
        let bridge = Box::new(Bridge {
            host: self.clone(),
            pool: descriptor.pool_id,
            slots: descriptor.sequence_slots,
            sequences: Mutex::default(),
            next_sequence: AtomicU64::new(1),
            release_failed: AtomicBool::new(false),
        });
        if !descriptor.is_well_formed() {
            return Err("host returned invalid native KV pool".into());
        }
        let num_blocks = checked_u32(
            descriptor
                .addressable_blocks
                .try_into()
                .map_err(|_| "KV block count exceeds usize")?,
            "block count",
        )?;
        let bridge_pointer = (&*bridge as *const Bridge).cast_mut().cast();
        let raw = llama_kapsl_kv_pool_desc {
            user_data: bridge_pointer,
            device_id: wire_geometry.device_id,
            block_size: wire_geometry.block_size_tokens,
            num_blocks,
            num_kv_heads: wire_geometry.num_kv_heads,
            head_dim: wire_geometry.key_head_dim,
            dtype: LLAMA_KAPSL_KV_DTYPE_F16,
            device_base: descriptor.device_base,
            block_table_device: descriptor.block_table_device,
            block_table_layer_stride: descriptor.block_table_layer_stride,
            n_layers: wire_geometry.num_layers,
            max_blocks_per_seq: wire_geometry.max_blocks_per_sequence,
            block_table_seq_stride: descriptor.block_table_sequence_stride,
            n_seq_slots: descriptor.sequence_slots,
            model_fingerprint: wire_geometry.model_fingerprint,
            reserve: Some(bridge_reserve),
            reserve_seq: Some(bridge_reserve_sequence),
            commit_seq: Some(bridge_commit),
            release: Some(bridge_release),
            touch: Some(bridge_touch),
            reserve_prefix: None,
            promote_prefix: None,
            needs_restore: None,
        };

        let pool_id = bridge.pool;
        let host = self.clone();
        let usage = Arc::new(move || {
            let t = &host.0.table;
            let mut bytes = 0;
            let status = unsafe { t.pool_bytes.unwrap()(t.user_data, pool_id, &mut bytes) };
            if status == KAPSL_KV_STATUS_OK {
                usize::try_from(bytes).unwrap_or(usize::MAX)
            } else {
                usize::MAX
            }
        });
        unsafe { GgufExternalKvPool::from_raw(geometry, raw, bridge, usage) }
    }
}

struct Bridge {
    host: SharedPoolHost,
    pool: u64,
    slots: u32,
    // llama.cpp reuses sequence slots. The host requires fresh sequence ids.
    sequences: Mutex<HashMap<u64, u64>>,
    next_sequence: AtomicU64,
    release_failed: AtomicBool,
}

impl Drop for Bridge {
    fn drop(&mut self) {
        let t = &self.host.0.table;
        if self.pool != 0
            && unsafe { t.destroy_pool.unwrap()(t.user_data, self.pool) } != KAPSL_KV_STATUS_OK
        {
            self.host
                .0
                .pending_destroy
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(self.pool);
        }
    }
}

fn checked_u32(value: usize, field: &str) -> Result<u32, String> {
    u32::try_from(value).map_err(|_| format!("{field} exceeds the llama.cpp ABI range"))
}

impl Bridge {
    unsafe fn reserve(
        &self,
        key: u64,
        slot: u32,
        tokens: u32,
        flags: u32,
        table_out: *mut *mut u32,
        blocks: *mut u32,
    ) -> bool {
        if self.release_failed.load(Ordering::Acquire)
            || slot >= self.slots
            || table_out.is_null()
            || blocks.is_null()
        {
            return false;
        }
        let Some(request_id) = self.host.requests().get(&slot).copied() else {
            return false;
        };
        let t = &self.host.0.table;
        let mut seqs = self.sequences.lock().unwrap_or_else(|e| e.into_inner());
        let sequence = *seqs
            .entry(key)
            .or_insert_with(|| self.next_sequence.fetch_add(1, Ordering::Relaxed));
        let req = KapslKvReserveRequestV1 {
            struct_size: std::mem::size_of::<KapslKvReserveRequestV1>() as u32,
            flags,
            model_id: t.model_id,
            replica_id: t.replica_id,
            request_id,
            sequence_id: sequence,
            sequence_slot: slot,
            tokens_needed: tokens,
        };
        if !req.is_well_formed() {
            return false;
        }
        let mut out = std::mem::MaybeUninit::zeroed();
        if t.reserve.unwrap()(t.user_data, self.pool, &req, out.as_mut_ptr()) != KAPSL_KV_STATUS_OK
        {
            return false;
        }
        let result = out.assume_init();
        if result.struct_size < std::mem::size_of::<KapslKvReservationV1>() as u32
            || result.block_table_device.is_null()
            || result.logical_blocks == 0
        {
            return false;
        }
        *table_out = result.block_table_device;
        *blocks = result.logical_blocks;
        true
    }
}

unsafe extern "C" fn bridge_reserve(
    ctx: *mut c_void,
    key: u64,
    tokens: u32,
    table: *mut *mut u32,
    blocks: *mut u32,
) -> bool {
    ctx.cast::<Bridge>()
        .as_ref()
        .is_some_and(|b| b.reserve(key, 0, tokens, KAPSL_KV_RESERVE_UPLOAD, table, blocks))
}
unsafe extern "C" fn bridge_reserve_sequence(
    ctx: *mut c_void,
    key: u64,
    tokens: u32,
    table: *mut *mut u32,
    blocks: *mut u32,
) -> bool {
    let Ok(slot) = u32::try_from(key) else {
        return false;
    };
    ctx.cast::<Bridge>()
        .as_ref()
        .is_some_and(|b| b.reserve(key, slot, tokens, 0, table, blocks))
}
unsafe extern "C" fn bridge_commit(ctx: *mut c_void, table: *mut *mut u32) -> bool {
    let Some(b) = ctx.cast::<Bridge>().as_ref() else {
        return false;
    };
    let t = &b.host.0.table;
    !b.release_failed.load(Ordering::Acquire)
        && !table.is_null()
        && t.commit.unwrap()(t.user_data, b.pool, table) == KAPSL_KV_STATUS_OK
}
unsafe extern "C" fn bridge_release(ctx: *mut c_void, key: u64) {
    let Some(b) = ctx.cast::<Bridge>().as_ref() else {
        return;
    };
    let t = &b.host.0.table;
    let mut seqs = b.sequences.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&id) = seqs.get(&key) {
        if t.release.unwrap()(t.user_data, b.pool, id) == KAPSL_KV_STATUS_OK {
            seqs.remove(&key);
        } else {
            // llama.cpp's release callback returns void. Retire this bridge
            // so that a reused slot cannot inherit the old sequence.
            b.release_failed.store(true, Ordering::Release);
        }
    }
}
unsafe extern "C" fn bridge_touch(ctx: *mut c_void, key: u64) -> bool {
    let Some(b) = ctx.cast::<Bridge>().as_ref() else {
        return false;
    };
    let t = &b.host.0.table;
    let seqs = b.sequences.lock().unwrap_or_else(|e| e.into_inner());
    !b.release_failed.load(Ordering::Acquire)
        && seqs
            .get(&key)
            .is_some_and(|id| t.touch.unwrap()(t.user_data, b.pool, *id) == KAPSL_KV_STATUS_OK)
}

#[cfg(test)]
mod tests;
