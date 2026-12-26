# Pack manifest schema

| File | What it describes |
|---|---|
| `backend-pack.v1.json` | One pack's manifest, as the pack producer writes it. |
| `backend-index.v1.json` | The signed index a Kapsl release publishes: every pack's manifest plus the artifact's URL, size, SHA-256 and signature. |

Both are JSON Schema draft 2020-12. The fields are explained in
[`../CONTRACT.md`](../CONTRACT.md) and in the schema's descriptions. Examples
are in [`../examples`](../examples).

## Check a manifest

```sh
python -m pip install "jsonschema>=4.18"
python contract/tools/check_pack_manifest.py my-pack.json
python contract/tools/check_pack_manifest.py --index backend-index.json
```

The checker runs the schema, then these rules, which a JSON Schema cannot
express:

- `accelerator_requirements.kind` equals `accelerator_profile`.
- A native pack for `cuda` or `tensorrt` uses the governed device allocator,
  or declares `memory_behavior.device_allocation: "backend"`: it allocates its
  device memory itself. A pack that uses the governed allocator does not.
- `memory_behavior.synchronize_before_free` requires the governed device
  allocator; a scoped device allocator requires
  `memory_behavior.allocation_scope`.
- The entrypoint, a bootstrap installer and every packaged license have a
  checksum in `files`, and at least one license is packaged.
- `files_blake3`, when present, lists exactly the files in `files`.
- `aliases` do not repeat the backend id.
- `settings_schema` is itself a valid JSON Schema.
- `concurrent_runs` requires `capabilities.concurrent_inference`, and
  `memory.per_run` requires `concurrent_runs`.
- A container pack has no bootstrap installer, and does not take part in the
  engine's KV memory (`kv_participation`, `kv_mode: shared_pool`) in this
  version. The schema itself limits `container` to managed packs on Linux and
  requires the image to be pinned by digest.
- In an index: no pack appears twice with the same backend, profile, platform
  and version, and no id or alias names two different backends.

## Changes from the 0.3.2 index

Kapsl 0.3.2 read the same index with a private definition. Contract v1
differs in these ways, and 0.3.3 publishes new packs for it:

- `execution_mode` is `native` or `managed`; 0.3.2 wrote `external`.
- `adapter_abi` is required and names the transport: `kapsl-backend-v1` or
  `kapsl-managed-v1`.
- `formats`, `tasks`, `capabilities` and `memory_behavior` are required for
  every pack, not only native ones. Every pack reports planned, live and
  per-request memory.
- `kv_mode` is allowed for any backend.
- New: `aliases`, `limits`, `settings_schema` and `capabilities.openai_wire`.
- New after 0.3.3: `capabilities.elastic_memory`, for managed packs. An engine
  that does not know the field refuses the manifest, so a pack that declares it
  names only newer engines in `compatible_kapsl`.
- Unknown fields are refused.

## Added for 0.3.4

- `concurrent_runs` (`default_maximum`, optional `setting`) and
  `memory.per_run`: how many runs a model has at once, and whether each has
  its own weights and workspace. See "Settings" in
  [`../CONTRACT.md`](../CONTRACT.md).
- `container`: a managed pack may run its entrypoint inside an image pinned by
  digest (`image`, `image_bytes`, optional `shm_bytes`). Linux only. See
  "Running in a container" in [`../CONTRACT.md`](../CONTRACT.md).
