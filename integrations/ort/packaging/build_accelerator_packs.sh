#!/usr/bin/env bash
set -euo pipefail

: "${KAPSL_VERSION:?KAPSL_VERSION is required}"
: "${KAPSL_CUDA_RUNTIME_ROOT:?KAPSL_CUDA_RUNTIME_ROOT is required}"
: "${KAPSL_CUDA_RUNTIME_PROVENANCE:?KAPSL_CUDA_RUNTIME_PROVENANCE is required}"
# Optional: a source-built runtime (../runtime/README.md), as PROFILE/ directories.
# Without it the packs carry the official ONNX Runtime GPU libraries.
governed_runtime_root="${KAPSL_ORT_GOVERNED_RUNTIME_ROOT:-}"

profiles="${KAPSL_ORT_PACK_PROFILES:-cuda12 tensorrt10}"
declare -A seen_profiles=()
selected_profiles=()
needs_tensorrt=0
for profile in $profiles; do
  case "$profile" in
    cuda12) ;;
    tensorrt10) needs_tensorrt=1 ;;
    *)
      echo "Unknown ORT accelerator release profile: $profile" >&2
      exit 1
      ;;
  esac
  if [ -n "${seen_profiles[$profile]:-}" ]; then
    echo "Duplicate ORT accelerator release profile: $profile" >&2
    exit 1
  fi
  seen_profiles[$profile]=1
  selected_profiles+=("$profile")
done
if [ "${#selected_profiles[@]}" -eq 0 ]; then
  echo "At least one ORT accelerator release profile is required." >&2
  exit 1
fi
if [ "$needs_tensorrt" = "1" ]; then
  : "${KAPSL_TENSORRT_RUNTIME_DIR:?KAPSL_TENSORRT_RUNTIME_DIR is required}"
  : "${KAPSL_TENSORRT_LICENSE_DIR:?KAPSL_TENSORRT_LICENSE_DIR is required}"
  : "${KAPSL_TENSORRT_RUNTIME_PROVENANCE:?KAPSL_TENSORRT_RUNTIME_PROVENANCE is required}"
fi

repo_root="$(cd "$(dirname "$0")/../../.." && pwd)"
if [ "$(uname -s)" != "Linux" ] || [ "$(uname -m)" != "x86_64" ]; then
  echo "ORT accelerator packs are currently built only on Linux x86_64." >&2
  exit 1
fi
for command_name in cargo git nm openssl patchelf python3 readelf; do
  if ! command -v "$command_name" >/dev/null 2>&1; then
    echo "$command_name is required to build ORT accelerator packs." >&2
    exit 1
  fi
done
if [ -n "${RUSTFLAGS:-}" ] || [ -n "${CARGO_ENCODED_RUSTFLAGS:-}" ]; then
  echo "Release packaging requires an unset RUSTFLAGS and CARGO_ENCODED_RUSTFLAGS." >&2
  exit 1
fi

packaging_toolchain="$({
  sed -nE 's/^[[:space:]]*channel[[:space:]]*=[[:space:]]*"([^"]+)".*/\1/p' \
    "$repo_root/rust-toolchain.toml" | head -n 1
})"
if [ "$packaging_toolchain" != "1.92.0" ]; then
  echo "ORT accelerator packaging requires the reviewed Rust 1.92.0 toolchain pin." >&2
  exit 1
fi
export RUSTUP_TOOLCHAIN="$packaging_toolchain"
actual_rustc="$(rustc --version)"
if [[ ! "$actual_rustc" =~ ^rustc[[:space:]]1\.92\.0[[:space:]] ]]; then
  echo "ORT accelerator packaging selected an unexpected compiler: $actual_rustc" >&2
  exit 1
fi

source_commit="$(git -C "$repo_root" rev-parse HEAD)"
source_date_epoch="$(git -C "$repo_root" show -s --format=%ct HEAD)"
output_dir="${KAPSL_ORT_PACK_OUTPUT_DIR:-$repo_root/dist/ort-accelerator}"
build_root="${KAPSL_ORT_PACK_BUILD_DIR:-$repo_root/target/ort-accelerator-packaging}"
notices_dir="$build_root/notices"
official_runtime_dir="$build_root/onnxruntime-gpu"
nvidia_license="${KAPSL_NVIDIA_LICENSE_FILE:-$KAPSL_CUDA_RUNTIME_ROOT/NVIDIA-CONTAINER-LICENSE}"
zlib_license="${KAPSL_ZLIB_LICENSE_FILE:-$KAPSL_CUDA_RUNTIME_ROOT/ZLIB-COPYRIGHT}"
mkdir -p "$notices_dir"

required_inputs=(
  "$KAPSL_CUDA_RUNTIME_ROOT"
  "$KAPSL_CUDA_RUNTIME_PROVENANCE"
  "$nvidia_license"
  "$zlib_license"
)
if [ "$needs_tensorrt" = "1" ]; then
  required_inputs+=(
    "$KAPSL_TENSORRT_RUNTIME_DIR"
    "$KAPSL_TENSORRT_LICENSE_DIR"
    "$KAPSL_TENSORRT_RUNTIME_PROVENANCE"
  )
fi
for required in "${required_inputs[@]}"; do
  if [ ! -e "$required" ]; then
    echo "Missing ORT accelerator packaging input: $required" >&2
    exit 1
  fi
done

export PYTHONDONTWRITEBYTECODE=1
if [ -z "$governed_runtime_root" ]; then
  mkdir -p "$official_runtime_dir"
  python3 "$repo_root/integrations/ort/packaging/fetch_ort_gpu_runtime.py" \
    --output-dir "$official_runtime_dir"
  ln -sfn libonnxruntime.so.1 "$official_runtime_dir/libonnxruntime.so"
fi

python3 "$repo_root/integrations/ort/packaging/generate_cargo_notices.py" \
  --manifest-path "$repo_root/Cargo.toml" \
  --package kapsl-backend-ort \
  --target x86_64-unknown-linux-gnu \
  --workspace-license "$repo_root/LICENSE" \
  --supplemental-license-index \
    "$repo_root/integrations/ort/third_party/rust-license-supplements.json" \
  --output "$notices_dir/RUST-DEPENDENCY-NOTICES"

python3 "$repo_root/integrations/ort/packaging/fetch_ort_notices.py" \
  --output "$notices_dir/ONNX-RUNTIME-THIRD-PARTY-NOTICES"

signing_args=()
if [ -n "${KAPSL_BACKEND_SIGNING_KEY:-}" ]; then
  : "${KAPSL_BACKEND_EXPECTED_PUBLIC_KEY:?KAPSL_BACKEND_EXPECTED_PUBLIC_KEY is required when signing}"
  signing_args=(
    --signing-key "$KAPSL_BACKEND_SIGNING_KEY"
    --expected-public-key "$KAPSL_BACKEND_EXPECTED_PUBLIC_KEY"
  )
fi

consume_args=()
if [ "${KAPSL_ORT_PACK_CONSUME_INPUT_LIBRARIES:-0}" = "1" ]; then
  consume_args=(--consume-input-libraries)
elif [ "${KAPSL_ORT_PACK_CONSUME_INPUT_LIBRARIES:-0}" != "0" ]; then
  echo "KAPSL_ORT_PACK_CONSUME_INPUT_LIBRARIES must be 0 or 1." >&2
  exit 1
fi

if [ "${#selected_profiles[@]}" -ne 1 ] && [ "${#consume_args[@]}" -ne 0 ]; then
  echo "Consuming runtime inputs requires selecting exactly one profile." >&2
  exit 1
fi

separator=$'\x1f'
export CARGO_ENCODED_RUSTFLAGS="--remap-path-prefix=${repo_root}=.${separator}-C${separator}link-arg=-Wl,--build-id=none"
export CARGO_INCREMENTAL=0
export CARGO_PROFILE_RELEASE_DEBUG=0
export CARGO_PROFILE_RELEASE_STRIP=symbols
export SOURCE_DATE_EPOCH="$source_date_epoch"

for profile in "${selected_profiles[@]}"; do
  feature="profile-${profile}"
  runtime_dir="$official_runtime_dir"
  if [ -n "$governed_runtime_root" ]; then
    runtime_dir="$governed_runtime_root/$profile"
    if [ ! -f "$runtime_dir/governed-runtime.json" ]; then
      echo "Missing governed ORT runtime provenance for $profile: $runtime_dir" >&2
      exit 1
    fi
    feature="${feature},scoped-provider-runtime"
  fi
  target_dir="$build_root/target-${profile}"
  ORT_LIB_LOCATION="$runtime_dir" \
  ORT_PREFER_DYNAMIC_LINK=1 \
  cargo build \
    --manifest-path "$repo_root/Cargo.toml" \
    --package kapsl-backend-ort \
    --no-default-features \
    --features "$feature" \
    --release \
    --locked \
    --target x86_64-unknown-linux-gnu \
    --target-dir "$target_dir"

  profile_args=()
  if [ "$profile" = "tensorrt10" ]; then
    profile_args=(
      --tensorrt-runtime-dir "$KAPSL_TENSORRT_RUNTIME_DIR"
      --tensorrt-license-dir "$KAPSL_TENSORRT_LICENSE_DIR"
      --tensorrt-runtime-provenance "$KAPSL_TENSORRT_RUNTIME_PROVENANCE"
    )
  fi
  python3 "$repo_root/integrations/ort/packaging/package_accelerator.py" \
    --profile "$profile" \
    --library "$target_dir/x86_64-unknown-linux-gnu/release/libkapsl_backend_ort.so" \
    --ort-runtime-dir "$runtime_dir" \
    --cuda-runtime-dir "$KAPSL_CUDA_RUNTIME_ROOT" \
    --cuda-runtime-provenance "$KAPSL_CUDA_RUNTIME_PROVENANCE" \
    --nvidia-license "$nvidia_license" \
    --zlib-license "$zlib_license" \
    --output-dir "$output_dir" \
    --kapsl-version "$KAPSL_VERSION" \
    --source-commit "$source_commit" \
    --source-date-epoch "$source_date_epoch" \
    --repository-root "$repo_root" \
    --cargo-notices "$notices_dir/RUST-DEPENDENCY-NOTICES" \
    --ort-notices "$notices_dir/ONNX-RUNTIME-THIRD-PARTY-NOTICES" \
    "${profile_args[@]}" \
    "${consume_args[@]}" \
    "${signing_args[@]}"
done
