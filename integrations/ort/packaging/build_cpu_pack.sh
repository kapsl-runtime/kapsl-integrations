#!/usr/bin/env bash
# Build the reproducible ORT CPU pack for this host's platform. Packs are built
# natively: linux-x86_64, linux-aarch64, macos-aarch64 or windows-x86_64 (Git Bash).
# Keep this script compatible with the bash 3.2 that macOS ships.
set -euo pipefail

: "${KAPSL_VERSION:?KAPSL_VERSION is required}"

repo_root="$(cd "$(dirname "$0")/../../.." && pwd)"
case "$(uname -s)-$(uname -m)" in
  Linux-x86_64)
    pack_platform=linux-x86_64
    target=x86_64-unknown-linux-gnu
    library_name=libkapsl_backend_ort.so
    ;;
  Linux-aarch64)
    pack_platform=linux-aarch64
    target=aarch64-unknown-linux-gnu
    library_name=libkapsl_backend_ort.so
    ;;
  Darwin-arm64)
    pack_platform=macos-aarch64
    target=aarch64-apple-darwin
    library_name=libkapsl_backend_ort.dylib
    ;;
  MINGW64_NT*-x86_64 | MSYS_NT*-x86_64)
    pack_platform=windows-x86_64
    target=x86_64-pc-windows-msvc
    library_name=kapsl_backend_ort.dll
    ;;
  *)
    echo "ORT CPU packs are built on linux-x86_64, linux-aarch64, macos-aarch64 or windows-x86_64 hosts, not $(uname -s) $(uname -m)." >&2
    exit 1
    ;;
esac

if [ -n "${KAPSL_PYTHON:-}" ]; then
  python_bin="$KAPSL_PYTHON"
elif [ "$pack_platform" = windows-x86_64 ]; then
  python_bin=python
else
  python_bin=python3
fi
case "$pack_platform" in
  linux-*) platform_commands="nm readelf" ;;
  macos-*) platform_commands="codesign nm" ;;
  windows-*) platform_commands="cygpath" ;;
esac
for command_name in cargo git rustc "$python_bin" $platform_commands; do
  if ! command -v "$command_name" >/dev/null 2>&1; then
    echo "$command_name is required to build an ORT CPU pack." >&2
    exit 1
  fi
done
if [ -n "${KAPSL_BACKEND_SIGNING_KEY:-}" ] && ! command -v openssl >/dev/null 2>&1; then
  echo "openssl is required to sign an ORT CPU pack." >&2
  exit 1
fi
if [ -n "${RUSTFLAGS:-}" ] || [ -n "${CARGO_ENCODED_RUSTFLAGS:-}" ]; then
  echo "Release packaging requires an unset RUSTFLAGS and CARGO_ENCODED_RUSTFLAGS." >&2
  exit 1
fi
if [ -n "${KAPSL_ORT_PACK_MACOS_SIGNING_HOOK:-}" ] && [ "$pack_platform" != macos-aarch64 ]; then
  echo "KAPSL_ORT_PACK_MACOS_SIGNING_HOOK applies to macOS packs only." >&2
  exit 1
fi

# Native tools on Windows take Windows paths; elsewhere paths pass through.
native_path() {
  if [ "$pack_platform" = windows-x86_64 ]; then
    cygpath -w "$1"
  else
    printf '%s\n' "$1"
  fi
}

packaging_toolchain="$(
  sed -nE 's/^[[:space:]]*channel[[:space:]]*=[[:space:]]*"([^"]+)".*/\1/p' \
    "$repo_root/rust-toolchain.toml" | head -n 1
)"
if [ "$packaging_toolchain" != "1.92.0" ]; then
  echo "ORT CPU packaging requires the reviewed Rust 1.92.0 toolchain pin." >&2
  exit 1
fi
export RUSTUP_TOOLCHAIN="$packaging_toolchain"
actual_rustc="$(rustc --version)"
if [[ ! "$actual_rustc" =~ ^rustc[[:space:]]1\.92\.0[[:space:]] ]]; then
  echo "ORT CPU packaging selected an unexpected compiler: $actual_rustc" >&2
  exit 1
fi

source_commit="$(git -C "$repo_root" rev-parse HEAD)"
source_date_epoch="$(git -C "$repo_root" show -s --format=%ct HEAD)"
output_dir="${KAPSL_ORT_PACK_OUTPUT_DIR:-$repo_root/dist/ort-cpu}"
build_root="${KAPSL_ORT_PACK_BUILD_DIR:-$repo_root/target/ort-cpu-packaging}"
notices_dir="$build_root/notices"
mkdir -p "$notices_dir"

export PYTHONDONTWRITEBYTECODE=1
packaging="$repo_root/integrations/ort/packaging"
if [ "$pack_platform" = linux-x86_64 ]; then
  # The original release path, with its Kapsl mirror of the runtime library.
  runtime_dir="$build_root/onnxruntime"
  runtime_library="$runtime_dir/libonnxruntime.so.1"
  mkdir -p "$runtime_dir"
  "$python_bin" "$packaging/fetch_ort_runtime.py" --output "$runtime_library"
else
  # The platform fetcher writes only into an empty directory, so fetch into a fresh
  # one and move the verified files over the previous run's inputs.
  runtime_dir="$build_root/onnxruntime-$pack_platform"
  fetched="$(mktemp -d "$build_root/onnxruntime-inputs.XXXXXX")"
  "$python_bin" "$packaging/fetch_ort_platform_runtime.py" \
    --platform "$pack_platform" \
    --output-dir "$(native_path "$fetched")"
  mkdir -p "$runtime_dir"
  for fetched_file in "$fetched"/*; do
    mv -f "$fetched_file" "$runtime_dir/"
  done
  rmdir "$fetched"
fi
# ort-sys links `-lonnxruntime` from ORT_LIB_LOCATION. The adapter records the
# runtime's own SONAME or install name, which is the file the pack ships.
case "$pack_platform" in
  linux-*)
    runtime_library="$runtime_dir/libonnxruntime.so.1"
    ln -sfn libonnxruntime.so.1 "$runtime_dir/libonnxruntime.so"
    ;;
  macos-*)
    runtime_library="$runtime_dir/libonnxruntime.1.23.2.dylib"
    ln -sfn libonnxruntime.1.23.2.dylib "$runtime_dir/libonnxruntime.dylib"
    ;;
  windows-*)
    # onnxruntime.lib is the import library the linker reads; only the DLL ships.
    runtime_library="$runtime_dir/onnxruntime.dll"
    ;;
esac

separator=$'\x1f'
rustflags="--remap-path-prefix=$(native_path "$repo_root")=."
case "$pack_platform" in
  linux-*)
    rustflags="${rustflags}${separator}-C${separator}link-arg=-Wl,--build-id=none"
    ;;
  macos-*)
    # Microsoft's arm64 runtime declares macOS 13.4; build the adapter for the same.
    export MACOSX_DEPLOYMENT_TARGET=13.4
    ;;
  windows-*)
    # Derive the PE timestamp from the image contents instead of the clock.
    rustflags="${rustflags}${separator}-C${separator}link-arg=/Brepro"
    ;;
esac
export CARGO_ENCODED_RUSTFLAGS="$rustflags"
export CARGO_INCREMENTAL=0
export CARGO_PROFILE_RELEASE_DEBUG=0
export CARGO_PROFILE_RELEASE_STRIP=symbols
export SOURCE_DATE_EPOCH="$source_date_epoch"

ORT_LIB_LOCATION="$(native_path "$runtime_dir")" \
ORT_PREFER_DYNAMIC_LINK=1 \
cargo build \
  --manifest-path "$(native_path "$repo_root/Cargo.toml")" \
  --package kapsl-backend-ort \
  --no-default-features \
  --features profile-cpu \
  --release \
  --locked \
  --target "$target" \
  --target-dir "$(native_path "$build_root/target")"

"$python_bin" "$packaging/generate_cargo_notices.py" \
  --manifest-path "$(native_path "$repo_root/Cargo.toml")" \
  --package kapsl-backend-ort \
  --target "$target" \
  --workspace-license "$(native_path "$repo_root/LICENSE")" \
  --supplemental-license-index \
    "$(native_path "$repo_root/integrations/ort/third_party/rust-license-supplements.json")" \
  --output "$(native_path "$notices_dir/RUST-DEPENDENCY-NOTICES")"

"$python_bin" "$packaging/fetch_ort_notices.py" \
  --output "$(native_path "$notices_dir/ONNX-RUNTIME-THIRD-PARTY-NOTICES")"

optional_args=()
if [ -n "${KAPSL_BACKEND_SIGNING_KEY:-}" ]; then
  : "${KAPSL_BACKEND_EXPECTED_PUBLIC_KEY:?KAPSL_BACKEND_EXPECTED_PUBLIC_KEY is required when signing}"
  optional_args+=(
    --signing-key "$(native_path "$KAPSL_BACKEND_SIGNING_KEY")"
    --expected-public-key "$KAPSL_BACKEND_EXPECTED_PUBLIC_KEY"
  )
fi
# MACOS SIGNING HOOK: on macOS the release passes an executable here. package_cpu.py
# runs it on staged copies of both dylibs after inspecting them and before archiving,
# so the archive and its hashes hold the Developer ID signatures.
if [ -n "${KAPSL_ORT_PACK_MACOS_SIGNING_HOOK:-}" ]; then
  optional_args+=(--macos-signing-hook "$KAPSL_ORT_PACK_MACOS_SIGNING_HOOK")
fi

# ${array[@]+...} keeps an empty array valid under `set -u` in bash 3.2.
"$python_bin" "$packaging/package_cpu.py" \
  --platform "$pack_platform" \
  --library "$(native_path "$build_root/target/$target/release/$library_name")" \
  --runtime-library "$(native_path "$runtime_library")" \
  --output-dir "$(native_path "$output_dir")" \
  --kapsl-version "$KAPSL_VERSION" \
  --source-commit "$source_commit" \
  --source-date-epoch "$source_date_epoch" \
  --repository-root "$(native_path "$repo_root")" \
  --cargo-notices "$(native_path "$notices_dir/RUST-DEPENDENCY-NOTICES")" \
  --ort-notices "$(native_path "$notices_dir/ONNX-RUNTIME-THIRD-PARTY-NOTICES")" \
  ${optional_args[@]+"${optional_args[@]}"}
