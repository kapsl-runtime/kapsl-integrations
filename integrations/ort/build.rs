fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-check-cfg=cfg(kapsl_ort_refusal_throws)");
    // The CUDA pack reports a device allocation the engine refuses to ONNX Runtime
    // as a C++ exception (src/allocator/refusal.cpp). The TensorRT pack does not:
    // whether an exception may pass through TensorRT's frames is not checked on a
    // GPU yet, so there a refusal stays a null pointer.
    let feature = |name: &str| std::env::var_os(format!("CARGO_FEATURE_{name}")).is_some();
    if feature("PROFILE_CUDA12") && !feature("PROFILE_TENSORRT10") {
        println!("cargo:rerun-if-changed=src/allocator/refusal.cpp");
        cc::Build::new()
            .cpp(true)
            .file("src/allocator/refusal.cpp")
            .compile("kapsl_ort_refusal");
        println!("cargo:rustc-cfg=kapsl_ort_refusal_throws");
    }

    // Build scripts run on the build host, so `#[cfg(target_os)]` here would name the
    // host. Link arguments must follow the target being built.
    // Packs keep ONNX Runtime beside the adapter, so the adapter looks there first.
    match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("linux") => println!("cargo:rustc-cdylib-link-arg=-Wl,-rpath,$ORIGIN"),
        Ok("macos") => {
            println!(
                "cargo:rustc-cdylib-link-arg=-Wl,-install_name,@rpath/libkapsl_backend_ort.dylib"
            );
            println!("cargo:rustc-cdylib-link-arg=-Wl,-rpath,@loader_path");
        }
        // Windows resolves onnxruntime.dll beside the adapter when the host loads it
        // with LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR; a DLL has no run path.
        _ => {}
    }
}
