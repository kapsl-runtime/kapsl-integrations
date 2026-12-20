fn main() {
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
