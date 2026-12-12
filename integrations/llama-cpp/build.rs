fn main() {
    println!("cargo:rustc-check-cfg=cfg(kapsl_llama_external_pool_sdk)");
    let contract_enabled = std::env::var_os("CARGO_FEATURE_EXTERNAL_POOL_CONTRACT").is_some();
    if contract_enabled {
        println!("cargo:rustc-cfg=kapsl_llama_external_pool_sdk");
    }
    // A macOS pack names its library by @rpath, as the ORT pack does, instead
    // of the build machine's target path.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!(
            "cargo:rustc-cdylib-link-arg=-Wl,-install_name,@rpath/libkapsl_backend_llama_cpp.dylib"
        );
    }
}
