fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Prefer repo-bundled protoc, then PROTOC env, then PATH.
    let bundled = std::path::Path::new("../tools/protoc/bin/protoc.exe");
    if bundled.exists() {
        std::env::set_var("PROTOC", bundled);
    }

    println!("cargo:rerun-if-changed=../proto/semantic_cache.proto");
    tonic_prost_build::configure()
        .build_server(true)
        .build_client(true)
        .compile_protos(&["../proto/semantic_cache.proto"], &["../proto"])?;

    Ok(())
}
