// Builds the Lab's C++ core with CMake and links it (no Qt: this is the terminal app).
fn main() {
    let core = cmake::Config::new("../core")
        .define("HNXLAB_TESTS", "OFF")
        .define("CMAKE_BUILD_TYPE", "Release")
        .build_target("hnxlab_core")
        .build();
    println!("cargo:rustc-link-search=native={}/build", core.display());
    println!("cargo:rustc-link-lib=static=hnxlab_core");
    for lib in ["curl", "sqlite3", "crypto", "stdc++"] {
        println!("cargo:rustc-link-lib={lib}");
    }
    println!("cargo:rerun-if-changed=../core/src");
    println!("cargo:rerun-if-changed=../core/include");
    println!("cargo:rerun-if-changed=../core/CMakeLists.txt");
}
