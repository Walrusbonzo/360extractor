use std::path::PathBuf;

fn main() {
    let mut includes = Vec::new();
    for lib in ["libavformat", "libavcodec", "libavutil"] {
        let l = pkg_config::Config::new()
            .atleast_version(match lib {
                "libavutil" => "59",
                _ => "61",
            })
            .probe(lib)
            .unwrap_or_else(|e| panic!("{lib} development files not found ({e}); install ffmpeg"));
        includes.extend(l.include_paths);
    }
    println!("cargo:rerun-if-changed=wrapper.h");
    let mut b = bindgen::Builder::default()
        .header("wrapper.h")
        .allowlist_function("(av|avformat|avcodec)_.*")
        .allowlist_type("(AV|Av).*")
        .allowlist_var("(AV|FF)_.*")
        .default_enum_style(bindgen::EnumVariation::Consts)
        .prepend_enum_name(false)
        .derive_default(true)
        .layout_tests(false)
        .generate_comments(false)
        .parse_callbacks(Box::new(bindgen::CargoCallbacks::new()));
    for i in includes {
        b = b.clang_arg(format!("-I{}", i.display()));
    }
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("bindings.rs");
    b.generate().expect("generating FFmpeg bindings").write_to_file(out).unwrap();
}
