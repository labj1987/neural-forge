# PTX generator source

Copied from the accepted Rust reference commit `33463871a163d6d53eb818ddc096ff6c3dc62b2e`:
the reference PTX generator. Its Rust generators and tests match
Neural Forge `0ac89023`'s `third_party/opendlss-nr/ptx`. The package/module name
and source-location documentation change here; the test interpreter's equivalent
guard is expressed with `is_some_and` to satisfy this toolchain's clippy.

OpenDLSS-NR by maan, commit `9d08f4184bbcb9d858e2fb7a7834ec0837a9d2f1`,
is MIT. `LICENSE` and the original `NOTICE` are preserved. The generated-code
SHA-256 pin remains `9cf96ddc545c5cc81414c2ce91c5c830db3e069688b5f4bac5c055ec086e29de`.
