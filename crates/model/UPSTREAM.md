# Shared model source

Reused from the accepted Rust reference commit `33463871a163d6d53eb818ddc096ff6c3dc62b2e`:
`crates/neural-forge-model`. That crate was extracted from Neural Forge
`0ac89023d4800cf179a4d0c1850f2336573658af`. It retains AGPL-3.0-or-later.

Neural Forge's setting conversions are restored on `model::Network`; the
supervisor keeps its XDG-derived `model_dir` wrapper and re-exports this crate's
model API and shape table. The original setting round-trip test is retained.
