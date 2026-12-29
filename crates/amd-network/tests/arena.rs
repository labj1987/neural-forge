use neural_forge_amd_network::arena::{Accesses, Dispatch, Layout, Probe, Span};
use std::{
    collections::BTreeMap,
    io::Write,
    path::Path,
    process::{Command, Stdio},
};
mod common;

struct Fixture {
    sizes: BTreeMap<i32, u64>,
    offsets: BTreeMap<i32, u64>,
    zero: BTreeMap<i32, u64>,
    access: Accesses,
    dead: BTreeMap<i32, u32>,
    dispatch: Vec<Dispatch>,
}
impl Fixture {
    fn probe(&self) -> Probe<'_> {
        Probe { sizes: &self.sizes, overread: &self.zero, plain_offsets: &self.offsets, accesses: &self.access, dead: &self.dead, dispatches: &self.dispatch }
    }
    fn new(seed: u32, joined: bool) -> Self {
        let mut f = Self {
            sizes: BTreeMap::new(),
            offsets: BTreeMap::new(),
            zero: BTreeMap::new(),
            access: Accesses::default(),
            dead: BTreeMap::new(),
            dispatch: Vec::new(),
        };
        for i in 0..24 {
            f.dispatch.push(Dispatch { steps: Span { first: i * 4, last: i * 4 + 3 }, persistent: i % 4 == 3, joined: joined && i % 3 != 2 && i < 23 });
        }
        let mut rng = seed;
        let mut next = || {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            rng
        };
        let mut offset = 0;
        for k in 0..80 {
            // Both sides of the cold-memory threshold and non-aligned lengths.
            let bytes = [257, 65537, 1_048_575, 8_388_607, 8_388_608, 16_777_217][(next() % 6) as usize];
            f.sizes.insert(k, bytes);
            f.offsets.insert(k, offset);
            offset += bytes.div_ceil(256) * 256;
            let first = next() % 92;
            f.access.note(k, first);
            f.access.note(k, (first + next() % 18).min(95));
        }
        // Three outputs inside a merged DF run; the third takes the first's
        // memory, with all of them live through the merged dispatch.
        for (k, first) in [(80, 92), (81, 93), (82, 94)] {
            f.sizes.insert(k, 512);
            f.offsets.insert(k, offset);
            offset += 512;
            f.access.note(k, first);
            f.access.note(k, first + 1);
        }
        f.zero.insert(7, f.sizes[&7] + 1024);
        f.sizes.insert(90, 4096);
        f.offsets.insert(90, offset);
        f.access.note(90, 20);
        f.dead.insert(90, 20);
        f.sizes.insert(91, 0);
        f.offsets.insert(91, f.offsets[&2] + 128);
        f.access.note(91, 1);
        f.access.note(91, 90);
        f
    }
}

#[test]
fn live_ranges_never_share_bytes_and_zero_tails_stay_reserved() {
    for seed in 0..100 {
        for joined in [false, true] {
            let f = Fixture::new(seed, joined);
            let l = Layout::new(f.probe()).unwrap();
            assert_eq!(l.offsets[&80], l.offsets[&82]);
            assert!(l.dead.contains(&90));
            assert!(l.offsets[&90] >= 0xf0000000);
            assert_eq!(l.offsets[&91], l.offsets[&2] + 128);
            for (&a, &na) in &f.sizes {
                if na == 0 || a >= 80 {
                    continue;
                }
                let mut sa = f.access.0[&a];
                // Work in final-dispatch units; a joined stretch extends last use.
                sa.first /= 4;
                sa.last /= 4;
                while f.dispatch[sa.last as usize].joined {
                    sa.last += 1;
                }
                if a == 7 {
                    sa = Span { first: 0, last: 24 };
                }
                if a == 2 {
                    sa.first = 0;
                    sa.last = sa.last.max(22);
                    while sa.last < 24 && f.dispatch[sa.last as usize].joined {
                        sa.last += 1;
                    }
                }
                let na = na.max(f.zero.get(&a).copied().unwrap_or(0));
                assert!(l.offsets[&a] + na <= l.bytes);
                for (&b, &nb) in &f.sizes {
                    if b <= a || b >= 80 || nb == 0 {
                        continue;
                    }
                    let mut sb = f.access.0[&b];
                    sb.first /= 4;
                    sb.last /= 4;
                    while f.dispatch[sb.last as usize].joined {
                        sb.last += 1;
                    }
                    if b == 7 {
                        sb = Span { first: 0, last: 24 };
                    }
                    if b == 2 {
                        sb.first = 0;
                        sb.last = sb.last.max(22);
                        while sb.last < 24 && f.dispatch[sb.last as usize].joined {
                            sb.last += 1;
                        }
                    }
                    if sa.first <= sb.last && sb.first <= sa.last {
                        let nb = nb.max(f.zero.get(&b).copied().unwrap_or(0));
                        assert!(l.offsets[&a] + na <= l.offsets[&b] || l.offsets[&b] + nb <= l.offsets[&a], "live aliases {seed} {joined} {a} {b}");
                    }
                }
            }
        }
    }
}

#[test]
fn malformed_probes_and_address_overflow_fail() {
    let mut f = Fixture::new(1, false);
    f.dispatch.last_mut().unwrap().joined = true;
    assert!(Layout::new(f.probe()).is_err());
    f.dispatch.last_mut().unwrap().joined = false;
    f.sizes.insert(0, u64::MAX);
    assert!(Layout::new(f.probe()).is_err());
    f.sizes.insert(0, 0xf0000000);
    assert!(Layout::new(f.probe()).is_err());
    f.sizes.insert(0, 256);
    f.offsets.insert(91, u64::MAX - 4);
    assert!(Layout::new(f.probe()).is_err());
}

fn oracle_source() -> String {
    let graph = common::graph();
    let begin = graph.find("        // Each value's dispatch range:").unwrap();
    let end = begin + graph[begin..].find("        return 3;").unwrap();
    let body = &graph[begin..end];
    common::oracle_template("arena.cpp.in").replace("@BODY@", body)
}

#[test]
#[ignore = "explicit original-source C++ arena oracle; run through the build wrapper"]
fn arena_offsets_match_original_host() {
    let tracker = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.tracker");
    let temp = tempfile::Builder::new().prefix("arena-oracle-").tempdir_in(tracker).unwrap();
    let cpp = temp.path().join("main.cpp");
    let binary = temp.path().join("oracle");
    std::fs::write(&cpp, oracle_source()).unwrap();
    assert!(Command::new("c++").args(["-std=c++17", "-O2"]).arg(cpp).arg("-o").arg(&binary).status().unwrap().success());
    for seed in 0..100 {
        for joined in [false, true] {
            let f = Fixture::new(seed, joined);
            let l = Layout::new(f.probe()).unwrap();
            let mut input = format!("{} {}\n", f.dispatch.len(), f.sizes.len());
            for d in &f.dispatch {
                input.push_str(&format!("{} {} {} {}\n", d.steps.first, d.steps.last, u8::from(d.persistent), u8::from(d.joined)));
            }
            for (k, n) in &f.sizes {
                let s = f.access.0[k];
                input.push_str(&format!(
                    "{k} {n} {} {} {} {} {}\n",
                    f.offsets[k],
                    s.first,
                    s.last,
                    f.zero.get(k).copied().unwrap_or(0),
                    f.dead.get(k).copied().map(i64::from).unwrap_or(-1)
                ));
            }
            let mut child = Command::new(&binary).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
            child.stdin.take().unwrap().write_all(input.as_bytes()).unwrap();
            let out = child.wait_with_output().unwrap();
            assert!(out.status.success());
            let original = String::from_utf8(out.stdout)
                .unwrap()
                .lines()
                .filter(|l| l.starts_with("bytes ") || l.starts_with("offset "))
                .map(|l| format!("{l}\n"))
                .collect::<String>();
            let mut rust = format!("bytes {}\n", l.bytes);
            for (k, n) in l.offsets {
                rust.push_str(&format!("offset {k} {n}\n"));
            }
            assert_eq!(rust, original, "seed {seed} joined {joined}");
        }
    }
    println!("200 arena probes byte-identical to original C++ placement, including joined spans, zero tails, dead slots, unsized aliases and ping-pong");
}
