//! Rust port of nr_native_plan.cpp (mochizuki0323, MIT).
//! Raster axes and host tensor axes deliberately have different orders.

use crate::Model;
use std::fmt::Write;

/// One layer, in the original host's scalar order. Sizes are tensor axes
/// (height, width), grids are Vulkan (x, y, z); no pixels are rotated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Step {
    pub block: i32,
    pub layer: i32,
    pub divisor: i32,
    pub extent: [u32; 2],
    pub tokens: u64,
    pub grid: [u32; 3],
    pub channels: i32,
    pub heads: i32,
    pub input_channels: i32,
    pub output_channels: i32,
    pub shifted: i32,
    pub input_count: i32,
    pub inputs: [i32; 2],
    pub kind: String,
    pub kernel: String,
    pub shift: [i32; 2],
}

impl Step {
    fn parse(row: &str, shift: [i32; 2]) -> Result<Self, String> {
        let f: Vec<_> = row.split_whitespace().collect();
        if f.len() != 19 {
            return Err("invalid compiled AMD plan row".into());
        }
        let n = |i: usize| f[i].parse::<i32>().map_err(|_| format!("invalid AMD plan scalar {}", f[i]));
        Ok(Self {
            block: n(0)?,
            layer: n(1)?,
            divisor: n(2)?,
            extent: [n(3)?.try_into().map_err(|_| "negative plan extent")?, n(4)?.try_into().map_err(|_| "negative plan extent")?],
            tokens: f[5].parse().map_err(|_| "invalid plan token count")?,
            grid: [
                n(6)?.try_into().map_err(|_| "negative grid")?,
                n(7)?.try_into().map_err(|_| "negative grid")?,
                n(8)?.try_into().map_err(|_| "negative grid")?,
            ],
            channels: n(9)?,
            heads: n(10)?,
            input_channels: n(11)?,
            output_channels: n(12)?,
            shifted: n(13)?,
            input_count: n(14)?,
            inputs: [n(15)?, n(16)?],
            kind: f[17].into(),
            kernel: f[18].into(),
            shift,
        })
    }
}

/// Native working extent and ordered layer plan. Creation does no Vulkan work.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    /// Raster width, height after the reference padding probe.
    pub working: [u32; 2],
    pub reductions: [u32; 2],
    pub fingerprint: &'static str,
    pub steps: Vec<Step>,
}

impl Plan {
    pub fn new(source: [u32; 2], model: Model) -> Result<Self, String> {
        if source.into_iter().any(|n| n == 0 || n > 16384) {
            return Err("AMD network source dimensions must be within 1..16384".into());
        }
        let records = records(model)?;
        let (_, reductions) = walk(&records, source)?;
        if reductions.into_iter().any(|n| n >= 16) {
            return Err("invalid AMD native reduction count".into());
        }
        let mut alignment = reductions.map(|n| 1u32 << n);
        for i in 0..2 {
            if up(source[i].div_ceil(2), 4) % 8 == 4 {
                alignment[i] *= 2;
            }
        }
        let mut working = [up(source[0], alignment[0]).max(320), up(source[1], alignment[1]).max(320)];
        if working[1].is_multiple_of(alignment[1] * 4) && working[0].is_multiple_of(alignment[0] * 4) {
            working[0] += alignment[0];
        }
        let (steps, _) = walk(&records, working)?;
        Ok(Self {
            working,
            reductions,
            fingerprint: if model.is_small() {
                "b584f69e44ee85908f5c383600596e7e3636c8f1d66e7ea3a0b9177a4462ed4c"
            } else {
                "ce136b3b3635ecf438315aedaf5aef26d3d780bdc81d44ec58355fe29deb8efb"
            },
            steps,
        })
    }

    /// Byte-compatible text accepted by the original C++ host.
    pub fn text(&self) -> String {
        let mut text = String::new();
        for s in &self.steps {
            writeln!(
                text,
                "{} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {}",
                s.block,
                s.layer,
                s.divisor,
                s.extent[0],
                s.extent[1],
                s.tokens,
                s.grid[0],
                s.grid[1],
                s.grid[2],
                s.channels,
                s.heads,
                s.input_channels,
                s.output_channels,
                s.shifted,
                s.input_count,
                s.inputs[0],
                s.inputs[1],
                s.kind,
                s.kernel,
                s.shift[0],
                s.shift[1]
            )
            .expect("write to String");
        }
        text
    }
}

struct Record {
    step: Step,
    operation: String,
    skip: i32,
    original: bool,
}

fn records(model: Model) -> Result<Vec<Record>, String> {
    let table = if model.is_small() { include_str!("../tables/small.txt") } else { include_str!("../tables/full.txt") };
    table
        .lines()
        .map(|line| {
            let (row, tail) = line.split_once(" | ").ok_or("invalid compiled AMD table")?;
            let f: Vec<_> = tail.split_whitespace().collect();
            if f.len() != 5 {
                return Err("invalid compiled AMD shape record".into());
            }
            let number = |i: usize| f[i].parse::<i32>().map_err(|_| "invalid compiled AMD shape scalar".to_owned());
            Ok(Record {
                step: Step::parse(row, [number(3)?, number(4)?])?,
                operation: f[0].into(),
                skip: number(1)?,
                original: f[2].parse().map_err(|_| "invalid compiled AMD shape flag")?,
            })
        })
        .collect()
}

fn up(n: u32, a: u32) -> u32 {
    n.div_ceil(a) * a
}

fn walk(records: &[Record], raster: [u32; 2]) -> Result<(Vec<Step>, [u32; 2]), String> {
    let source = [raster[1], raster[0]];
    let mut current = source;
    let mut previous = current;
    let mut reductions = [0, 0];
    let mut last_block = -1;
    let mut shapes: Vec<([u32; 2], [u32; 2])> = Vec::new();
    let mut steps = Vec::new();
    for r in records {
        let mut s = r.step.clone();
        if s.block != last_block {
            reductions[0] += u32::from(current[1] < previous[1]);
            reductions[1] += u32::from(current[0] < previous[0]);
            previous = current;
            last_block = s.block;
        }
        let mut out = current;
        match r.operation.as_str() {
            "Pre" | "Down" | "FinalHead" => out = current.map(|n| up(n.div_ceil(2), 4)),
            "SwinUp" | "DecoderUp" => {
                let skip = usize::try_from(r.skip).ok().and_then(|i| shapes.get(i)).ok_or("invalid compiled AMD skip edge")?;
                out = if r.original { skip.0 } else { skip.1 };
                if r.operation == "SwinUp" && s.output_channels == 32 {
                    out = out.map(|n| up(n, 8));
                }
            }
            "Post" => out = source,
            "Plain" => (),
            _ => return Err("unknown compiled AMD shape operation".into()),
        }
        let plan = match r.operation.as_str() {
            "FinalHead" => out,
            "DecoderUp" => out.map(|n| up(n, 4)),
            "Post" => source.map(|n| n / 2),
            _ => current,
        };
        s.extent = plan;
        let tokens = if s.kind.starts_with("CCVit1D") { plan } else { plan.map(|n| up(n, 8)) };
        s.tokens = u64::from(tokens[0]) * u64::from(tokens[1]);
        let grid = if r.operation == "Post" || r.operation == "SwinUp" { out } else { plan };
        s.grid = [((i64::from(grid[1]) - 4 * i64::from(s.shift[0]) + 7) / 8) as u32, ((i64::from(grid[0]) - 4 * i64::from(s.shift[1]) + 7) / 8) as u32, 1];
        shapes.push((current, out));
        current = out;
        steps.push(s);
    }
    Ok((steps, reductions))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_padding_and_layer_counts() {
        // Values observed from the unmodified original C++ planner, not from a
        // second implementation of the padding formula in this test.
        for model in Model::ALL {
            let plan = Plan::new([1920, 1080], model).unwrap();
            assert_eq!(plan.working, [1920, 1152]);
            assert_eq!(plan.reductions, [6, 6]);
            assert_eq!(plan.steps.len(), if model.is_small() { 76 } else { 152 });
            assert_eq!(Plan::new([2560, 1440], model).unwrap().working, [2560, 1472]);
            assert_eq!(Plan::new([512, 512], model).unwrap().working, [576, 512]);
            let tiny = Plan::new([1, 1], model).unwrap();
            assert_eq!(tiny.working, [322, 320]);
            assert_eq!(tiny.reductions, [0, 0]);
            for extent in [[0, 1], [1, 0], [16385, 1440], [u32::MAX, u32::MAX]] {
                assert!(Plan::new(extent, model).is_err());
            }
        }
    }
}
