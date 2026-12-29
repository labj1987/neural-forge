//! Complete shader/marker expansion of Linux build_network.py, in Rust.
//! Original tables and build rules: mochizuki0323 (MIT).

use crate::Model;
use serde_json::{Map, Value};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shader {
    /// Relative to this crate's shaders directory.
    pub source: String,
    pub defines: Vec<String>,
}

/// All network, temporal, grade, motion and runtime outputs for one shader set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuildPlan {
    /// Output paths relative to the shader set directory.
    pub shaders: BTreeMap<String, Shader>,
    pub markers: BTreeMap<String, String>,
}

fn object(v: &Value) -> Result<&Map<String, Value>, String> {
    v.as_object().ok_or_else(|| "invalid AMD pipeline object".into())
}

fn string(v: &Value) -> Result<String, String> {
    v.as_str().map(str::to_owned).ok_or_else(|| "invalid AMD pipeline string".into())
}

fn strings(v: &Value) -> Result<Vec<String>, String> {
    v.as_array().ok_or("invalid AMD pipeline list")?.iter().map(string).collect()
}

fn pipeline(v: &Value) -> Result<Shader, String> {
    Ok(Shader { source: format!("rdna4/{}", string(&v["source"])?), defines: strings(&v["defines"])? })
}

fn derive(base: &Shader, change: &Value) -> Result<Shader, String> {
    let mut shader = base.clone();
    if let Some(remove) = change.get("remove") {
        let remove = strings(remove)?;
        shader.defines.retain(|d| !remove.contains(d));
    }
    if let Some(add) = change.get("add") {
        shader.defines.extend(strings(add)?);
    }
    Ok(shader)
}

fn get<'a>(pipelines: &'a BTreeMap<String, Shader>, name: &str) -> Result<&'a Shader, String> {
    pipelines.get(name).ok_or_else(|| format!("unknown AMD pipeline {name}"))
}

impl BuildPlan {
    pub fn new(model: Model) -> Result<Self, String> {
        let mut table: Value = serde_json::from_str(include_str!("../shaders/rdna4/pipelines.json")).map_err(|e| e.to_string())?;
        let defaults: BTreeMap<_, _> = object(&table["pipelines"])?.iter().map(|(n, p)| Ok((n.clone(), pipeline(p)?))).collect::<Result<_, String>>()?;
        let mut pipelines = defaults.clone();
        let overlay: Option<Value> = match model {
            Model::FullOptimized => Some(serde_json::from_str(include_str!("../shaders/rdna4/pipelines-CC_SILVER_AARDWOLD_OPTIMIZED.json"))),
            Model::SmallOptimized => Some(serde_json::from_str(include_str!("../shaders/rdna4/pipelines-CC_SMALL_FP8_OPTIMIZED.json"))),
            _ => None,
        }
        .transpose()
        .map_err(|e| e.to_string())?;
        if let Some(overlay) = &overlay {
            for (name, change) in object(&overlay["change"])? {
                pipelines.insert(name.clone(), derive(get(&defaults, name)?, change)?);
            }
            for (name, change) in object(&overlay["new"])? {
                let shader = if change.get("source").is_some() { pipeline(change)? } else { derive(get(&defaults, &string(&change["base"])?)?, change)? };
                pipelines.insert(name.clone(), shader);
            }
            if let Some(omit) = overlay.get("omit") {
                for name in strings(omit)? {
                    if pipelines.remove(&name).is_none() {
                        return Err(format!("cannot omit missing AMD pipeline {name}"));
                    }
                }
            }
            if let Some(markers) = overlay.get("markers") {
                for (name, value) in object(markers)? {
                    table["markers"][name] = value.clone();
                }
            }
        }
        let mut result = Self { shaders: BTreeMap::new(), markers: BTreeMap::new() };
        for (name, text) in object(&table["markers"])? {
            let text = if text.is_array() { strings(text)?.join("\n") } else { string(text)? };
            result.markers.insert(name.clone(), text + "\n");
        }
        let constants = result.markers.get("shader-constants.txt").ok_or("no AMD shader constants")?.clone();
        if constants.lines().any(|l| l == "post_no_out1 1") && !get(&pipelines, "fswinimagepost32")?.defines.iter().any(|d| d == "NR_POST_NO_OUT1=1") {
            return Err("AMD post_no_out1 disagrees with the post kernel".into());
        }
        for (name, shader) in &pipelines {
            result.shaders.insert(format!("g_{name}.spv"), shader.clone());
        }
        let mut variants = BTreeMap::new();
        for (name, variant) in object(&table["variants"])? {
            let shader = derive(get(&pipelines, &string(&variant["base"])?)?, variant)?;
            result.shaders.insert(format!("temporal/{name}.spv"), shader.clone());
            variants.insert(name.clone(), shader);
        }
        let grade = &table["style_grade"];
        for (suffix, add) in [("_grade", &grade["add"]), ("_grade_accel", &grade["accel_add"])] {
            for name in strings(&grade["pipelines"])? {
                let mut shader = get(&pipelines, &name)?.clone();
                shader.defines.extend(strings(add)?);
                result.shaders.insert(format!("g_{name}{suffix}.spv"), shader);
            }
            for name in strings(&grade["variants"])? {
                let mut shader = get(&variants, &name)?.clone();
                shader.defines.extend(strings(add)?);
                result.shaders.insert(format!("temporal/{name}{suffix}.spv"), shader);
            }
        }
        for name in ["motion_luma", "motion_estimate"] {
            result.shaders.insert(format!("temporal/{name}.spv"), Shader { source: format!("passes/{name}.comp"), defines: vec![] });
        }
        result.markers.insert("temporal/shader-constants.txt".into(), constants.clone());
        let matching = |define: &str| pipelines.iter().filter(|(_, s)| s.defines.iter().any(|d| d == define)).map(|(n, _)| n.as_str()).collect::<Vec<_>>();
        let consth = matching("NR_CONSTH=1");
        if !consth.is_empty() {
            result.markers.insert("const-heads.txt".into(), consth.join("\n") + "\n");
        }
        if let Some(overlay) = overlay {
            let fixp = matching("NR_FIXP=1");
            if !fixp.is_empty() || model == Model::FullOptimized {
                result.markers.insert("fixed-attention.txt".into(), fixp.join("\n") + "\n");
            }
            let q4 = matching("NR_SWQ4=1");
            if !q4.is_empty() {
                result.markers.insert("int4-qkv.txt".into(), q4.join("\n") + "\n");
            }
            if let Some(routes) = overlay.get("routes") {
                let mut lines = Vec::new();
                for route in routes.as_array().ok_or("invalid AMD routes")? {
                    let suffix = string(&route["suffix"])?;
                    let kernels = strings(&route["kernels"])?;
                    for k in &kernels {
                        get(&pipelines, &format!("{k}{suffix}"))?;
                    }
                    let blocks = route["blocks"]
                        .as_array()
                        .ok_or("invalid AMD route blocks")?
                        .iter()
                        .map(|b| b.as_i64().map(|n| n.to_string()).ok_or("invalid AMD route block".to_owned()))
                        .collect::<Result<Vec<_>, _>>()?;
                    lines.push(format!("{suffix} {} : {}", kernels.join(" "), blocks.join(" ")));
                }
                if !lines.is_empty() {
                    result.markers.insert("block-routes.txt".into(), lines.join("\n") + "\n");
                }
            }
        } else {
            for name in ["runtime_alpha", "runtime_depth", "runtime_blit"] {
                result.shaders.insert(format!("runtime/{name}.spv"), Shader { source: format!("passes/{name}.comp"), defines: vec![] });
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_variants_and_routes() {
        let base = BuildPlan::new(Model::Full).unwrap();
        assert_eq!(base, BuildPlan::new(Model::Small).unwrap());
        assert!(base.shaders.contains_key("temporal/temporal_post_fp32h16_grade_accel.spv"));
        assert!(base.shaders.contains_key("runtime/runtime_blit.spv"));
        for model in [Model::SmallOptimized, Model::FullOptimized] {
            let plan = BuildPlan::new(model).unwrap();
            assert!(plan.shaders.contains_key("g_fswin32p.spv"));
            assert!(!plan.shaders.keys().any(|name| name.starts_with("runtime/")));
            assert!(plan.markers["block-routes.txt"].contains("p fswin32 fswin32nh :"));
            // New entries derive from the ORIGINAL table, not its modified copy.
            let p = &plan.shaders["g_fswin32p.spv"];
            assert!(!p.defines.contains(&"NR_K_REGS=1".into()));
            assert!(p.defines.contains(&"NR_SILVER_PAIR=1".into()));
        }
    }
}
