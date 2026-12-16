//! Where the network runs in a frame (the `placement` setting and each pass's `pass<N>_placement`;
//! docs/NATIVE_BACKEND.md, "Where the model runs").
//!
//! There are three stages, in the frame's order: before the upscaler (the hold inside DLSS's command buffer or
//! the split in front of it, at the render size), after DLSS's output (the hold right after DLSS's output
//! kernel, at the output size, before the game's post-processing and HUD), and at present (the
//! after-the-upscaler path on the presented frame, HUD included). [`stage_of`] resolves one pass's setting for
//! what the frame offers ([`Frame`]); [`Plan::of`] does every pass and makes the result sound:
//!
//! - Passes run in order, so a pass never runs at an earlier stage than the one before it: it is moved to that
//!   pass's stage.
//! - The present stage does not run beside the holds in one frame: the network is built for one set of sizes
//!   at a time, the after-the-upscaler path takes it only while no hold has used it for a second
//!   (`native::Loader::claim_post`), and its 8-bit proxy is made after the holds' frame is presented. Passes
//!   at present after passes in a hold move to the last hold's stage (after DLSS when its output is
//!   learnable, else before the upscaler).
//!
//! Each move is logged once. Each stage then runs one contiguous group of passes with their own settings and
//! its own histories (a hold's resources per stage: `Session::res` and `Session::res_after`).
//!
//! The settings group (#73; [`plan_for`]): a frame whose first pass runs before the upscaler runs the Passes
//! setting's count; one whose first pass does not (after DLSS's output or on the finished frame, by the setting, by
//! Auto with Ray Reconstruction or by a fall-back) runs the After DLSS group's count. Passes are never placed
//! earlier than pass 1, so pass 1's stage is the same with either count. The passes after DLSS take the group's
//! values (`native::stage_passes`, `native_post`), each pass's own overrides first.

use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};

use neural_forge_protocol::enums::{placement, settings_group};
use neural_forge_protocol::{Placements, MAX_PASSES};

/// A stage of the frame the network can run at, in the frame's order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Stage {
    /// Before the upscaler, at DLSS's input (render) size.
    Before,
    /// After DLSS's output kernel, at the output size, before the game's HUD.
    Upscaled,
    /// At present, on the presented frame (the after-the-upscaler path).
    Present,
}

impl Stage {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Stage::Before => "before the upscaler",
            Stage::Upscaled => "after DLSS",
            Stage::Present => "at present",
        }
    }
}

/// What a frame offers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Frame {
    /// DLSS Ray Reconstruction runs (its input is the noisy frame: nothing is held before it).
    pub rr: bool,
    /// DLSS's output image is learnt (`Tracker::dlss_output`), so the hold after it can run.
    pub output: bool,
    /// DLSS's input is identified, so a hold before the upscaler can run (outside Ray Reconstruction).
    pub hook: bool,
}

/// The stage pass setting `setting` ([`placement`]) runs at in `frame`, and whether `upscaled` fell back
/// (the output is not learnable: it goes where `auto` would).
pub(crate) fn stage_of(setting: u32, frame: Frame) -> (Stage, bool) {
    let auto = || match frame {
        Frame { rr: true, output: true, .. } => Stage::Upscaled,
        Frame { rr: true, output: false, .. } => Stage::Present,
        Frame { hook: true, .. } => Stage::Before,
        _ => Stage::Present,
    };
    match setting {
        placement::BEFORE if frame.rr || !frame.hook => (Stage::Present, false),
        placement::BEFORE => (Stage::Before, false),
        placement::UPSCALED if frame.output => (Stage::Upscaled, false),
        placement::UPSCALED => (auto(), true),
        placement::PRESENT => (Stage::Present, false),
        _ => (auto(), false),
    }
}

/// A fallback or a move [`Plan::of`] made to keep the plan sound, for the log (once each). Plain values: a
/// plan is made for every hold, and its notes are only formatted the first time one is logged ([`Plan::say`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Note {
    /// Pass `pass` (0-based) asked for after DLSS, whose output is not known: it runs at `to`, as auto does.
    FellBack { pass: usize, to: Stage },
    /// Pass `pass` asked for `asked`, earlier than the pass before it, which runs at `runs`: it runs there too.
    Order { pass: usize, asked: Stage, runs: Stage },
    /// Pass `pass` at present follows passes held in the game's frame: it runs at `to`.
    PresentAfterHold { pass: usize, to: Stage },
}

impl Note {
    /// A number of its own for each note (below [`NOTE_KINDS`]).
    fn index(self) -> usize {
        let (kind, pass, a, b) = match self {
            Note::FellBack { pass, to } => (0, pass, to, Stage::Before),
            Note::Order { pass, asked, runs } => (1, pass, asked, runs),
            Note::PresentAfterHold { pass, to } => (2, pass, to, Stage::Before),
        };
        ((kind * MAX_PASSES + pass) * 3 + a as usize) * 3 + b as usize
    }

    fn line(self) -> String {
        match self {
            Note::FellBack { pass, to } => format!(
                "pass {}: DLSS's output is not known in this game (or not yet), so the placement after DLSS runs {} instead, as auto does",
                pass + 1,
                to.name()
            ),
            Note::Order { pass, asked, runs } => format!(
                "pass {}: asked for {}, but pass {} runs {} and the passes run in order; it runs {} too",
                pass + 1,
                asked.name(),
                pass,
                runs.name(),
                runs.name()
            ),
            Note::PresentAfterHold { pass, to } => format!(
                "pass {}: at present cannot follow passes held in the game's frame (the network serves one path at a time); it runs {}",
                pass + 1,
                to.name()
            ),
        }
    }
}

/// How many different [`Note`]s there are.
const NOTE_KINDS: usize = 3 * MAX_PASSES * 3 * 3;

/// The notes a plan can carry: a fallback, a move for the order and one for the present stage per pass.
const MAX_NOTES: usize = 3 * MAX_PASSES;

/// Every pass's stage for one frame ([`Plan::of`]), and what had to move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    pub count: usize,
    pub stages: [Stage; MAX_PASSES],
    /// The fallbacks and moves made to keep the plan sound, the first `note_count` of them.
    notes: [Option<Note>; MAX_NOTES],
    note_count: usize,
}

impl Plan {
    /// The plan for the first `count` passes' settings `settings` in `frame` (module docs).
    pub(crate) fn of(count: usize, settings: &[u32; MAX_PASSES], frame: Frame) -> Self {
        let count = count.clamp(1, MAX_PASSES);
        let mut stages = [Stage::Present; MAX_PASSES];
        let mut plan = Self { count, stages, notes: [None; MAX_NOTES], note_count: 0 };
        for k in 0..count {
            let (stage, fell_back) = stage_of(settings[k], frame);
            if fell_back {
                plan.note(Note::FellBack { pass: k, to: stage });
            }
            stages[k] = stage;
            if k > 0 && stages[k] < stages[k - 1] {
                plan.note(Note::Order { pass: k, asked: stage, runs: stages[k - 1] });
                stages[k] = stages[k - 1];
            }
        }
        // The present stage does not share a frame with the holds (module docs).
        if stages[0] != Stage::Present {
            let held =
                if frame.output { Stage::Upscaled } else { stages[..count].iter().copied().filter(|s| *s != Stage::Present).max().unwrap_or(Stage::Before) };
            for (k, stage) in stages.iter_mut().enumerate().take(count) {
                if *stage == Stage::Present {
                    plan.note(Note::PresentAfterHold { pass: k, to: held });
                    *stage = held;
                }
            }
        }
        plan.stages = stages;
        plan
    }

    fn note(&mut self, note: Note) {
        self.notes[self.note_count] = Some(note);
        self.note_count += 1;
    }

    /// The fallbacks and moves made.
    pub(crate) fn notes(&self) -> impl Iterator<Item = Note> + '_ {
        self.notes[..self.note_count].iter().flatten().copied()
    }

    /// The passes `stage` runs, as `first..end` (empty when none).
    pub(crate) fn range(&self, stage: Stage) -> (usize, usize) {
        let first = self.stages[..self.count].iter().position(|s| *s == stage);
        match first {
            Some(f) => (f, f + self.stages[f..self.count].iter().take_while(|s| **s == stage).count()),
            None => (0, 0),
        }
    }

    pub(crate) fn has(&self, stage: Stage) -> bool {
        self.stages[..self.count].contains(&stage)
    }

    /// Every pass runs at present: the holds stand down and the after-the-upscaler path serves the frame.
    pub(crate) fn all_present(&self) -> bool {
        !self.has(Stage::Before) && !self.has(Stage::Upscaled)
    }

    /// Logs the notes not logged before: one atomic load per note once it was, nothing formatted.
    pub(crate) fn say(&self) {
        static SAID: [AtomicBool; NOTE_KINDS] = [const { AtomicBool::new(false) }; NOTE_KINDS];
        for note in self.notes() {
            let said = &SAID[note.index()];
            if !said.load(Ordering::Relaxed) && !said.swap(true, Ordering::Relaxed) {
                crate::log!("[placement] {}", note.line());
                crate::logging::flush();
            }
        }
    }
}

/// Where one hold runs and which passes, decided when it is recorded (or at the split's submit), with the
/// sizes of both holds of the frame so that each asks the network for the same set of graphs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Hold {
    pub stage: Stage,
    /// The passes before the upscaler and after DLSS, as `first..end`.
    pub before: (usize, usize),
    pub upscaled: (usize, usize),
    /// DLSS's input (render) size and output size, where known ((0, 0) otherwise).
    pub render: (u32, u32),
    pub output: (u32, u32),
}

impl Hold {
    /// Every pass before the upscaler, at the hold's own size: what a hold was before placements.
    pub(crate) const ALL_BEFORE: Self = Self { stage: Stage::Before, before: (0, MAX_PASSES), upscaled: (0, 0), render: (0, 0), output: (0, 0) };

    /// The hold at `stage` of `plan`, with the frame's two sizes.
    pub(crate) fn of(plan: &Plan, stage: Stage, render: (u32, u32), output: (u32, u32)) -> Self {
        Self { stage, before: plan.range(Stage::Before), upscaled: plan.range(Stage::Upscaled), render, output }
    }

    /// Whether the model on a second GPU takes this hold (`super::offload_pre`): every hold that has passes (before
    /// the upscaler, or after DLSS's output: Ray Reconstruction, or the placement set there). In a frame with passes at
    /// both stages both holds are the other GPU's: the process has one network, and both holds' runners share it
    /// there (`offload_server::Core`), where with one hold there and one here the hold here found the network open
    /// elsewhere and never ran.
    pub(crate) fn offload_takes(&self) -> bool {
        let own = match self.stage {
            Stage::Upscaled => self.upscaled,
            _ => self.before,
        };
        own.0 < own.1
    }

    /// This hold's passes, `first..end`.
    pub(crate) fn passes(&self) -> (usize, usize) {
        match self.stage {
            Stage::Upscaled => self.upscaled,
            _ => self.before,
        }
    }
}

/// The shared memory's header, once a device of the process opened it ([`watch`]): the recording side reads
/// the placements from it ([`settings`]).
static HEADER: AtomicPtr<neural_forge_protocol::ShmHeader> = AtomicPtr::new(std::ptr::null_mut());

/// The process's channel is open at `header` (mapped for the life of the process).
pub(crate) fn watch(header: &neural_forge_protocol::ShmHeader) {
    HEADER.store(std::ptr::from_ref(header).cast_mut(), Ordering::Release);
}

/// Both pass counts and each pass's placement (one pass, `auto`, until the channel is open).
pub(crate) fn placements() -> Placements {
    let header = HEADER.load(Ordering::Acquire);
    if header.is_null() {
        return Placements { before: 1, after: 1, each: [placement::AUTO; MAX_PASSES] };
    }
    // SAFETY: a header [`watch`] stored: mapped for the life of the process.
    unsafe { (*header).placements() }
}

/// The Passes setting's count and each pass's placement ([`placements`]). Whether every pass runs at present
/// depends on pass 1 alone (passes run in order), so this count serves for that.
pub(crate) fn settings() -> (usize, [u32; MAX_PASSES]) {
    let p = placements();
    (p.before, p.each)
}

/// The pass count of the plan in force: the After DLSS group's where the last plan made ([`note_group`]) runs no pass
/// before the upscaler, the Passes setting's otherwise (and before any plan). The second GPU's trial keys its
/// measurement on it (`offload_trial`), so a change of the count that runs starts it again, and one of the other does not.
pub(crate) fn active_count() -> usize {
    let header = HEADER.load(Ordering::Acquire);
    // SAFETY: a header [`watch`] stored: mapped for the life of the process.
    let group = if header.is_null() { settings_group::NONE } else { unsafe { (*header).settings_group.load(Ordering::Relaxed) } };
    count_of(&placements(), group)
}

/// The stage the plan in force's holds run at ([`active_count`]'s group): the After DLSS group's holds run after
/// DLSS (with or without Ray Reconstruction), the Passes group's before it. The second GPU's trial keys its verdicts
/// on it (`offload_trial`), so a change of stage does not carry a verdict measured for another.
pub(crate) fn active_stage() -> Stage {
    let header = HEADER.load(Ordering::Acquire);
    let group = if header.is_null() { settings_group::NONE } else { unsafe { (*header).settings_group.load(Ordering::Relaxed) } };
    if group == settings_group::AFTER {
        Stage::Upscaled
    } else {
        Stage::Before
    }
}

/// [`active_count`] for the placements `p` and the settings group `group` of the plan in force ([`group_of`]).
pub(crate) fn count_of(p: &Placements, group: u32) -> usize {
    if group == settings_group::AFTER {
        p.after
    } else {
        p.before
    }
}

/// Whether the placements put every pass on the finished frame: pass 1's placement is Finished frame, and the passes
/// run in order, so every later pass runs there too whatever it is pinned to ([`Plan::of`]), with either group's count.
pub(crate) fn finished_frame_only(p: &Placements) -> bool {
    p.each[0] == placement::PRESENT
}

/// The plan for `frame` with `p`: the Passes setting's count where pass 1 runs before the upscaler, else the After
/// DLSS group's (module docs).
pub(crate) fn plan_for(p: &Placements, frame: Frame) -> Plan {
    let plan = Plan::of(p.before, &p.each, frame);
    if plan.has(Stage::Before) || p.after == p.before {
        plan
    } else {
        Plan::of(p.after, &p.each, frame)
    }
}

/// The settings group `plan` runs with ([`settings_group`]).
pub(crate) fn group_of(plan: &Plan) -> u32 {
    match (plan.has(Stage::Before), plan.has(Stage::Upscaled) || plan.has(Stage::Present)) {
        (true, true) => settings_group::BOTH,
        (true, false) => settings_group::BEFORE,
        _ => settings_group::AFTER,
    }
}

/// The plan just made runs with settings group `group` (the group the current placement uses), for the Status tab and
/// [`active_count`]: stored only when it changed.
pub(crate) fn note_group(group: u32) {
    let header = HEADER.load(Ordering::Acquire);
    if header.is_null() {
        return;
    }
    // SAFETY: a header [`watch`] stored: mapped for the life of the process.
    let field = unsafe { &(*header).settings_group };
    if field.load(Ordering::Relaxed) != group {
        field.store(group, Ordering::Relaxed);
    }
}

/// The plan for `frame` with the channel's settings, its notes logged once, its settings group noted.
pub(crate) fn current(frame: Frame) -> Plan {
    let plan = plan_for(&placements(), frame);
    plan.say();
    note_group(group_of(&plan));
    plan
}

#[cfg(test)]
mod tests {
    use super::*;
    use neural_forge_protocol::enums::placement::*;

    /// Every placement against Ray Reconstruction running or not and DLSS's output learnable or not (with the
    /// hook before the upscaler, which exists wherever Ray Reconstruction does not run and DLSS's input is
    /// identified), and without any hook at all.
    #[test]
    fn each_placement_resolves_to_its_stage_for_what_the_frame_offers() {
        use Stage::*;
        // (setting, rr, output) -> stage, fell back
        let table = [
            (AUTO, false, false, Before, false),
            (AUTO, false, true, Before, false),
            (AUTO, true, false, Present, false),
            (AUTO, true, true, Upscaled, false),
            (BEFORE, false, false, Before, false),
            (BEFORE, false, true, Before, false),
            (BEFORE, true, false, Present, false),
            (BEFORE, true, true, Present, false),
            (UPSCALED, false, false, Before, true),
            (UPSCALED, false, true, Upscaled, false),
            (UPSCALED, true, false, Present, true),
            (UPSCALED, true, true, Upscaled, false),
            (PRESENT, false, false, Present, false),
            (PRESENT, false, true, Present, false),
            (PRESENT, true, false, Present, false),
            (PRESENT, true, true, Present, false),
        ];
        for (setting, rr, output, stage, fell_back) in table {
            let frame = Frame { rr, output, hook: !rr };
            assert_eq!(stage_of(setting, frame), (stage, fell_back), "{} with rr {rr}, output {output}", NAMES[setting as usize]);
            // One pass: the plan is the stage itself, the fallback noted.
            let plan = Plan::of(1, &[setting; MAX_PASSES], frame);
            assert_eq!(plan.stages[0], stage);
            assert_eq!(plan.notes().count(), usize::from(fell_back), "{plan:?}");
            assert_eq!(plan.all_present(), stage == Present);
        }
        // No hook before the upscaler and no output (no DLSS, no NVX): everything at present.
        for setting in [AUTO, BEFORE, UPSCALED, PRESENT] {
            assert_eq!(stage_of(setting, Frame { rr: false, output: false, hook: false }).0, Present, "{}", NAMES[setting as usize]);
        }
        // A value out of range is auto.
        assert_eq!(stage_of(17, Frame { rr: true, output: true, hook: false }), (Upscaled, false));
    }

    /// Every note has a number of its own, so each is logged once and none hides another.
    #[test]
    fn each_note_has_its_own_number() {
        let stages = [Stage::Before, Stage::Upscaled, Stage::Present];
        let mut seen = std::collections::HashSet::new();
        for pass in 0..MAX_PASSES {
            for a in stages {
                for b in stages {
                    for note in [Note::FellBack { pass, to: a }, Note::Order { pass, asked: a, runs: b }, Note::PresentAfterHold { pass, to: a }] {
                        assert!(note.index() < NOTE_KINDS);
                        if matches!(note, Note::Order { .. }) || b == Stage::Before {
                            assert!(seen.insert(note.index()), "{note:?}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn passes_split_into_contiguous_groups_in_the_frames_order() {
        use Stage::*;
        let sr = Frame { rr: false, output: true, hook: true };
        let mut s = [AUTO; MAX_PASSES];
        s[0] = BEFORE;
        s[1] = UPSCALED;
        let plan = Plan::of(2, &s, sr);
        assert_eq!(&plan.stages[..2], &[Before, Upscaled]);
        assert_eq!(plan.notes().count(), 0);
        assert_eq!((plan.range(Before), plan.range(Upscaled), plan.range(Present)), ((0, 1), (1, 2), (0, 0)));
        let hold = Hold::of(&plan, Upscaled, (1707, 960), (2560, 1440));
        // A frame with passes at both stages: the second GPU takes both holds (they share its one network).
        assert!(hold.offload_takes() && Hold::of(&plan, Before, (1707, 960), (2560, 1440)).offload_takes());
        assert!(Hold::ALL_BEFORE.offload_takes());
        assert_eq!(hold.passes(), (1, 2));
        assert_eq!(Hold::of(&plan, Before, (1707, 960), (2560, 1440)).passes(), (0, 1));
        // Out of order: pass 2 before the upscaler after pass 1 after DLSS runs after DLSS too.
        s[0] = UPSCALED;
        s[1] = BEFORE;
        let plan = Plan::of(2, &s, sr);
        assert_eq!(&plan.stages[..2], &[Upscaled, Upscaled]);
        assert_eq!(plan.notes().collect::<Vec<_>>(), [Note::Order { pass: 1, asked: Before, runs: Upscaled }]);
        // Every pass after DLSS's output (as with Ray Reconstruction): that hold is the second GPU's.
        assert!(Hold::of(&plan, Upscaled, (1707, 960), (2560, 1440)).offload_takes());
        // At present after a hold: to the hold after DLSS where the output is learnt, else before the upscaler.
        s[0] = BEFORE;
        s[1] = PRESENT;
        s[2] = PRESENT;
        let plan = Plan::of(3, &s, sr);
        assert_eq!(&plan.stages[..3], &[Before, Upscaled, Upscaled]);
        assert_eq!(plan.notes().count(), 2);
        let plan = Plan::of(3, &s, Frame { output: false, ..sr });
        assert_eq!(&plan.stages[..3], &[Before, Before, Before]);
        // Pass 1 at present: every later pass follows it there (the holds stand down).
        s[0] = PRESENT;
        s[1] = BEFORE;
        let plan = Plan::of(2, &s, sr);
        assert!(plan.all_present());
        // Ray Reconstruction: before the upscaler means at present, and auto after DLSS follows it there.
        s[0] = BEFORE;
        s[1] = AUTO;
        let plan = Plan::of(2, &s, Frame { rr: true, output: true, hook: false });
        assert_eq!(&plan.stages[..2], &[Present, Present]);
    }

    /// The After DLSS group's pass count (#73): a frame whose pass 1 runs before the upscaler runs the Passes setting's
    /// count, one whose pass 1 runs after DLSS or on the finished frame the group's, whatever moved it there: the
    /// setting, Auto with Ray Reconstruction, or the fall-back of After DLSS where the output is not learnt.
    #[test]
    fn the_after_dlss_group_sets_the_pass_count_where_no_pass_runs_before_the_upscaler() {
        use Stage::*;
        let p = Placements { before: 3, after: 1, each: [AUTO; MAX_PASSES] };
        let sr = Frame { rr: false, output: true, hook: true };
        let rr = Frame { rr: true, output: true, hook: false };
        let rr_no_output = Frame { rr: true, output: false, hook: false };
        // Auto: before the upscaler without Ray Reconstruction (three passes), after DLSS with it (one).
        let plan = plan_for(&p, sr);
        assert_eq!((plan.count, plan.range(Before)), (3, (0, 3)));
        assert_eq!(group_of(&plan), settings_group::BEFORE);
        let plan = plan_for(&p, rr);
        assert_eq!((plan.count, plan.range(Upscaled)), (1, (0, 1)));
        assert_eq!(group_of(&plan), settings_group::AFTER);
        // Ray Reconstruction without a learnt output: the finished frame, with the group's count too.
        let plan = plan_for(&p, rr_no_output);
        assert_eq!((plan.count, plan.all_present()), (1, true));
        assert_eq!(group_of(&plan), settings_group::AFTER);
        // More passes after DLSS than before: the group's count there, the setting's before.
        let more = Placements { before: 1, after: 4, ..p };
        assert_eq!(plan_for(&more, rr).range(Upscaled), (0, 4));
        assert_eq!(plan_for(&more, sr).range(Before), (0, 1));
        // After DLSS where the output is not learnt yet falls back to before the upscaler: the setting's count.
        let upscaled = Placements { each: [UPSCALED; MAX_PASSES], ..p };
        assert_eq!(plan_for(&upscaled, Frame { output: false, ..sr }).range(Before), (0, 3));
        assert_eq!(plan_for(&upscaled, sr).range(Upscaled), (0, 1));
        // No DLSS at all (no hook): the finished frame, the group's count.
        assert_eq!(plan_for(&p, Frame { rr: false, output: false, hook: false }).count, 1);
        // Pass 2 pinned after DLSS behind pass 1 before the upscaler: the setting's count, both groups in the frame.
        let mut each = [AUTO; MAX_PASSES];
        each[1] = UPSCALED;
        let mixed = Placements { before: 2, after: 5, each };
        let plan = plan_for(&mixed, sr);
        assert_eq!((plan.count, plan.range(Before), plan.range(Upscaled)), (2, (0, 1), (1, 2)));
        assert_eq!(group_of(&plan), settings_group::BOTH);
        // The same count either way: the plan is the one it always was.
        let same = Placements { before: 2, after: 2, each };
        assert_eq!(plan_for(&same, rr), Plan::of(2, &each, rr));
    }

    /// The second GPU's trial counts the passes of the plan in force (#73; review): the After DLSS group's where no pass
    /// runs before the upscaler, the Passes setting's where one does, so changing the other count does not restart it.
    #[test]
    fn the_active_count_is_the_count_of_the_plan_in_force() {
        let sr = Frame { rr: false, output: true, hook: true };
        let rr = Frame { rr: true, output: true, hook: false };
        let rr_no_output = Frame { rr: true, output: false, hook: false };
        let no_dlss = Frame { rr: false, output: false, hook: false };
        let mut mixed = [AUTO; MAX_PASSES];
        mixed[1] = UPSCALED;
        for (before, after) in [(1, 3), (3, 1), (2, 2)] {
            for each in [[AUTO; MAX_PASSES], [PRESENT; MAX_PASSES], [UPSCALED; MAX_PASSES], mixed] {
                let p = Placements { before, after, each };
                for frame in [sr, rr, rr_no_output, no_dlss] {
                    let plan = plan_for(&p, frame);
                    assert_eq!(count_of(&p, group_of(&plan)), plan.count, "{p:?} {frame:?}");
                }
            }
        }
        let p = Placements { before: 1, after: 3, each: [AUTO; MAX_PASSES] };
        assert_eq!(count_of(&p, settings_group::AFTER), 3, "on the finished frame or after DLSS: after_passes");
        assert_eq!(count_of(&p, settings_group::NONE), 1, "before any plan: the Passes setting");
    }

    /// The finished frame's checks (the second GPU's present and its offload) follow the plan (#73; review): pass 1 on
    /// the finished frame puts every pass there, whatever a later pass is pinned to, also past the Passes setting.
    #[test]
    fn every_pass_is_on_the_finished_frame_when_pass_1_is() {
        let frames = [
            Frame { rr: false, output: true, hook: true },
            Frame { rr: true, output: true, hook: false },
            Frame { rr: true, output: false, hook: false },
            Frame { rr: false, output: false, hook: false },
        ];
        let mut stale = [PRESENT; MAX_PASSES];
        stale[1] = UPSCALED;
        stale[2] = BEFORE;
        for each in [[PRESENT; MAX_PASSES], stale] {
            let p = Placements { before: 1, after: 3, each };
            assert!(finished_frame_only(&p), "{each:?}");
            for frame in frames {
                assert!(plan_for(&p, frame).all_present(), "{each:?} {frame:?}");
            }
        }
        let mut later = [PRESENT; MAX_PASSES];
        later[0] = AUTO;
        let p = Placements { before: 1, after: 3, each: later };
        assert!(!finished_frame_only(&p));
        assert!(!plan_for(&p, frames[0]).all_present(), "pass 1 before the upscaler");
    }
}
