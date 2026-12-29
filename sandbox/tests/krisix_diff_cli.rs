#![forbid(unsafe_code)]

use krisix::{prelude::*, wire_codec::encode_core_checkpoint_owned};
use krisix_cook::prelude::*;
use std::{
    env, fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = env::temp_dir().join(format!(
            "krisix-diff-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn save(&self, name: &str, bytes: &[u8]) {
        fs::write(self.0.join(name), bytes).unwrap();
    }
    fn run(&self, args: &[&str], code: i32) -> String {
        let output = Command::new(env!("CARGO_BIN_EXE_krisix_diff"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(code), "{args:?}: {output:?}");
        let stdout = String::from_utf8(output.stdout).unwrap();
        if code == 2 {
            assert!(stdout.is_empty());
            assert!(output.stderr.starts_with(b"krisix_diff:"));
        } else {
            assert!(output.stderr.is_empty());
        }
        stdout
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

struct World(InputKey);
impl WorldView for World {
    fn read_input(
        &self,
        _: AgentId,
        _: TargetKey,
        input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        Ok(if input == self.0 {
            NormalizedScore::ONE
        } else {
            NormalizedScore::ZERO
        })
    }
}

fn brain(cadence: u32) -> BuiltBrain {
    let mut b = BrainBuilder::new(1, cadence);
    let scope = b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    for (name, input) in [("patrol", InputKey(0)), ("cover", InputKey(1))] {
        let action = b.add_action(
            name,
            ActionDraft::new(ChannelId(0))
                .consideration(InputSource::Agent(input), ResponseCurve::identity()),
        );
        b.scope_action(scope, action);
    }
    b.build().unwrap()
}

fn checkpoint(built: &BuiltBrain, input: InputKey) -> Vec<u8> {
    checkpoint_for_group(built, input, GroupId(0))
}

fn checkpoint_for_group(built: &BuiltBrain, input: InputKey, group: GroupId) -> Vec<u8> {
    let mut kernel =
        Kernel::new_owned(&built.brain, KernelConfig::for_brain(&built.brain, 1, 1)).unwrap();
    kernel.spawn_agent(AgentId(1), PhaseSlot(0)).unwrap();
    kernel.set_agent_group(AgentId(1), group).unwrap();
    let mut batch = kernel.alloc_batch_output(false);
    kernel
        .tick_all(
            &World(input),
            Tick(2),
            1,
            SimdMode::Auto,
            ScoringMode::Pruned,
            &mut batch,
            &mut NoopTrace,
            None,
        )
        .unwrap();
    let mut snapshot = kernel.alloc_snapshot();
    kernel.capture(&mut snapshot).unwrap();
    assert_eq!(snapshot.canonical_digest(), None);
    assert_eq!(snapshot.intent_digest(), Some(kernel.intent_digest()));
    encode_core_checkpoint_owned(&snapshot).unwrap()
}

#[test]
fn wire_v2_group_is_compared_structurally() {
    let _fp = DeterministicFpGuard::enter();
    let dir = TempDir::new();
    let built = brain(1);
    dir.save(
        "left",
        &checkpoint_for_group(&built, InputKey(0), GroupId(7)),
    );
    dir.save(
        "right",
        &checkpoint_for_group(&built, InputKey(0), GroupId(9)),
    );
    let report = dir.run(&["left", "right"], 1);
    assert!(report.contains("group: 7 -> 9"), "{report}");
}

#[test]
fn identical_checkpoints_exit_zero() {
    let _fp = DeterministicFpGuard::enter();
    let dir = TempDir::new();
    let cp = checkpoint(&brain(1), InputKey(0));
    dir.save("left", &cp);
    dir.save("right", &cp);
    assert!(
        dir.run(&["left", "right"], 0)
            .contains("identical (0 differences)")
    );
}

#[test]
fn changes_exit_one_with_numeric_or_hydrated_values() {
    let _fp = DeterministicFpGuard::enter();
    let dir = TempDir::new();
    let built = brain(1);
    dir.save("bundle", &cook_brain(&built, true).unwrap().0);
    dir.save("left", &checkpoint(&built, InputKey(0)));
    dir.save("right", &checkpoint(&built, InputKey(1)));
    let numeric = dir.run(&["left", "right"], 1);
    assert!(
        numeric.contains("action: ActionId(0) -> ActionId(1)"),
        "{numeric}"
    );
    let hydrated = dir.run(&["left", "right", "--bundle", "bundle"], 1);
    assert!(
        hydrated.contains(r#"action: ActionId(0) ("patrol") -> ActionId(1) ("cover")"#),
        "{hydrated}"
    );
    assert!(
        dir.run(&["left", "right", "--max-diffs", "0"], 1)
            .contains("omitted")
    );
}

#[test]
fn cross_brain_bundle_only_names_the_matching_side() {
    let _fp = DeterministicFpGuard::enter();
    let dir = TempDir::new();
    let a = brain(1);
    let b = brain(2);
    assert_ne!(a.brain.hash(), b.brain.hash());
    dir.save("bundle", &cook_brain(&a, true).unwrap().0);
    dir.save("left", &checkpoint(&a, InputKey(0)));
    dir.save("right", &checkpoint(&b, InputKey(1)));
    let report = dir.run(&["left", "right", "--bundle", "bundle"], 1);
    assert!(
        report
            .lines()
            .any(|line| line.ends_with(r#"action: ActionId(0) ("patrol") -> ActionId(1)"#)),
        "{report}"
    );
    assert!(!report.contains("cover"));
}

#[test]
fn malformed_missing_and_unreadable_files_exit_two() {
    let _fp = DeterministicFpGuard::enter();
    let dir = TempDir::new();
    let cp = checkpoint(&brain(1), InputKey(0));
    dir.save("valid", &cp);
    dir.save("truncated", &cp[..cp.len() - 1]);
    dir.save("corrupt", b"garbage");
    let mut buf = [0; SectionWriter::HEADER_BYTES];
    let empty = SectionWriter::new(&mut buf, KRISIXCP_MAGIC, 0).unwrap();
    dir.save("no-core", empty.finish().unwrap());
    for path in ["truncated", "corrupt", "no-core", "unreadable"] {
        dir.run(&["valid", path], 2);
    }
    dir.run(&["no-core", "no-core"], 2);
    dir.run(&["valid", "valid", "--bundle", "corrupt"], 2);
}

#[test]
fn bad_arguments_exit_two() {
    let dir = TempDir::new();
    for args in [
        &[][..],
        &["a"],
        &["a", "b", "--bundle"],
        &["a", "b", "--invalid", "1"],
        &["a", "b", "--max-diffs", "-1"],
        &["a", "b", "--max-diffs", "1", "--max-diffs", "2"],
    ] {
        dir.run(args, 2);
    }
}
