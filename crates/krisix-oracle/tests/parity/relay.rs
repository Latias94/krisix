//! The receiver has only the producer's packet and the deterministic host input schedule.
#![forbid(unsafe_code)]

use super::{
    integrated_world::{AGENTS, World, bundle, decode},
    *,
};
use krisix::{scheduler::AgentEvent, tick::TickDelta};
use krisix_spatial::{
    FieldLayoutSkew,
    eqs::{EqsRequest, EqsRestartPolicy},
};
use std::{collections::BTreeMap, fs, path::Path};

const FILES: [&str; 3] = [
    "bundle.krisixbn",
    "checkpoint_t12.krisixcp",
    "delta_t12_to_t16.krisixdl",
];
const KEYS: [&str; 9] = [
    "core", "grid", "graph", "eqs", "flow", "htn_1", "htn_2", "htn_3", "crowd",
];
const PAGES: usize = 256;

type Manifest = BTreeMap<String, blake3::Hash>;
pub(super) struct Packet {
    files: [Vec<u8>; 3],
    manifest: Manifest,
}

impl Packet {
    pub(super) fn read(dir: &Path) -> Self {
        let mut manifest = Manifest::new();
        for line in fs::read_to_string(dir.join("manifest.txt"))
            .unwrap()
            .lines()
        {
            let (key, hex) = line.split_once('=').unwrap();
            let hash = blake3::Hash::from_hex(hex).unwrap();
            assert!(
                manifest.insert(key.to_owned(), hash).is_none(),
                "duplicate {key}"
            );
        }
        Self {
            files: FILES.map(|name| fs::read(dir.join(name)).unwrap()),
            manifest,
        }
    }

    pub(super) fn write(&self, dir: &Path) {
        fs::create_dir_all(dir).unwrap();
        for (name, bytes) in FILES.into_iter().zip(&self.files) {
            fs::write(dir.join(name), bytes).unwrap();
        }
        let lines: String = self
            .manifest
            .iter()
            .map(|(key, hash)| format!("{key}={hash}\n"))
            .collect();
        fs::write(dir.join("manifest.txt"), lines).unwrap();
    }

    pub(super) fn produce() -> Self {
        let bundle = bundle(4, PAGES);
        let assets = decode(&bundle, FieldLayoutSkew(0), PAGES);
        let mut world = World::new(&assets, 4, 8);
        world.seed();
        world.advance(0..12, SimdMode::Auto);
        let t12 = world.relay_digests();
        let base = world.snapshot();
        let mut tiles = world.grid.alloc_snapshot();
        world.grid.capture_with_digest(&mut tiles).unwrap();
        let checkpoint = world.encode(&base, None);
        let leases: Vec<_> = world.core.active_leases().collect();
        let slot = world.core.agent_persistent_slot(AgentId(2), 0);
        world.advance(12..16, SimdMode::Auto);
        assert_ne!(slot, world.core.agent_persistent_slot(AgentId(2), 0));
        assert_ne!(leases, world.core.active_leases().collect::<Vec<_>>());
        let t16 = world.relay_digests();
        let delta = world.encode(&world.snapshot(), Some((&base, &tiles)));
        world.grid.recycle(&mut tiles).unwrap();
        world.advance(16..66, SimdMode::Auto);
        let t66 = world.relay_digests();
        let files = [bundle, checkpoint, delta];
        let mut manifest = Manifest::new();
        for (name, bytes) in FILES.into_iter().zip(&files) {
            manifest.insert(name.to_owned(), blake3::hash(bytes));
        }
        for (i, name) in KEYS.into_iter().enumerate() {
            assert_ne!(t12[i], t16[i], "unchanged {name} in delta");
            assert_ne!(t16[i], t66[i], "unchanged {name} after continuation");
            for (tick, digests) in [(12, &t12), (16, &t16), (66, &t66)] {
                manifest.insert(format!("t{tick}.{name}"), digests[i].into());
            }
        }
        Self { files, manifest }
    }

    pub(super) fn verify(&self, modes: &[SimdMode]) {
        assert_eq!(self.manifest.len(), FILES.len() + 3 * KEYS.len());
        for (name, bytes) in FILES.into_iter().zip(&self.files) {
            assert_eq!(blake3::hash(bytes), self.manifest[name], "{name}");
        }
        let [bundle, checkpoint, delta] = &self.files;
        let assets = decode(bundle, FieldLayoutSkew(7), PAGES);
        for &mode in modes {
            let mut world = World::new(&assets, 4, 8);
            world.restore(checkpoint, None);
            let base = world.snapshot();
            let mut tiles = world.grid.alloc_snapshot();
            world.grid.capture_with_digest(&mut tiles).unwrap();
            let re_encoded_cp = world.encode(&base, None);
            assert_eq!(re_encoded_cp, *checkpoint);
            let check = |tick, world: &World<'_>| {
                for (name, digest) in KEYS.into_iter().zip(world.relay_digests()) {
                    let key = format!("t{tick}.{name}");
                    assert_eq!(&digest, self.manifest[&key].as_bytes(), "{mode:?} {key}");
                }
            };
            check(12, &world);

            world.restore(delta, Some(&base));
            let re_encoded_delta = world.encode(&world.snapshot(), Some((&base, &tiles)));
            assert_eq!(re_encoded_delta, *delta);
            world.grid.recycle(&mut tiles).unwrap();
            assert_eq!(world.grid.retained_snapshot_pages(), 0);
            assert!(world.grid.is_slice_in_progress());
            assert_eq!(world.grid.origin_chunk(), (-1, 0));
            let wall = world.grid.local_to_cell(1, 3, 6).unwrap();
            assert!(!world.grid.is_open(wall));
            assert_eq!(world.core.is_agent_sleeping(AgentId(4)), Some(true));
            check(16, &world);

            world.advance(16..66, mode);
            check(66, &world);
            eprintln!(
                "{mode:?} ({:?}): all 27 state digests matched",
                SimdLevel::resolve(mode)
            );
        }
    }
}

impl World<'_> {
    fn advance(&mut self, ticks: core::ops::Range<u64>, mode: SimdMode) {
        let mut batch = self.core.alloc_batch_output(false);
        for t in ticks {
            let now = Tick(t);
            if t % 6 == 2 {
                self.core
                    .push_event(AgentEvent {
                        agent: AgentId(2),
                        event_code: 7,
                    })
                    .unwrap();
            }
            // Reuse the fourth ID with a new phase and carry its sleep bit across the wire.
            let guest = AgentId(4);
            match t {
                12 => self.core.spawn_agent(guest, PhaseSlot(4)).unwrap(),
                13 => {
                    self.grid.shift_origin(-1, 0).unwrap();
                    let cell = self.grid.local_to_cell(1, 3, 6).unwrap();
                    self.grid.set_wall(cell, true).unwrap();
                }
                14 | 17 => self.core.despawn_agent(guest).unwrap(),
                15 => {
                    self.core.spawn_agent(guest, PhaseSlot(5)).unwrap();
                    self.core.set_agent_sleep(guest, true).unwrap();
                }
                16 => self.core.set_agent_sleep(guest, false).unwrap(),
                _ => {}
            }
            // Finish the transmitted back buffer before another splat can invalidate it.
            if t % 4 == 0 && t != 16 {
                let cell = self.grid.local_to_cell(0, 1, 1).unwrap();
                self.grid
                    .splat_stamp(0, cell, 0, UtilityValue::try_new(1.25).unwrap())
                    .unwrap();
            }
            let budget = if t == 15 { 19 } else { u32::MAX };
            let work = self.grid.step_slice(now, budget, mode).unwrap();
            if t == 16 {
                // The remaining cells plus both portal directions on both layers.
                assert_eq!(work, 16 * 16 * 2 * 2 - 19 + 4);
            }
            assert_eq!(self.grid.is_slice_in_progress(), t == 15);
            if t == 12 || t == 15 || t == 32 {
                let c = self.flow.local_to_cell(0, 2, 2).unwrap();
                let cost = match t {
                    12 => 2,
                    15 => 4,
                    _ => 3,
                };
                self.flow.set_traversal_cost(c, cost).unwrap();
            }
            let flow_budget = if t == 15 { 11 } else { u32::MAX };
            let _ = self.flow.step_slice(now, flow_budget).unwrap();
            self.graph.step_slice(now, 3).unwrap();
            let agent = AGENTS[(t % 3) as usize];
            self.eqs.cancel_agent_queries(agent);
            self.eqs
                .submit(
                    EqsRequest {
                        query_tag: agent.0 as u32,
                        generator: Default::default(),
                        agent,
                        top_k: 2,
                        timeout: TickDelta(8),
                        restart_policy: EqsRestartPolicy::RestartOnChange { max_restarts: 2 },
                    },
                    self.graph.source_stamp(),
                    now,
                )
                .unwrap();
            self.step_queries(now, 5);
            self.commit_tick(now, mode, 3, [1, 2, 3], &mut batch);
        }
    }

    fn relay_digests(&self) -> [[u8; 32]; 9] {
        assert!(self.core.live_leases() > 0);
        assert!(
            AGENTS
                .iter()
                .any(|&id| self.core.active_execution(id, ChannelId(1)).is_some())
        );
        self.digests()
    }
}
