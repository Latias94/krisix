//! Pure `#![no_std]` (zero `alloc`) end-to-end Grid, Graph, EQS, and KRISIXDL tests.

use crate::{
    EqsStatus, FieldLayoutSkew, UpdatePolicy,
    eqs::{
        EqsBuffers, EqsPool, EqsQuerySlot, EqsRequest, EqsRequirements, EqsRestartPolicy,
        EqsResult, EqsSnapshot, EqsSnapshotBuffers,
    },
    graph::{
        GraphBuffers, GraphConfig, GraphReachableScratch, GraphSnapshot, GraphSnapshotBuffers,
        ReachableNode, TacticalGraphField,
    },
    grid::{
        ChunkedGridField, FloorPortal, GridBuffers, GridConfig, GridSnapshot, GridSnapshotBuffers,
    },
    wire_section::{
        decode_eqs_checkpoint_into, decode_graph_checkpoint_into, encode_eqs_checkpoint,
        encode_graph_checkpoint, encode_grid_delta, grid_delta_len, prepare_grid_delta_restore,
        publish_grid_delta_restore,
    },
};
use krisix::{
    identity::{AgentId, CellKey, SlotId, TargetKey},
    scheduler::ExtensionMandatoryItem,
    score::{NormalizedScore, UtilityValue},
    tick::{Tick, TickDelta},
};
use verim::{fp_guard::DeterministicFpGuard, simd::SimdMode};

#[test]
fn pure_no_std_grid_graph_eqs_and_grid_delta_roundtrip() {
    let _guard = DeterministicFpGuard::enter();

    // 1. ChunkedGridField on stack slices + Tile-CoW snapshot + KRISIXDL Grid delta.
    let gcfg = GridConfig {
        chunk_size: 2,
        chunks_x: 2,
        chunks_y: 1,
        floors: 1,
        layers: 1,
        origin_chunk_x: 0,
        origin_chunk_y: 0,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.5,
        decay: 0.05,
        layer_params: [None; 16],
        layout_skew: FieldLayoutSkew(0),
        max_portals: 2,
        tile_pool_pages: 10,
    };
    let req = gcfg.requirements().unwrap();
    let mut page_data = [0.0_f32; 40];
    let mut page_refs = [0u32; 10];
    let mut front_pages = [0u32; 2];
    let mut back_pages = [0u32; 2];
    let mut open_mask = [0u8; 8];
    let mut portals = [FloorPortal::default(); 2];
    let mut rc = [0.0_f32; 16];
    let mut rn = [0.0_f32; 16];
    let mut rs = [0.0_f32; 16];
    let mut rw = [0.0_f32; 16];
    let mut re = [0.0_f32; 16];
    let mut ro = [0.0_f32; 16];
    let mut rout = [0.0_f32; 16];
    let mut ckeys = [TargetKey::None; 8];
    assert!(page_data.len() >= req.page_data && rc.len() >= req.row_scratch);

    let mut grid = ChunkedGridField::from_buffers(
        gcfg,
        GridBuffers {
            page_data: &mut page_data,
            page_refs: &mut page_refs,
            front_pages: &mut front_pages,
            back_pages: &mut back_pages,
            open_mask: &mut open_mask,
            portals: &mut portals,
            row_center: &mut rc,
            row_north: &mut rn,
            row_south: &mut rs,
            row_west: &mut rw,
            row_east: &mut re,
            row_open: &mut ro,
            row_out: &mut rout,
            candidate_keys: &mut ckeys,
        },
    )
    .unwrap();

    let mut s_fp = [0u32; 2];
    let mut s_bp = [0u32; 2];
    let mut s_om = [0u8; 8];
    let mut s_pt = [FloorPortal::default(); 2];
    let mut g_base = GridSnapshot::from_buffers(
        gcfg,
        GridSnapshotBuffers {
            front_pages: &mut s_fp,
            back_pages: &mut s_bp,
            open_mask: &mut s_om,
            portals: &mut s_pt,
        },
    )
    .unwrap();
    let initial_free = grid.free_pages();
    assert_eq!(
        (grid.total_pages(), grid.allocated_pages(), initial_free),
        (10, 4, 6)
    );
    grid.capture_with_digest(&mut g_base).unwrap();
    assert_eq!(grid.retained_snapshot_pages(), 0);

    let c0 = CellKey {
        chunk_x: 0,
        chunk_y: 0,
        floor: 0,
        local_x: 0,
        local_y: 0,
    };
    grid.set_cell(0, c0, UtilityValue::try_new(8.0).unwrap())
        .unwrap();
    assert_eq!(grid.retained_snapshot_pages(), 1);
    assert_eq!(grid.step_slice(Tick(0), 16, SimdMode::Scalar4), Ok(8));
    assert_eq!(grid.retained_snapshot_pages(), 3);
    assert_eq!(grid.allocated_pages(), 7);
    let pg = grid.prepare_commit(Tick(1)).unwrap();
    grid.publish_commit(pg);
    let target_grid_digest = grid.canonical_digest();

    let mut delta_buf = [0u8; 512];
    let dlen = grid_delta_len(&g_base, &grid).unwrap();
    let written = encode_grid_delta(&g_base, &grid, &mut delta_buf[..dlen]).unwrap();
    assert_eq!(written, dlen);

    // Restore back to base, then apply KRISIXDL delta directly into live grid!
    let p_restore = grid.prepare_restore(&g_base).unwrap();
    grid.publish_restore(p_restore);
    assert_eq!(grid.retained_snapshot_pages(), 0);
    assert_eq!(grid.free_pages(), initial_free);
    assert_eq!(Some(grid.canonical_digest()), g_base.canonical_digest());
    let p_delta = prepare_grid_delta_restore(&grid, &delta_buf[..written]).unwrap();
    publish_grid_delta_restore(&mut grid, p_delta);
    assert_eq!(grid.canonical_digest(), target_grid_digest);
    assert_eq!(grid.retained_snapshot_pages(), 1);
    grid.recycle(&mut g_base).unwrap();
    assert_eq!(g_base.canonical_digest(), None);
    assert_eq!(grid.free_pages(), initial_free);
    assert_eq!(grid.retained_snapshot_pages(), 0);
    grid.capture_with_digest(&mut g_base).unwrap();
    grid.set_cell(0, c0, UtilityValue::ONE).unwrap();
    assert_eq!(grid.free_pages(), initial_free - 1);
    grid.recycle(&mut g_base).unwrap();
    assert_eq!(g_base.canonical_digest(), None);
    assert!(!g_base.is_valid());
    grid.recycle(&mut g_base).unwrap();
    assert_eq!(grid.free_pages(), initial_free);
    assert_eq!(grid.retained_snapshot_pages(), 0);

    grid.set_cells_batch(0, &[(c0, 5.0)]).unwrap();
    let region = crate::grid::GridRegion::Disk {
        center: c0,
        radius: 1,
    };
    assert_eq!(
        grid.arg_max_in_region(region, true, |c| grid.sample(0, c).map(|s| s.value.get()))
            .unwrap(),
        Some((c0, 5.0))
    );
    // 2. TacticalGraphField on stack slices + wire checkpoint roundtrip.
    let grcfg = GraphConfig {
        layers: 1,
        update_policy: UpdatePolicy::EveryTick,
        diffusion: 0.4,
        decay: 0.05,
        layer_params: [None; 16],
    };
    let nodes = [TargetKey::Slot(SlotId(1)), TargetKey::Slot(SlotId(2))];
    let roff = [0u32, 1, 2];
    let cidx = [1u32, 0];
    let ew = [NormalizedScore::ONE, NormalizedScore::ONE];
    let mut gn = [TargetKey::None; 2];
    let mut gno = [0u32; 2];
    let mut gro = [0u32; 3];
    let mut gci = [0u32; 2];
    let mut gew = [NormalizedScore::ZERO; 2];
    let mut gon = [0u8; 2];
    let mut gfv = [0.0_f32; 2];
    let mut gbv = [0.0_f32; 2];
    let mut graph = TacticalGraphField::from_buffers(
        grcfg,
        &nodes,
        &roff,
        &cidx,
        &ew,
        GraphBuffers {
            nodes: &mut gn,
            node_order: &mut gno,
            row_offsets: &mut gro,
            col_indices: &mut gci,
            edge_weights: &mut gew,
            open_nodes: &mut gon,
            front_values: &mut gfv,
            back_values: &mut gbv,
        },
    )
    .unwrap();
    graph
        .set_node_value(0, 0, UtilityValue::try_new(6.0).unwrap())
        .unwrap();
    graph.step_slice(Tick(0), 4).unwrap();
    let gp = graph.prepare_commit(Tick(1)).unwrap();
    let mut out = [ReachableNode::default(); 2];
    let (mut distances, mut heap, mut positions) = ([0; 2], [0; 2], [0; 2]);
    for (d, h, p) in [(1, 2, 2), (2, 1, 2), (2, 2, 1), (2, 2, 2)] {
        let mut scratch = GraphReachableScratch::from_buffers(
            &mut distances[..d],
            &mut heap[..h],
            &mut positions[..p],
        );
        let result = graph.reachable_from_into(
            0,
            5,
            |_, _, _, _| core::num::NonZeroU32::new(5),
            &mut scratch,
            &mut out,
        );
        if d.min(h).min(p) < 2 {
            assert_eq!(result, Err(crate::SpatialError::CapacityExceeded));
        } else {
            assert_eq!(result.unwrap().written, 2);
            assert_eq!(
                out[1],
                ReachableNode {
                    node_index: 1,
                    target: nodes[1],
                    cost: 5
                }
            );
        }
    }
    graph.publish_commit(gp);
    let mut sfv = [0.0_f32; 2];
    let mut sbv = [0.0_f32; 2];
    let mut son = [0u8; 2];
    let mut snapshot_weights = [NormalizedScore::ZERO; 2];
    let mut gr_snap = GraphSnapshot::from_buffers(
        grcfg,
        2,
        GraphSnapshotBuffers {
            edge_weights: &mut snapshot_weights,
            front_values: &mut sfv,
            back_values: &mut sbv,
            open_nodes: &mut son,
        },
    )
    .unwrap();
    graph.set_edge_weight(1, 0, NormalizedScore::ZERO).unwrap();
    graph.capture(&mut gr_snap).unwrap();
    let mut gr_wire = [0u8; 512];
    let gr_n = encode_graph_checkpoint(&gr_snap, &mut gr_wire).unwrap();
    decode_graph_checkpoint_into(&gr_wire[..gr_n], &mut gr_snap).unwrap();
    let gr_rp = graph.prepare_restore(&gr_snap).unwrap();
    assert_eq!(gr_rp.canonical_digest(), Some(graph.canonical_digest()));
    graph.publish_restore(gr_rp);
    gr_snap.mark_recycled();

    // 3. EqsPool on stack slices + SourceStamp + wire checkpoint roundtrip.
    let ereq = EqsRequirements::compute(2, 2).unwrap();
    assert_eq!(ereq.slots, 2);
    let mut eslots = [EqsQuerySlot::default(); 2];
    let mut eres = [EqsResult::default(); 4];
    let mut eord = [0u32; 2];
    let mut eqs = EqsPool::from_buffers(
        2,
        2,
        EqsBuffers {
            slots: &mut eslots,
            results: &mut eres,
            active_order: &mut eord,
        },
    )
    .unwrap();
    let qid = eqs
        .submit(
            EqsRequest {
                query_tag: 9,
                generator: crate::eqs::EqsGenerator::GraphHops {
                    root_node: 0,
                    max_hops: 1,
                },
                agent: AgentId(1),
                top_k: 2,
                restart_policy: EqsRestartPolicy::FailOnChange,
                timeout: TickDelta(5),
            },
            graph.source_stamp(),
            Tick(0),
        )
        .unwrap();
    let mut wakes = [ExtensionMandatoryItem {
        agent: AgentId(0),
        tag: 0,
    }; 2];
    eqs.step_queries_on_graph(
        Tick(0),
        4,
        &graph,
        |ctx, t| {
            assert_eq!(ctx.query_tag, 9);
            graph.sample_target(0, t).map(|s| s.value)
        },
        &mut wakes,
    )
    .unwrap();
    assert_eq!(
        eqs.status_at_stamp(qid, Tick(1), graph.source_stamp()),
        Some(EqsStatus::Ready)
    );
    eqs.step_queries(Tick(1), 0, &graph, |_, _| None, &mut wakes)
        .unwrap();
    assert!(
        eqs.ready_results_for_stamp(qid, graph.source_stamp())
            .is_some()
    );

    #[cfg(feature = "alloc")]
    {
        let mut owned_grid = grid.alloc_snapshot();
        grid.capture(&mut owned_grid).unwrap();
        grid.recycle(&mut owned_grid).unwrap();
        graph.capture(&mut graph.alloc_snapshot()).unwrap();
        eqs.capture(&mut eqs.alloc_snapshot()).unwrap();
    }

    let mut ses = [EqsQuerySlot::default(); 2];
    let mut ser = [EqsResult::default(); 4];
    let mut eqs_snap = EqsSnapshot::from_buffers(
        2,
        2,
        EqsSnapshotBuffers {
            slots: &mut ses,
            results: &mut ser,
        },
    )
    .unwrap();
    eqs.capture(&mut eqs_snap).unwrap();
    let mut eq_wire = [0u8; 512];
    let eq_n = encode_eqs_checkpoint(&eqs_snap, &mut eq_wire).unwrap();
    decode_eqs_checkpoint_into(&eq_wire[..eq_n], &mut eqs_snap).unwrap();
    let eq_rp = eqs.prepare_restore(&eqs_snap).unwrap();
    eqs.publish_restore(eq_rp);
    eqs_snap.mark_recycled();
    assert!(!eqs_snap.is_valid());
}

#[test]
fn large_eqs_restore_rejects_duplicate_targets_across_score_runs() {
    use crate::{CandidateSource, FieldRevision, FieldSourceId, SourceStamp, SpatialError};
    const K: usize = 600;
    struct Entities([TargetKey; K]);
    impl CandidateSource for Entities {
        fn candidates(&self) -> (SourceStamp, &[TargetKey]) {
            (
                SourceStamp {
                    source_id: FieldSourceId(1),
                    revision: FieldRevision(1),
                },
                &self.0,
            )
        }
    }
    let source = Entities(core::array::from_fn(|i| TargetKey::Entity(i as u64)));
    let mut slots = [EqsQuerySlot::default()];
    let mut results = [EqsResult::default(); K];
    let mut order = [0];
    let mut pool = EqsPool::from_buffers(
        1,
        K,
        EqsBuffers {
            slots: &mut slots,
            results: &mut results,
            active_order: &mut order,
        },
    )
    .unwrap();
    pool.submit(
        EqsRequest {
            query_tag: 0,
            generator: Default::default(),
            agent: AgentId(1),
            top_k: K as u16,
            timeout: TickDelta(5),
            restart_policy: EqsRestartPolicy::FailOnChange,
        },
        source.candidates().0,
        Tick(0),
    )
    .unwrap();
    pool.step_queries(
        Tick(0),
        K as u32,
        &source,
        |_, key| {
            let TargetKey::Entity(i) = key else {
                unreachable!()
            };
            UtilityValue::try_new((K - i as usize) as f32).ok()
        },
        &mut [],
    )
    .unwrap();
    let mut saved = [EqsQuerySlot::default()];
    let mut finalists = [EqsResult::default(); K];
    let mut snap = EqsSnapshot::from_buffers(
        1,
        K,
        EqsSnapshotBuffers {
            slots: &mut saved,
            results: &mut finalists,
        },
    )
    .unwrap();
    pool.capture(&mut snap).unwrap();
    assert_eq!(snap.slots[0].top_k_len, K as u16);
    pool.prepare_restore(&snap).unwrap();
    let mut bytes = [0; 8192];
    let n = encode_eqs_checkpoint(&snap, &mut bytes).unwrap();
    decode_eqs_checkpoint_into(&bytes[..n], &mut snap).unwrap();
    snap.results[K - 1].target = snap.results[0].target;
    assert!(matches!(
        pool.prepare_restore(&snap),
        Err(SpatialError::InvalidField)
    ));
    // The decoder checks the keys independently of the stale digest. Strictly
    // decreasing scores mean the duplicate still satisfies ranking order.
    let n = encode_eqs_checkpoint(&snap, &mut bytes).unwrap();
    assert_eq!(
        decode_eqs_checkpoint_into(&bytes[..n], &mut snap),
        Err(SpatialError::InvalidField)
    );
}

#[test]
fn borrowed_flow_resumes_snapshot_and_wire_mid_portal_group() {
    use crate::{
        flow::*,
        wire_section::{
            encode_flow_checkpoint, flow_checkpoint_len, prepare_flow_wire_restore,
            publish_flow_wire_restore,
        },
    };
    let config = FlowConfig {
        chunk_size: 2,
        chunks_x: 1,
        chunks_y: 1,
        floors: 2,
        origin_chunk_x: -1,
        origin_chunk_y: 0,
        max_goals: 1,
        max_portals: 2,
        layout_skew: FieldLayoutSkew(0),
        tile_pool_pages: 8,
    };
    let req = config.requirements().unwrap();
    assert_eq!((req.page_data, req.cells, req.tile_tables), (32, 8, 2));
    let mut data = [FlowCell::default(); 32];
    let mut links = [FlowLink::default(); 2];
    let mut snapshot_links = [FlowLink::default(); 2];
    let mut refs = [0; 8];
    let mut front = [0; 2];
    let mut back = [0; 2];
    let mut heap = [0; 8];
    let mut positions = [0; 8];
    let mut terrain = [0; 8];
    let mut states = [255; 8];
    let mut goals = [crate::flow::FlowGoal::default(); 1];
    let mut f = FlowField::from_buffers(
        config,
        FlowFieldBuffers {
            page_data: &mut data,
            page_refs: &mut refs,
            front_pages: &mut front,
            back_pages: &mut back,
            heap: &mut heap,
            positions: &mut positions,
            terrain_cost: &mut terrain,
            search_state: &mut states,
            goals: &mut goals,
            portals: &mut links,
        },
    )
    .unwrap();
    let mut sf = [0; 2];
    let mut sb = [0; 2];
    let mut st = [0; 8];
    let mut ss = [0; 8];
    let mut sg = [crate::flow::FlowGoal::default(); 1];
    let mut slot = FlowFieldSnapshot::from_buffers(
        config,
        FlowFieldSnapshotBuffers {
            front_pages: &mut sf,
            back_pages: &mut sb,
            terrain_cost: &mut st,
            search_state: &mut ss,
            goals: &mut sg,
            portals: &mut snapshot_links,
        },
    )
    .unwrap();
    let goal = f.local_to_cell(1, 1, 1).unwrap();
    let start = f.local_to_cell(0, 0, 1).unwrap();
    f.set_weighted_goal(goal, 7).unwrap();
    for x in [1, 0] {
        f.add_portal(FlowPortal {
            from: f.local_to_cell(0, 0, x).unwrap(),
            to: goal,
            cost: core::num::NonZeroU16::MIN,
        })
        .unwrap();
    }
    let mut out = [ReachableCell::default(); 2];
    let mut distances = [0; 8];
    let mut positions = [0; 8];
    let mut queue = [0; 8];
    let mut outgoing = [FlowLink::default(); 2];
    let mut small = ReachableScratch::from_buffers(
        &mut distances[..7],
        &mut queue,
        &mut positions,
        &mut outgoing,
    );
    assert_eq!(
        f.reachable_from_into(start, 1, &mut small, &mut out),
        Err(crate::SpatialError::CapacityExceeded)
    );
    let mut scratch =
        ReachableScratch::from_buffers(&mut distances, &mut queue, &mut positions, &mut outgoing);
    let reached = f
        .reachable_from_into(start, 1, &mut scratch, &mut out)
        .unwrap();
    assert_eq!((reached.written, reached.truncated), (2, false));
    assert_eq!(
        out,
        [
            ReachableCell {
                cell: start,
                cost: 0
            },
            ReachableCell {
                cell: goal,
                cost: 1
            }
        ]
    );
    let report = f.step_slice(Tick(0), 2).unwrap();
    assert_eq!((report.settled_cells, report.portal_visits), (1, 1));
    let digest = f.canonical_digest();
    f.capture(&mut slot).unwrap();
    let mut dst = [0; 384];
    let len = encode_flow_checkpoint(&f, &mut dst).unwrap();
    assert_eq!(flow_checkpoint_len(&f).unwrap(), len);
    f.clear_portals().unwrap();
    let prepared = prepare_flow_wire_restore(&f, &dst[..len]).unwrap();
    publish_flow_wire_restore(&mut f, prepared);
    assert_eq!(f.canonical_digest(), digest);
    assert_eq!(f.step_slice(Tick(1), 1).unwrap().portal_visits, 1);
    let continued = f.canonical_digest();
    let prepared = f.prepare_restore(&slot).unwrap();
    f.publish_restore(prepared);
    assert_eq!(f.canonical_digest(), digest);
    f.recycle(&mut slot).unwrap();
    f.step_slice(Tick(1), 1).unwrap();
    assert_eq!(f.canonical_digest(), continued);
    assert_eq!(
        f.step_slice(Tick(2), 10).unwrap().status,
        FlowStatus::StagedForNextTick
    );
    let token = f.prepare_commit(Tick(3)).unwrap();
    assert!(token.will_publish());
    assert!(f.publish_commit(token));
    assert_eq!(f.sample_flow(start).unwrap().cost, 8);
    assert_eq!(f.sample_flow(start).unwrap().next, FlowNext::Portal(goal));
}

#[test]
fn eqs_target_layout_baselines() {
    assert_eq!(core::mem::size_of::<crate::eqs::EqsResult>(), 32);
}
