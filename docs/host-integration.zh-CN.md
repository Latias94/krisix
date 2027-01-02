# Krisix 宿主接入最佳实践指南

[English](host-integration.md) | [简体中文](host-integration.zh-CN.md)

本文档面向游戏引擎、权威联机服务器与回滚仿真（Rollback）宿主开发者，按真实接入顺序系统梳理 `krisix`、`krisix-spatial`、`krisix-htn`、`krisix-crowd`、`krisix-search` 与 `krisix-cook` 的集成方法——从选型与资产烘焙、运行时初始化、标准单帧管线与回滚对账，到 ECS 适配、万人战场调优与跨机不同步（Desync）排障。

## 目录

1. [架构边界、职责划分与接入档位选型](#1-架构边界职责划分与接入档位选型)
2. [资产管线、声明式编排与在线热重载](#2-资产管线声明式编排与在线热重载)
3. [运行时初始化、容量规划与 `#![no_std]` / `alloc`](#3-运行时初始化容量规划与-no_std--alloc)
4. [浮点确定性、多线程与标准单帧生命周期](#4-浮点确定性多线程与标准单帧生命周期)
5. [回滚环、回调纪元与 `EffectDelivery` 副作用对账](#5-回滚环回调纪元与-effectdelivery-副作用对账)
6. [引擎接入蓝图（ECS / Bevy 与万人分层战场）](#6-引擎接入蓝图ecs--bevy-与万人分层战场)
7. [高吞吐优化与动态 LOD 调优](#7-高吞吐优化与动态-lod-调优)
8. [便携检查点（`KRISIXCP` / `KRISIXDL`）、跨架构中继与 Desync 排障](#8-便携检查点krisixcp--krisixdl跨架构中继与-desync-排障)
9. [上线前核对清单（Pre-Flight Checklist）](#9-上线前核对清单pre-flight-checklist)

---

## 1. 架构边界、职责划分与接入档位选型

Krisix 是纯 Rust 的**决策微内核（Decision Microkernel）**，而不是游戏引擎或 ECS 框架。五个运行时 crate（`krisix`、`krisix-spatial`、`krisix-htn`、`krisix-crowd`、`krisix-search`）均遵循 `#![no_std]`、`#![forbid(unsafe_code)]`、空默认特性，不创建任何线程，且在初始化预留完成后**热路径零堆分配**。

### 职责边界

| 职责 | 归属方 | 说明 |
| --- | --- | --- |
| 世界状态、坐标、物理、动画、ECS 组件 | **宿主（Host）** | 在 `plan_tick` 与 `run_batch` 期间通过只读 `WorldView` / `CrowdWorldView` 暴露。 |
| 线程池、任务调度器、异步 I/O、网络层 | **宿主（Host）** | 由宿主将互不重叠的 `worker_range` 切片派发到 `1..=16` 个线程。 |
| 回滚历史环形缓冲区（如 `reelback-core` 或自研环） | **宿主（Host）** | 宿主持有预分配快照环，并驱动全参与者联合 `prepare_restore -> publish_restore`。 |
| 游戏副作用（伤害、特效、音效、RPC、实体生成） | **宿主（Host）** | 依据已提交的 `IntentSlot` / `IntentEvent`，经 `krisix::reconcile` 或自研账本驱动。 |
| Target-Paired IAUS 评分、通道/资源掩码、全局配额租约 | **`krisix`** | 7 阶段单提交确定性流水线与规范 BLAKE3 状态摘要。 |
| 2.5D 影响力网格、2.5D `FlowField`、CSR 战术图、分片 EQS | **`krisix-spatial`** | 深度-1 扩展；F+1 可见性；引用计数 Tile-CoW 快照。 |
| 有界全序 HTN 规划器 | **`krisix-htn`** | 深度-1 扩展；扁平撤销栈；F+1 可见性；拒收隔离。 |
| 1 万–5 万级全宽跨单位 SIMD 人群与 F+1 军团军令 | **`krisix-crowd`** | 深度-1 扩展；分离存活/休眠位图 + 256 单位 CoW 页（伤亡零页复制）。 |
| 有界战术前瞻搜索（Beam / Minimax / Expectimax） | **`krisix-search`** | 深度-1 扩展；非递归调用者缓冲、有符号定点 `SearchScore` 与整数权重 `Chance` 节点。 |
| 离线编排、多诊断与静态 Lint、资产包、调试符号、检查点 Diff | **`krisix-cook`** | 深度-2 离线/工具层 crate；`serde` 依赖仅隔离于此。 |

### 接入档位选型

| 游戏场景 | 推荐 Crate 组合 | 典型规模 |
| --- | --- | --- |
| 回合制战棋、动作游戏敌人、竞技场 Bot | `krisix` + `krisix-spatial`（多 AP 连招配 `krisix-search`，离线配 `krisix-cook`） | 10–2,000 个 Agent |
| 小队战术、潜行、带掩体与多步计划的 RTS 微操 | `krisix` + `krisix-spatial` + `krisix-htn` | 50–1,000 个战术 Agent + 空间场 |
| 万人大规模战场（《全面战争》/《最高指挥官》级） | `Kernel` 军团 + `FlowField` + `CrowdWorld` 单兵（按需配 `krisix-htn`） | 40–400 个编制 + 10,000–50,000+ 士兵 |

### 稳定标识与瞬态索引

- **可跨帧、跨回调、跨快照持久化保存**：`AgentId`、`GroupId`、`PhaseSlot`、`ActionId`、`ChannelId`、`ScopeId`、`PoolId`、`SlotKey`、`TargetKey`、`ActivationId`、`ExecutionId`、`lease_id: u64`、`EffectId`、`EqsQueryId`、`CrowdUnitId`、`CrowdGroup`。
- **每批次结束后必须丢弃**：`AgentIdx` 以及 `TickPlan` 内部工作索引仅为当帧物理槽位，严禁存入 ECS 组件、异步回调或检查点。
- **始终成对比较 `(ActionId, TargetKey)`**：Krisix 将动作与具体目标作为一个整体处理迟滞（Hysteresis）、抢占与执行身份。

---

## 2. 资产管线、声明式编排与在线热重载

在离线构建阶段（构建脚本、CLI 或编辑器）通过命令式 Builder（`BrainBuilder`、`HtnDomainBuilder`、`CrowdConfigBuilder`）或开启 `krisix-cook` 的 `serde` 特性后通过声明式 `authoring::BundleDocument` 编排资产；完成单遍多诊断与跨资产校验后，烘焙为一份 Wire v1 `KRISIXBN` 二进制包，并在运行时一次解码：

```rust
use krisix::prelude::*;
use krisix_cook::prelude::*;
use krisix_htn::prelude::*;
use krisix_spatial::prelude::*;

// 1. 离线诊断与烘焙（开启 `serde` 时也可直接调用 `BundleDocument::compile()`）：
let extras = BundleExtras::new()
    .with_spatial_grid(&grid_cfg)
    .with_htn_domain(&built_htn)
    // 发布构建传 `false` 剥离调试符号以减小包体：
    .with_symbols(cfg!(debug_assertions));

let diagnostics = diagnose_bundle(&built_brain, &extras);
assert!(!diagnostics.has_errors());
let cooked = cook_bundle(&built_brain, extras)?;

// 2. 运行时单次解码（使用 `WireLimits::DEFAULT` 或宿主自定义上限如 16 MiB）：
let decoded = decode_bundle(
    cooked.as_bytes(),
    &WireLimits::DEFAULT,
    DecodeOptions::new().with_spatial(FieldLayoutSkew(0), tile_pool_pages),
)?;
```

### 资产契约要点

- **声明式 `serde` 编排**：将 JSON、RON 或 TOML 反序列化为 `authoring::BundleDocument` 并调用 `doc.compile()`，内部复用完全一致的 Builder、`diagnose_bundle` 与 `cook_bundle` 流水线。作用域、动作、槽位、事实、任务与原型全部按名称引用（支持前向引用），数值 ID 均由编译器分配，同时运行时 crate 保持零 `serde` 依赖。
- **跨资产 HTN 校验**：`cook_bundle` 与 `decode_bundle` 均会强制校验每个 HTN 原子任务的 `ActionId` 必须存在于 `BuiltBrain` 中，有目标动作须提供有效 `TargetKey` 或 `FactKind::Target` 事实槽位，无目标动作不得携带多余目标。对于槽位分区（`QuotaKeying::ByTargetSlot` / `ByGroupAndSlot`）与立足格分区（`ByVantageCell` / `ByGroupAndVantageCell`）配额池，动态目标事实的默认值及全部 `Set` / `CopyFact` 写入须满足对应目标类型约束；规划前应先填入具体目标，`propose_current_step` 会拒绝空目标，完整双池目标兼容性由 `Kernel::push_external_proposal` 最终把关。
- **`O(1)` 克隆与所有权移交**：`CompiledBrain`、`CompiledDomain`、`CompiledCrowdConfig` 均以 `Arc<[T]>` 持有不可变表，且 `DecodedBundle.symbols` 为 `Option<Arc<DebugSymbolTable>>`，因此 `DecodedBundle::clone()` 全字段均为 `O(1)`。进程内直接构建时，可通过 `BuiltHtnDomain::into_domain()` 与 `BuiltCrowdConfig::into_config()` 零拷贝移交所有权给 `Arc::new(...)` 与 `new_shared`。
- **仅 Core 与 `#![no_std]` 加载**：仅使用 Core 时可直接调用 `krisix::wire_codec::decode_brain_envelope_owned`，无需引入 `krisix-cook`。纯 `#![no_std]` 环境下通过 `EnvelopeView::parse_with_support` 与第 8 节编解码器零分配载入外部缓冲区。
- **16 张调试符号表**：开发与测试环境保留 `DEBUG_SYMBOLS`，配合 `DebugSymbolTable::{hydrate_trace, hydrate_intent_slot, hydrate_intent_event}` 可将数值 ID、组黑板槽位与共享冷却组还原为可读符号，便于日志、可视化叠加与检查点 Diff；符号表绝不进入仿真摘要。

### 在线参数热重载

帧间热更新前，先调用 `classify_brain_compatibility`（或资产包级 `classify_bundle_compatibility`）判定变更级别。`ParametersOnly` 级改动（响应曲线、权重、迟滞、冷却、优先级、配额容量）可原位热重载并完整保留在线槽位值；若在线执行、配额容量或存量租约超出收缩后的 `quota_lease_ticks` 上界，会返回 `KrisixError::InvalidBrain` 且保证原状态零变化：

```rust
match classify_brain_compatibility(kernel.brain(), &new_brain) {
    AssetCompatibility::Unchanged | AssetCompatibility::SymbolsOnly => {
        // 无需改动内核；按需替换宿主侧 Arc<DebugSymbolTable> 即可。
    }
    AssetCompatibility::ParametersOnly => {
        kernel.try_hot_reload_brain(Arc::new(new_brain))?;
    }
    AssetCompatibility::RebuildRequired => {
        // 在干净边界按新 CompiledBrain 重建 Kernel。
    }
}
```

---

## 3. 运行时初始化、容量规划与 `#![no_std]` / `alloc`

所有运行时在构造阶段一次性预留容量，容量不足时一律 fail-closed 返回类型化错误且不修改权威状态。全部 `'static` 托管运行时、编译资产、快照与批处理输出均实现 `Send + Sync + 'static`，可直接作为多线程 ECS `Resource` 持有。

### 七大运行时构造速查表

| 运行时 | 托管 / 共享构造（`alloc`） | 外部切片构造（`#![no_std]`） | 容量计算接口 | 快照分配（`alloc`） |
| --- | --- | --- | --- | --- |
| `Kernel` | `new_owned` / `new_shared(Arc<CompiledBrain>, ..)` | `from_buffers` | `KernelRequirements::compute(&brain, cfg)?` | `kernel.alloc_snapshot()` |
| `ChunkedGridField` | `new_owned(cfg)` | `from_buffers` | `grid_cfg.requirements()?` | `grid.alloc_snapshot()` |
| `FlowField` | `new_owned(cfg)` | `from_buffers` | `flow_cfg.requirements()?` | `flow.alloc_snapshot()` |
| `TacticalGraphField` | `new_owned(cfg, ..)` | `from_buffers` | `graph_cfg.requirements()?` | `graph.alloc_snapshot()` |
| `EqsPool` | `new_owned(max_queries, max_top_k)` | `from_buffers` | `EqsRequirements::compute(max_queries, max_top_k)?` | `eqs.alloc_snapshot()` |
| `HtnPlanner` | `new_owned` / `new_shared(Arc<CompiledDomain>, ..)` | `from_buffers` | `PlannerRequirements::compute(&domain, limits)?` | `planner.alloc_snapshot()` |
| `CrowdWorld` | `new_owned` / `new_shared(Arc<CompiledCrowdConfig>, ..)` | `from_buffers` | `CrowdWorldConfig::{scratch_len, cadence_capacity}` | `crowd.alloc_snapshot()` |

> 开启 `alloc` 时，全部 7 个运行时（包括 `from_buffers` 借用实例）均提供不可失败的 `alloc_snapshot()`。使用 `HtnPlanner::from_buffers` 时，`PlannerRequirements::monitor_slots` 用于计算 `working_monitors`、`staged_monitors` 与 `active_monitors` 切片长度。

### `KernelConfig` 与 ADR-0004 `MandatoryLimits`

推荐以 `KernelConfig::for_brain(&brain, max_agents, max_leases)` 为起点，再按所有存活 Agent（含休眠 Agent）的五类强制工作最坏并发上界配置 `MandatoryLimits`：

```text
MandatoryCapacity >=
    max_feedback
  + max_events_and_invalidations
  + max_due_deadlines
  + max_expiring_leases
  + max_extension_mandatory
```

- 强制工作永远在消耗可选步频预算（`optional_budget`）**之前**全部准入。
- 各队列推入和 `plan_tick` 均可能返回 `KrisixError::MandatoryOverload`；准入失败会完整保留此前已入队的数据，便于宿主留存重试。
- 可在调用 `plan_tick` 前通过 `pending_feedback_len()`、`pending_events_len()`、`pending_invalidations_len()`、`pending_extension_mandatory_len()` 与 `pending_external_proposals_len()` 监控全部五类队列水位。

### CoW 页池容量规划（`Grid`、`FlowField`、`CrowdWorld`）

- **`ChunkedGridField` 与 `FlowField`**：`cfg.min_tile_pool_pages()?` 覆盖一组活动前后缓冲区。若相邻快照间所有瓦片均可能改写，为每个保留的回滚槽位额外预留一组（未改写瓦片自动 CoW 共享页面）：

  ```rust
  cfg.tile_pool_pages = cfg.min_tile_pool_pages()? * (rollback_ring_slots + 1);
  ```

- **`CrowdWorld`**：`CrowdWorldConfig::new(max_units, max_group_orders, rollback_ring_slots)` 默认按全员变动的最坏情况为 256 单位数据页池与索引池预留余量；如需更紧凑内存占用，可直接调低 `page_pool_slots` 与 `index_pool_slots`。

---

## 4. 浮点确定性、多线程与标准单帧生命周期

### 浮点确定性与多线程派发

跨指令集逐比特一致（`Scalar4`、`Sse2`、`Avx2`、`Neon`、`Wasm128`）依赖两条铁律：

1. **所有参与仿真的线程都必须持有 `DeterministicFpGuard`。**
   凡调用 `Kernel`（`plan_tick`、`run_batch`、`prepare_commit`、`publish_commit`、`tick_all`、`capture*`、`restore`、`explain_agent_scoring*`）、`ChunkedGridField`（`step_slice`、`commit`、`capture*`、`restore`）、`FlowField`（`step_slice`、`commit`）、`TacticalGraphField::step_slice` 或 `CrowdWorld`（`run_batch`、`tick_all`、`capture*`、`restore`）的线程均须进入 Guard 作用域：

   ```rust
   use krisix::prelude::*;
   use verim::fp_guard::DeterministicFpGuard;

   // 主仿真线程：
   let _fp = DeterministicFpGuard::enter();

   // 启动时为每个 worker 预分配可复用 BatchOutput（热路径零分配）：
   let plan = kernel.plan_tick(&world, tick, optional_budget, digests.is_some())?;
   let num_workers = batches.len();

   // 在作业系统 / rayon::scope 中派发：
   // batches.par_iter_mut().enumerate().try_for_each(|(worker_idx, batch)| {
   //     let _fp = DeterministicFpGuard::enter();
   //     batch.clear(trace_enabled);
   //     let range = plan.worker_range(worker_idx, num_workers);
   //     kernel.run_batch(&plan, range, &world, SimdMode::Auto, ScoringMode::Pruned, batch)
   // })?;
   ```

2. **工作线程数无关与归并顺序无关。**
   `plan.worker_range(worker_idx, num_workers)` 将 `0..plan.work_count` 切分为连续且互不重叠的区间（支持 `1..=16` 线程）；`prepare_commit` 会严格校验完整覆盖（无空洞、无重叠、无视顺序），确保 1 线程与 8 线程产出的意图和 BLAKE3 摘要完全逐比特一致。`CrowdWorld` 的 `plan_tick -> run_batch -> prepare_commit / publish_commit` 遵循完全相同的契约。

> **`ScoringMode::Pruned` vs `Exhaustive`**：剪枝可能跳过被淘汰动作的考量轴读取（从而不触发未读轴上的输入错误）。建议在评分前校验宿主输入，或在测试中以 `ScoringMode::Exhaustive` 覆盖全轴；输入合法时两种模式选出的胜者完全一致。

### 标准单帧生命周期（第 `t` 帧）

重型空间扩散、流场求解、EQS 查询、HTN 规划与军令投射统一遵循 **F+1 可见性**：第 `t - 1` 帧完成的后台计算在第 `t` 帧帧首发布，彻底消除帧内系统执行顺序耦合。初始化第 0 帧后应先捕获干净联合锚点，再接纳玩家或网络输入。

1. **帧首发布上一帧完成的空间与流场结果。** 先对所有参与的空间场调用 `prepare_commit`，全部成功后再依次 `publish_commit`。完成帧号严格小于 `t` 的结果才会在本帧可见；前台写入（`set_wall`、`splat_stamp_ex`、`shift_origin`、`set_origin`、`set_edge_weight`）会使暂存计算失效并递增 `FieldRevision`。

   ```rust
   if tick.0 > 0 {
       let pg = grid.prepare_commit(tick)?;
       let pgraph = graph.prepare_commit(tick)?;
       let pflow = flow.prepare_commit(tick)?;
       grid.publish_commit(pg);
       graph.publish_commit(pgraph);
       flow.publish_commit(pflow);
   }
   ```

2. **按序应用外部修改并冻结只读观测。** 按确定顺序先应用本帧玩家/网络操作，再施加自主印记（优先使用原子批量的 `set_walls_batch`、`set_cells_batch`、`splat_stamps_ex_batch`、`set_traversal_costs_batch` 及 `shift_origin` / `set_origin`）。采样空间场（`grid.sample`、`grid.top_k_into`、`flow.sample_flow`、`flow.sample_direction_smooth`、`graph.sample_node`）构造冻结 `WorldView`，调用 `planner.set_facts(&updates)?` 原子更新 HTN 事实（查看 `FactChangeReport` 的执行监视器失效标记与 `facts_dirty_since_plan()`），并按 `AgentId` 升序入队反馈、事件与失效信号。

3. **推进分片 EQS / HTN 并提交外部提案。** 执行 `eqs.step_queries_on_grid` / `step_queries_on_graph`（或双预算 `step_queries_budgeted`）与 `planner.step_plan`（排障时用 `step_plan_traced`），将唤醒前缀喂入 `kernel.push_extension_mandatory`。
   - **单帧有序 EQS 预留降级**（如首推掩体被抢时同帧自动退选次优掩体）：先确认 `eqs.status_at_stamp(query_id, tick, source_stamp) == Some(EqsStatus::Ready)`，再用 `reservation_proposals_into` 生成候选批次并通过 `kernel.push_external_proposals` 提交：

     ```rust
     let mut proposals = [ActionProposal::default(); 3];
     let action_def = brain.action(cover_action).unwrap();
     let pool_def = brain.quota_pool(action_def.quota_pool.unwrap()).unwrap();
     let incumbent = kernel.active_execution(agent, action_def.channel);
     let n = reservation_proposals_into(
         &eqs,
         query_id,
         tick,
         graph.source_stamp(),
         agent,
         action_def,
         pool_def.keying,
         |t| incumbent.is_some_and(|e| e.action == cover_action && e.target == t),
         |t| world.is_cover_still_unblocked(t),
         proposals.len(),
         &mut proposals,
     )?;
     kernel.push_external_proposals(&proposals[..n])?;
     ```

   - **HTN 原子步骤提案**：仅在 Core 成功接收入队后记录 `proposed_step`：

     ```rust
     let mut proposed_step = None;
     if let Some(step) = planner.current_step()
         && !planner.is_active_step_in_flight()
         && let Some(action_def) = brain.action(step.action)
         && let Some(proposal) = planner.propose_current_step(action_def, UtilityValue::ONE, false)?
     {
         kernel.push_external_proposal(proposal)?;
         proposed_step = Some(step);
     }
     ```

4. **评估 Core（及 Crowd）并执行联合提交屏障。** 多线程跑完 `plan_tick -> run_batch` 后，调用一行 `planner.resolve_step_commit_outcome(&kernel, &prepared_k, proposed_step)?` 统一解析 HTN 提交结论——其内部同时核对新提案的 `kernel.prepared_verdict`（`verdict.is_accepted()` 与精确 `(action, target)`）以及在途步骤的 `kernel.prepared_exit`（覆盖反馈完成、`max_duration_ticks` 超时、`quota_lease_ticks` 到期、宿主失效、作用域切换与同/跨通道 `ResourceMask` 抢占）。**务必等所有参与者都完成 `prepare_commit` 后，再统一 `publish_commit`：**

   ```rust
   let prepared_k = kernel.prepare_commit(&plan, &batches)?;
   let outcome = planner.resolve_step_commit_outcome(&kernel, &prepared_k, proposed_step)?;
   let prepared_h = planner.prepare_commit(tick, outcome)?;
   let prepared_c = crowd.prepare_commit(&crowd_plan, &crowd_batches)?;

   let report = kernel.publish_commit(prepared_k, &mut trace, digests.as_mut());
   planner.publish_commit(prepared_h);
   let crowd_report = crowd.publish_commit(prepared_c, &crowd_batches);
   ```

5. **应用意图、投射 F+1 军令并暂存下帧分片。** 消费 `kernel.committed_slots()`、`kernel.committed_events()` 与 `crowd_batch.transitions()`，推进确定性移动与战斗逻辑；随后将已提交军令通过 `CrowdWorld::set_group_orders`（及 `set_group_cadence`）投射给第 `t + 1` 帧；最后以确定性预算执行 `grid.step_slice`、`graph.step_slice`、`flow.step_slice`（若要 `EveryTick` 网格每帧完成整轮扩散，传 `u32::MAX`），并在接收下一帧编辑前捕获第 `t + 1` 帧干净快照锚点。

> **失败回退规则**：若任意 `prepare_commit` 失败，直接丢弃未使用的准备凭证。由于 Core 会保留入队输入，但第 1/2 步可能已改写空间场，若需整帧重试，须从干净锚点联合恢复**全部**参与者和宿主状态后再重放一次输入。

---

## 5. 回滚环、回调纪元与 `EffectDelivery` 副作用对账

### 热路径 CoW 快照环与统一回收契约

启动时通过各运行时不可失败的 `alloc_snapshot()` 预分配长度为 `R` 的快照环。全部 7 个运行时对称提供 `capture`、`prepare_restore`、`publish_restore` 与单参与者 `restore`：

- **微秒级热环（`capture`）vs. 审计快照（`capture_with_digest`）**：`Kernel`、`ChunkedGridField`、`FlowField` 与 `CrowdWorld` 调用 `capture(&mut slot)?` 时跳过 BLAKE3 计算（`canonical_digest()` 为 `None`，CoW 恢复达微秒级）；仅在构建 Wire v1 `KRISIXDL` 增量基线、跨架构审计或调试断言时调用 `capture_with_digest(&mut slot)?`。
- **退役前显式回收 CoW 快照**：销毁退役 CoW 快照前必须调用 fail-closed `grid.recycle(&mut slot.grid)?`、`flow.recycle(&mut slot.flow)?` 与 `crowd.recycle(&mut slot.crowd)?` 释放页引用（在同一页池内复用到已绑定槽位时，`capture` 也会自动回收旧引用）。非 CoW 快照（`KrisixSnapshot`、`GraphSnapshot`、`EqsSnapshot`、`HtnSnapshot`）提供 `mark_recycled()` 清理元数据。

### 联合恢复屏障

回滚到 `restore_tick`（将要重演的首帧）时，先完成**全部**参与者的 `prepare_restore`，全部校验通过后再在统一发布屏障内提交恢复并联动 `krisix::reconcile`。`CallbackEpochTable` 与 `EffectDeliveryReconciler` 均为 `#![no_std]` 且严格位于仿真快照与 BLAKE3 摘要之外：

```rust
// 1. 先校验并准备所有参与者（此阶段零权威状态修改）：
let pk = kernel.prepare_restore(&slot.core)?;
let pg = grid.prepare_restore(&slot.grid)?;
let pf = flow.prepare_restore(&slot.flow)?;
let pgraph = graph.prepare_restore(&slot.graph)?;
let pe = eqs.prepare_restore(&slot.eqs)?;
// 在回滚点核对执行中的步骤与 Core 的执行键、动作和完整目标。
let ph = planner.prepare_restore_with_kernel(&slot.htn, &pk)?;
let pc = crowd.prepare_restore(&slot.crowd)?;

// 2. 原子发布恢复、作废废弃分支回调并裁剪待结算副作用
//    （已触发的 DeduplicatedEdge ID 保留在去重账本中）：
kernel.publish_restore(pk);
grid.publish_restore(pg);
flow.publish_restore(pf);
graph.publish_restore(pgraph);
eqs.publish_restore(pe);
planner.publish_restore(ph);
crowd.publish_restore(pc);
callbacks.on_restore(restore_tick, |key| kernel.validate_feedback(key).is_ok())?;
reconciler.on_rollback(restore_tick);
```

### 作废废弃分支回调（`CallbackEpochTable`）

从第 15 帧回滚到第 10 帧时，快照会还原内核的单调 `activation_id` 与 `execution_id` 计数器；旧分支第 12 帧启动的异步任务与重演后新建的执行可能生成**完全相同的 `FeedbackKey`**。仅按 `FeedbackKey` 匹配迟到回调会让旧任务错误地结算新执行。

1. 发起异步任务（动画蒙太奇、寻路、技能前摇）时，调用 `callbacks.register(origin_tick, key)?`，仅将单调递增的 `RegistrationId` 交给异步回调。
2. 在联合恢复屏障内（全部 `prepare_restore` 成功后）调用 `callbacks.on_restore(restore_tick, |key| kernel.validate_feedback(key).is_ok())?`，推进 `HostBranchEpoch`、仅保留 `origin_tick < restore_tick` 的幸存执行，并立即作废所有废弃分支句柄（详见 [ADR-0006](adr/0006-rollback-feedback-and-effect-delivery.md)）。
3. 回调到达时调用 `callbacks.admit_into(registration_id, status, &mut kernel)?`：内部同时校验分支纪元与存活执行身份，入队 `ActionFeedback` 并在终态成功后自动关闭注册（若遇 `MandatoryOverload` 则保留注册供重试）。

### 三种 `EffectDelivery` 策略处理规范（`EffectDeliveryReconciler`）

每帧提交后将 `kernel.committed_events()` 喂入 `reconciler.ingest_tick(...)`，当网络确认水位推进时调用 `reconciler.advance_settlement(...)` 释放已确认的权威副作用：

```rust
let rec_report = reconciler.ingest_tick(tick, kernel.committed_events(), |slot, effect_id| {
    host.play_one_shot_vfx_and_audio(slot, effect_id);
});
debug_assert_eq!(rec_report.overflowed_deferred, 0);

if let Some(confirmed_tick) = netcode.confirmed_tick() {
    reconciler.advance_settlement(confirmed_tick, |origin_tick, slot| {
        host.apply_authoritative_settled_effect(origin_tick, slot);
    })?;
}
```

| `EffectDelivery` | 宿主推荐处理方式 | 典型场景 |
| --- | --- | --- |
| `Continuous` | 每帧遍历 `kernel.committed_continuous_slots()`（或筛选 `committed_slots()`），含进入帧在内每槽位每帧应用一次。 | 移动朝向、瞄准姿态、循环动作状态、举盾开关。 |
| `DeduplicatedEdge` | 由 `EffectDeliveryReconciler::ingest_tick` 经有界账本与显式 `EdgeOverflowPolicy::{EvictOldest, SuppressNew}` 去重；`advance_settlement` 自动清理已结算 ID。 | 枪口火光、受击音效、一次性抛射物 VFX、飘字提示。 |
| `DeferredUntilSettlement` | 由 `ingest_tick` 暂存、回滚时经 `on_rollback(restore_tick)` 裁剪，确认后经 `advance_settlement(settled_tick, ...)` 按 `(tick, 发布序)` 释放。按最坏未结算窗口配置 `deferred_cap`（检查 `overflowed_deferred == 0`），或宿主持久化并幂等提交。 | 权威经济结算、成就写入、埋点统计、外部 RPC。 |

> **严禁将投递账本容量耦合进确定性仿真准入**：`DeduplicatedEdge` 去重账本与确认水位属于**宿主本地表现层状态**。`EffectDeliveryReconciler::ingest_tick` 刻意保持无阻塞（仅在 `ReconcileTickReport` 中记录淘汰/抑制次数而永不阻塞 `publish_commit`），避免确认延迟不同的对端产生分叉。可通过 `kernel.intent_digest()` / `snap.intent_digest()`（与 `StageId::IntentPublication` 逐字节一致）直接比对前过滤意图摘要。

---

## 6. 引擎接入蓝图（ECS / Bevy 与万人分层战场）

### 单组件 ECS / Bevy 适配器

Krisix 不绑定任何 ECS 框架，可同等服务于 Bevy、自研 C++/Rust 引擎、macroquad 或 Godot GDExtension。在 Bevy 中将 `'static` `Arc` 共享运行时放入 `Resource`，并为 AI 实体挂载极薄 `Copy` 组件即可：

```rust
use std::sync::Arc;
use bevy::prelude::*;
use krisix::prelude::*;

#[derive(Component, Clone, Copy)]
pub struct KrisixAgent {
    pub id: AgentId,
    pub phase: PhaseSlot,
}

#[derive(Resource)]
pub struct AiRuntime {
    // 通过 `Arc<CompiledBrain<'static>>` 与 `Kernel::new_shared` 获得原生 `'static` 所有权
    // （无需 `Box::leak`；切换关卡直接 Drop 释放内存）。
    pub brain: Arc<CompiledBrain<'static>>,
    pub kernel: Kernel<'static, 'static>,
    pub batch: BatchOutput<'static>,
    pub tick: u64,
    pub trace_enabled: bool,
}

// 单单位 HTN 规划器同理可通过 `HtnPlanner::new_shared(Arc::clone(&domain), ...)`
// 直接作为 `'static` ECS Component 或表项存放。
//
// 推荐的 FixedUpdate 系统执行顺序：
// 1. `sync_krisix_spawn_despawn`：按 `AgentId` 排序同步增删 `KrisixAgent`
//    （严禁依赖 ECS Archetype 或 HashMap 遍历顺序）。
// 2. `publish_spatial_and_build_view`：先发布上帧空间结果，再投影坐标、血量、
//    候选目标与空间采样到有序只读 `WorldView`。
// 3. `step_krisix_runtimes`：进入 `DeterministicFpGuard`，推进扩展分片并执行
//    `plan_tick -> run_batch -> prepare_commit -> publish_commit`。
// 4. `apply_intents_and_stage_spatial`：将已提交意图同步到 ECS 组件，推进确定性移动，
//    随后暂存下帧 `step_slice`。
```

> **Agent 销毁三件套配对**：销毁 Agent 时，必须在推进查询或复用 `AgentId` 之前将 `kernel.despawn_agent(id)?`（或原子批量 `despawn_agents`）与 `eqs.cancel_agent_queries(id)` 配对调用，**并同步退役/销毁该 Agent 对应的 `HtnPlanner`**（如有）。取消 EQS 查询可避免过期唤醒，退役规划器可避免残留悬空的在途 `FeedbackKey`（否则后续 `resolve_step_commit_outcome` 会返回 `HtnError::InvalidSettlement`）。

### 万人分层战场架构（10,000–50,000+ 单位）

**切勿**将 50,000 名单兵直接注册为 `Kernel` Agent——每个 `Kernel` Agent 都带有完整多通道状态、冷却、黑板槽位、配额租约与全量快照（5 万代理约 `55–150 MB`），且无目标单兵动作会导致水平目标 SIMD 通道空转。推荐采用《全面战争》/《最高指挥官》式四层指挥架构：

| 战场层级 | 典型规模 | Krisix 对应落点 |
| --- | --- | --- |
| **军团 / 战区指挥官** | 2–8 支军队 | `HtnPlanner` + 动态边权 `TacticalGraphField` + `EqsPool`（0.2–2 Hz 宏观命令） |
| **编制 / 团级单位与武将** | 40–400 个编制（`200 × 250 = 50,000` 士兵） | `Kernel` Agent（Target-Paired IAUS、`ResourceMask` 阵型互斥锁、双池 8 模式 `QuotaKeying`、宿主驱动 `SlotKey::Group` 组黑板、`CooldownGroupId` 共享冷却组、动态 `set_agent_cadence` LOD，以及下帧人群直方图反馈 `action_counts_into` / `group_summaries_into`） |
| **战术势场与攻城流场** | `256 × 256 × 4` 势场 + `256 × 256 × 2` 流场 | `ChunkedGridField`（逐层 `with_layer_diffusion`、真零 CoW 静态层、`visit_region` / `top_k_into`、`splat_stamp_ex`）+ 多目标加权 `FlowField`（`set_weighted_goal`、`shift_origin` / `set_origin`、`sample_direction_smooth`、正向 `reachable_from_into`） |
| **海量单兵执行层** | 10,000–50,000+ 士兵 | `CrowdWorld` 按连续 `(archetype, group)` 跑全宽跨单位 SIMD、分组 `CrowdGroupCadence`、`CrowdGroupWeightOverlay` 阵型偏置与稳定 `out.transitions()` 事件流 |

万人战场关键实践（完整示例见 [`crates/krisix-crowd/examples/crowd_50k_regiments.rs`](../crates/krisix-crowd/examples/crowd_50k_regiments.rs)）：

1. **按建制连续生成**：同团同原型士兵连续 `spawn_unit`，使 256 单位 `CrowdPage` 自然构成满宽同质 `(archetype, group)` SIMD 批次。
2. **先联合发布，再做 F+1 军令投射**：帧 `F` 将 `Kernel`、`FlowField`、`CrowdWorld` 全部 `prepare_commit` 并 `publish_commit`（严禁在 `prepare_commit` 与 `publish_commit` 之间修改军令或步频）；发布完成后再经 `CrowdWorld::set_group_orders` 投射下帧军令，并用 `action_counts_into` / `group_summaries_into` 将战损与士气回馈给帧 `F+1` 的团级决策。
3. **零页复制伤亡与休眠**：齐射伤亡调用 `CrowdWorld::despawn_units`，远景休眠调用 `set_group_sleep` / `set_units_sleep`——两者仅改写顶层 `alive_bits` / `sleep_bits`，触发**零次** `CrowdPage` CoW 复制。

---

## 7. 高吞吐优化与动态 LOD 调优

主循环跑通后，可在严格保持跨指令集逐比特一致的前提下按需启用以下优化：

1. **覆写批量观测接口（`read_input_batch` 与 `spatial_probe_batch`）**：
   将按 `AgentId` 查 ECS/黑表的开销摊销到每个 SIMD 块仅一次（4-lane 后端为 4 目标，AVX2 为 8 目标）。当 `out.len() < targets.len()` 时须返回 `Err(KrisixError::CapacityExceeded)`；内核随后在 SIMD 内完成 `[0.0, 1.0]` 有穷校验与 `-0.0`/次正规数归零。每个写入的 `out[i]` 必须与 `read_input(agent, targets[i], input)` 逐位一致且不依赖 `targets.len()`（禁用硬件 FMA 与非 IEEE 近似）。`spatial_probe_batch` 仅在整块全部存活时调用，一旦前序轴剪枝即自动回退单点 `spatial_probe`，确保淘汰目标绝不触发昂贵射线探针。

   ```rust
   impl WorldView for FastWorld {
       fn read_input(
           &self,
           agent: AgentId,
           target: TargetKey,
           input: InputKey,
       ) -> Result<NormalizedScore, KrisixError> {
           NormalizedScore::try_new(self.eval_axis(agent, target, input))
       }

       fn read_input_batch(
           &self,
           agent: AgentId,
           targets: &[TargetKey],
           input: InputKey,
           out: &mut [f32],
       ) -> Result<(), KrisixError> {
           if out.len() < targets.len() {
               return Err(KrisixError::CapacityExceeded);
           }
           let state = self.lookup_agent(agent)?;
           for (dst, &target) in out[..targets.len()].iter_mut().zip(targets) {
               *dst = self.eval_axis_with_state(state, target, input);
           }
           Ok(())
       }
   }
   ```

2. **分页流式枚举候选目标（`WorldView::gather_candidates_into`）**：
   候选来自空间查询或实时过滤时，覆写 `gather_candidates_into(agent, action, cursor, out) -> Result<CandidatePage, KrisixError>`（从 `cursor = 0` 开始，返回严格递增的 `next: Some(next_cursor)`，以 `next: None` 结束），彻底消除临时 `Vec<TargetKey>`；`run_batch` 与 `explain_agent_scoring_into` 消费顺序完全一致。
3. **离线动作重排（`BrainBuilder::optimize_scope_action_order`）**：
   在 `builder.build()?` 之前调用 `builder.optimize_scope_action_order()`，按 `(channel 升序, weight 降序, 现任上限降序, priority 降序, ActionId 升序)` 重排各作用域动作，尽早建立高下界以在 `gather_candidates` 前整剪低权重动作，并按通道连续分组减少 `run_batch` 扫描。因顺序计入 `brain_hash`，该优化为显式可选。
4. **黑板槽位直连评分与转换**：
   使用 `InputSource::Slot { key }`（支持 `SlotValue::Bool` / `SlotValue::Score`）与 `TransitionTrigger::OnSlotCompare` 配合 `Kernel::{set_agent_slots, read_slot}`，直接以已提交槽位驱动考量轴和状态机跳转，无需绕道 `WorldView`。
5. **动态 AI LOD 与编组/目标配额**：
   - 通过 `Kernel::{set_agent_sleep, set_agent_cadence}`（`1 -> 4 -> 16`）与 `CrowdWorld::{set_group_cadence, set_group_sleep, set_units_sleep}` 在不销毁实体的前提下动态调节更新频次。
   - 通过 `SpawnOptions`（`spawn_agent_with_options`、`set_agent_group`）、8 模式 `QuotaKeying`（`Global`、`ByTargetSlot`、`ByTarget`、`ByGroup`、`ByGroupAndTarget`、`ByGroupAndSlot`、`ByVantageCell`、`ByGroupAndVantageCell`）以及每动作至多 2 个原子 `QuotaBindings`（例如同帧全有或全无抢占掩体格与敌方集火配额）直接表达复杂战术资源约束。
   - 通过 `SlotKey::Group`（`KernelConfig::max_groups`、`register_group` / `set_group_slots`，仅允许宿主写入以杜绝同帧队友脑裂）按编组一次性共享状态，并用 `CooldownGroupId` 绑定共享冷却技能组。
   - 用 `TargetKey::positioned(cell, entity)` 表达从指定格子作用于实体的动作。`ByTarget` 和 `ByGroupAndTarget` 与同一分区内直接指向该实体的目标共享配额，而 `ByVantageCell` 与 `ByGroupAndVantageCell` 按 `cell` 分区。换格会启动新执行，仍受提交锁和冷却限制。
   - 多 AP 回合制前瞻可将 `krisix-search::tree_search_with_tt_into`（调用方缓冲的 PV-safe 确定性置换表）与 `ActorAction<A>` / `seed_actor_actions_from_iaus_into` 及 `TacticalGraphField::reachable_from_into` / `FlowField::reachable_from_into` 组合使用。

---

## 8. 便携检查点（`KRISIXCP` / `KRISIXDL`）、跨架构中继与 Desync 排障

### 七大运行时 Wire v1 检查点编解码速查表

七个运行时统一使用 Wire v1 封装（信封 `version = 1`，各段 `schema_version = 1`），并收敛为两套对称模式：**直连快照型运行时**（`Kernel`、`TacticalGraphField`、`EqsPool`、`HtnPlanner`）经由快照槽位编解码；**Tile/Page-CoW 型运行时**（`ChunkedGridField`、`FlowField`、`CrowdWorld`）直接由 `&Runtime` 编码并通过两阶段 `prepare_*_wire_restore` + `publish_*_wire_restore`（或单运行时 `restore_*_wire`）恢复。

| 运行时（`SectionKind`） | 编码入参 | 零分配编解码（`#![no_std]`） | Owned 编码（`alloc`） | 恢复路径（联合屏障 / 单运行时快捷） |
| --- | --- | --- | --- | --- |
| `Kernel`（`CORE`） | `&KrisixSnapshot` | `snapshot_payload_len`, `encode_snapshot_payload` | `encode_snapshot_payload_owned`, `encode_core_checkpoint_owned` | `decode_snapshot_payload_into` -> `prepare_restore` + `publish_restore`（`restore`） |
| `ChunkedGridField`（`SPATIAL_GRID`） | `&ChunkedGridField` | `grid_checkpoint_len`, `encode_grid_checkpoint` | `encode_grid_checkpoint_owned` | `prepare_grid_wire_restore` + `publish_grid_wire_restore`（`restore_grid_wire`） |
| `TacticalGraphField`（`SPATIAL_GRAPH`） | `&GraphSnapshot` | `graph_checkpoint_len`, `encode_graph_checkpoint` | `encode_graph_checkpoint_owned` | `decode_graph_checkpoint_into` -> `prepare_restore` + `publish_restore`（`restore`） |
| `EqsPool`（`SPATIAL_EQS`） | `&EqsSnapshot` | `eqs_checkpoint_len`, `encode_eqs_checkpoint` | `encode_eqs_checkpoint_owned` | `decode_eqs_checkpoint_into` -> `prepare_restore` + `publish_restore`（`restore`） |
| `FlowField`（`SPATIAL_FLOW_FIELD`） | `&FlowField` | `flow_checkpoint_len`, `encode_flow_checkpoint` | `encode_flow_checkpoint_owned` | `prepare_flow_wire_restore` + `publish_flow_wire_restore`（`restore_flow_wire`） |
| `HtnPlanner`（`HTN_PLANNER` / `HTN_PLANNER_SET`） | `&HtnSnapshot`（`&[&HtnSnapshot]`） | `htn_checkpoint_len`, `encode_htn_checkpoint`（`encode_htn_planner_set`） | `encode_htn_checkpoint_owned`（`encode_htn_planner_set_owned`） | `decode_htn_checkpoint_into`（`decode_htn_planner_set_into`）-> `prepare_restore` + `publish_restore`（`restore`） |
| `CrowdWorld`（`CROWD_STATE`） | `&CrowdWorld` | `crowd_checkpoint_len`, `encode_crowd_checkpoint` | `encode_crowd_checkpoint_owned` | `prepare_crowd_wire_restore` + `publish_crowd_wire_restore`（`restore_crowd_wire`） |

> 资产段同样提供对应的 Owned 封装（`encode_brain_payload_owned`、`encode_grid_config_owned`、`encode_domain_payload_owned`、`encode_crowd_config_owned`）。高频本机回滚环仍应使用预分配 CoW 快照环，避免每帧字节序列化。

### 零拷贝信封打包（`SectionWriter::push_with`）

将所有影响后续决策的段标为 `SectionFlags::REQUIRED`，按 `SectionKind` 严格升序直接写入同一块预分配缓冲区（四方完整往返见 [ECS 示例](../sandbox/src/bin/ecs_integration.rs)）：

```rust
use krisix::wire::{KRISIXCP_MAGIC, SectionFlags, SectionKind, SectionWriter};
use krisix::wire_codec::{CORE_SCHEMA_VERSION, encode_snapshot_payload, snapshot_payload_len};
use krisix_spatial::wire_section::{
    SPATIAL_SCHEMA_VERSION, encode_grid_checkpoint, grid_checkpoint_len,
};

let total = SectionWriter::envelope_len(
    2,
    snapshot_payload_len(&core_snap)? + grid_checkpoint_len(&grid)?,
)?;
let mut wire_buf = vec![0u8; total];
let mut writer = SectionWriter::new(&mut wire_buf, KRISIXCP_MAGIC, 2)?;
writer.push_with(
    SectionKind::CORE,
    CORE_SCHEMA_VERSION,
    SectionFlags::REQUIRED,
    |out| encode_snapshot_payload(&core_snap, out),
)?;
writer.push_with(
    SectionKind::SPATIAL_GRID,
    SPATIAL_SCHEMA_VERSION,
    SectionFlags::REQUIRED,
    |out| encode_grid_checkpoint(&grid, out),
)?;
let cp_bytes = writer.finish()?;
```

加载时调用 `EnvelopeView::parse_with_support` 声明精确支持的 `(SectionKind, schema_version)`，校验 `cp_view.header().magic == KRISIXCP_MAGIC`，拒绝缺失的必需段，全部参与者 `prepare` 通过后统一发布并核对规范摘要。恢复 `KRISIXCP` 的对端需绑定相同的 `CompiledBrain` 哈希与一致的 `KernelConfig` 容量/强制工作边界，以保证恢复后超载行为完全等价。

### 多 HTN 规划器打包（`HTN_PLANNER_SET`）

按 `AgentId` 严格升序捕获规划器快照（重复或乱序会直接拒绝）：

```rust
use krisix_htn::wire_section::{
    HTN_SCHEMA_VERSION, decode_htn_planner_set_into, encode_htn_planner_set,
    htn_planner_set_len,
};

let refs = snapshots.each_ref();
let payload_len = htn_planner_set_len(&refs)?;
let written = encode_htn_planner_set(&refs, &mut scratch[..payload_len])?;
writer.push(SectionKind::HTN_PLANNER_SET, HTN_SCHEMA_VERSION,
            SectionFlags::REQUIRED, &scratch[..written])?;

// 接收端（仅在动态扩容前调用 `decode_htn_planner_set_count` 估长）：
let count = decode_htn_planner_set_into(payload, &mut slots.each_mut())?;
if count != planners.len() {
    return Err("unexpected planner count".into());
}
```

### Core 与网格增量检查点（`KRISIXDL`）

用 `capture_with_digest` 保留 Core 与 Grid 基线快照（Grid 基线须在增量编码完成前留在原页池，释放历史时调用 `grid.recycle(&mut base_grid)?`）：

```rust
use krisix::wire::KRISIXDL_MAGIC;
use krisix::wire_codec::{apply_core_delta_into, core_delta_len, encode_core_delta};
use krisix_spatial::wire_section::{
    encode_grid_delta, grid_delta_len, prepare_grid_delta_restore, publish_grid_delta_restore,
};

let size = SectionWriter::envelope_len(
    2,
    core_delta_len(&base_core, &target_core)? + grid_delta_len(&base_grid, &grid)?,
)?;
let mut writer = SectionWriter::new(&mut wire_buf[..size], KRISIXDL_MAGIC, 2)?;
writer.push_with(SectionKind::CORE, CORE_SCHEMA_VERSION, SectionFlags::REQUIRED,
                 |out| encode_core_delta(&base_core, &target_core, out))?;
writer.push_with(SectionKind::SPATIAL_GRID, SPATIAL_SCHEMA_VERSION, SectionFlags::REQUIRED,
                 |out| encode_grid_delta(&base_grid, &grid, out))?;
let delta_bytes = writer.finish()?;

// 接收端（使用独立目标槽位；若启用了 Graph/EQS/HTN/Flow/Crowd 则一并纳入完整段联合准备）：
apply_core_delta_into(&base_core, core_payload, &mut dst)?;
let pk = kernel.prepare_restore(&dst)?;
let pg = prepare_grid_delta_restore(&receiver_grid, grid_payload)?;
kernel.publish_restore(pk);
publish_grid_delta_restore(&mut receiver_grid, pg);
```

### 物理跨架构中继验证

[CI](../.github/workflows/ci.yml) 在 Linux `x86_64`、Windows `x86_64`、Wasmtime 32 位 `wasm32-wasip1 +simd128` 与 macOS `arm64` 间中继物理 Wire v1 资产包、检查点与增量包。本地复现 9 摘要中继测试（[parity.rs](../crates/krisix-oracle/tests/parity.rs)）：

```sh
KRISIX_RELAY_EMIT="$PWD/relay-packet" cargo test --locked -p krisix-oracle --test parity -- physical_cross_isa_relay_packet --nocapture
# 将整个 relay-packet 目录复制到目标机器/架构后执行：
KRISIX_RELAY_VERIFY="$PWD/relay-packet" cargo test --locked -p krisix-oracle --test parity -- physical_cross_isa_relay_packet --nocapture
```

### 决策解释与不同步（Desync）排障四步法

1. **区分仿真分叉与表现层差异**：每帧结束比对全部活跃运行时的 `canonical_digest()`；如需在不分配 `StageDigestBuffer` 的前提下单独核对已提交前过滤意图流（剥离宿主待处理队列与投递账本），调用 `kernel.intent_digest()`（或 `snap.intent_digest()`）。
2. **按需解释单代理评分**：排查「为什么 Agent X 选了动作 A 而非 B」时，在冻结 `WorldView` 与 `Tick` 上调用 `kernel.explain_agent_scoring`（`#![no_std]` 用 `explain_agent_scoring_into`，基于已提交状态执行 Stage 2 解释，零热路径开销），HTN 回溯则经 `planner.step_plan_traced` 挂接有界 `HtnTraceSink`：

   ```rust
   let explanation = kernel.explain_agent_scoring(agent_id, &world, tick)?;
   for row in &explanation.candidates {
       let axes = &explanation.considerations
           [row.consideration_start..row.consideration_start + row.consideration_len];
       log::debug!(
           "scope={:?} action={:?} target={:?} util={:.3} disposition={:?} axes={}",
           explanation.scope, row.action, row.target, row.final_utility.get(), row.disposition, axes.len()
       );
   }
   ```

3. **秒级锁定首个分叉管线阶段**：以 `record_stage_digests = true` 与 `StageDigestBuffer`（每帧 `StageDigestBuffer::STAGES_PER_TICK` 条目，确认 `!buf.is_truncated()`）重放问题窗口，对比 `StageId::FreezeValidate` .. `StageId::IntentPublication`；开启 `TraceSink` 并通过 `symbols.hydrate_trace(event)`（及 `hydrate_intent_event`）还原可读事件。同时核查两端是否均进入 `DeterministicFpGuard`、绑定了相同资产哈希，且候选目标排序完全一致。
4. **结构化比对完整检查点**：将增量物化为完整 `KRISIXCP` 后，传入 `decoded.symbols.as_deref()` 与 `decoded.diff_options()?`（自动绑定 Core/HTN/Crowd 独立符号溯源哈希与网格几何；如需 2.5D 流场坐标路径追加 `.with_flow_config(&flow_cfg)?`）调用 `diff_checkpoints` 或独立 CLI `krisix_diff`：

   ```rust
   use krisix_cook::diff::diff_checkpoints;

   let options = decoded.diff_options()?;
   let report = diff_checkpoints(left_cp, right_cp, &limits, decoded.symbols.as_deref(), options)?;
   print!("{report}");
   ```

   ```sh
   cargo run --manifest-path sandbox/Cargo.toml --bin krisix_diff -- left.krisixcp right.krisixcp --bundle bundle.krisixbn
   ```

---

## 9. 上线前核对清单（Pre-Flight Checklist）

- [ ] 主仿真线程及**每一个**调用 `Kernel`、`ChunkedGridField`、`FlowField`、`TacticalGraphField` 或 `CrowdWorld` 评分/步进接口的工作线程均已进入 `DeterministicFpGuard::enter()`。
- [ ] 所有来自 ECS 与网络的输入（`spawn_agent`、`despawn_agent`、`push_event`、`push_feedback`、`gather_candidates*`、`set_group_orders`）均按稳定键（`AgentId`、`TargetKey`、`CrowdUnitId`）排序，严禁依赖 `HashMap` 或 Archetype 遍历顺序。
- [ ] `MandatoryLimits` 满足五类最坏并发上界（含休眠 Agent），且宿主妥善处理 `MandatoryOverload` 不丢输入。
- [ ] 所有 CoW 快照池（`GridConfig::tile_pool_pages`、`FlowConfig::tile_pool_pages`、`CrowdWorldConfig`）为每个保留的回滚槽位预留余量，且退役 CoW 快照销毁前均调用 `recycle(&mut snap)?`。
- [ ] 前台写入前先发布上一帧空间/流场结果；所有当帧参与者（`Kernel`、经 `resolve_step_commit_outcome` 结算的 `HtnPlanner`、`CrowdWorld`）全部完成 `prepare_commit` 后再统一 `publish_commit`；`CrowdWorld::set_group_orders` 仅在帧 `F` 发布后调用。
- [ ] 销毁 Agent 时完整配对 `kernel.despawn_agent` / `despawn_agents`、`eqs.cancel_agent_queries` 与对应 `HtnPlanner` 的退役销毁。
- [ ] EQS 预留前均校验 `status_at_stamp(query_id, tick, source.source_stamp()) == Some(EqsStatus::Ready)`。
- [ ] 异步回调经 `CallbackEpochTable`（`register` / `on_restore` / `admit_into`）置于仿真摘要之外，且 `EffectDeliveryReconciler` 严格与仿真准入解耦（不可丢失写入校验 `overflowed_deferred == 0`）。
- [ ] 恢复检查点的对端绑定一致的编译资产哈希与 `KernelConfig` 容量/强制边界，并将所有影响决策的段标为 `SectionFlags::REQUIRED`。
- [ ] 发布构建剥离 `DEBUG_SYMBOLS`（`BundleExtras::with_symbols(false)`），离线预烘焙场景下运行时二进制不引入 `krisix-cook`。
