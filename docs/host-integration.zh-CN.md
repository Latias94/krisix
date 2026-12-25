# Krisix 宿主接入最佳实践指南

[English](host-integration.md) | [简体中文](host-integration.zh-CN.md)

本文档面向游戏引擎、联机服务器与回滚仿真（Rollback）宿主开发者，系统总结在生产环境中接入 `krisix`、`krisix-spatial`、`krisix-htn` 与 `krisix-cook` 的关键契约、典型坑位与推荐模式。

---

## 1. 职责边界与核心心智模型

Krisix 是纯 Rust 的**决策微内核（Decision Microkernel）**，而不是游戏引擎或 ECS 框架：

| 职责 | 归属方 | 说明 |
| --- | --- | --- |
| 世界状态、坐标、物理、动画、ECS 组件 | **宿主（Host）** | 在 `plan_tick` / `run_batch` 期间通过只读 `WorldView` 暴露给内核。 |
| 线程池、任务调度器、异步 I/O、Tokio | **宿主（Host）** | Krisix 自身不创建任何线程；由宿主将 `run_batch` 切片派发给工作线程。 |
| 回滚历史环形缓冲区（如 `reelback-core` 或自研环） | **宿主（Host）** | 宿主管理快照槽位，并驱动全参与者联合 `prepare_restore -> publish_restore`。 |
| 游戏副作用（伤害、特效、音效、RPC、生成实体） | **宿主（Host）** | 根据已提交的 `IntentEvent` / `IntentSlot` 与 `EffectDelivery` 策略驱动。 |
| Target-Paired IAUS 评分、通道/资源掩码、全局配额租约 | **`krisix`** | 7 阶段单提交确定性流水线与规范 BLAKE3 状态摘要。 |
| 2.5D 影响力场、CSR 战术图、分片 EQS 查询 | **`krisix-spatial`** | 独立深度-1 扩展；F+1 可见性；引用计数 Tile-CoW 快照。 |
| 有界全序 HTN 规划器 | **`krisix-htn`** | 独立深度-1 扩展；扁平撤销栈；F+1 可见性；拒收隔离。 |
| 离线构建、跨资产校验、`KRISIXBN v1` 烘焙、调试符号 | **`krisix-cook`** | 可选离线/工具层 crate；`serde` 能力仅隔离在此 crate。 |

### 稳定标识与瞬态索引

- **可跨帧/跨快照持久化保存**：`AgentId`、`PhaseSlot`、`ActionId`、`ChannelId`、`ScopeId`、`PoolId`、`TargetKey`、`ActivationId`、`ExecutionId`、`LeaseId`、`EffectId`、`EqsQueryId`。
- **每批次结束后必须丢弃**：`AgentIdx` 以及 `TickPlan` 内部工作索引仅为当帧物理槽位，严禁存入 ECS 组件、异步回调或存档。
- **始终成对比较 `(ActionId, TargetKey)`**：Krisix 将动作与具体目标作为一个整体处理迟滞（Hysteresis）、抢占与执行身份。

---

## 2. 浮点确定性（`DeterministicFpGuard`）与多线程范式

跨指令集逐比特一致（`Scalar4`、`Sse2`、`Avx2`、`Neon`、`Wasm128`）依赖两条铁律：

1. **所有参与仿真的线程都必须持有 `DeterministicFpGuard`。**
   任何调用 `Kernel::{plan_tick, run_batch, prepare_commit, publish_commit, tick_all, capture, restore}`、`ChunkedGridField::{step_slice, commit, capture, restore}` 或 `TacticalGraphField::step_slice` 的线程，都必须进入 `verim::fp_guard::DeterministicFpGuard` 作用域：

   ```rust
   use verim::fp_guard::DeterministicFpGuard;

   // 主仿真线程：
   let _fp_guard = DeterministicFpGuard::enter();
   ```

   如果使用 Rayon 等线程池并行执行 `run_batch`，在每个 worker 任务内都需进入 Guard：

   ```rust
   use krisix::prelude::*;

   // 启动阶段为每个 worker 预分配可复用 BatchOutput（热路径零分配）：
   // let mut batches: Vec<BatchOutput> = (0..num_workers)
   //     .map(|_| kernel.alloc_batch_output(trace_enabled))
   //     .collect();
   let plan = kernel.plan_tick(&world, tick, optional_budget, &mut trace, digests.as_mut())?;
   let num_workers = batches.len();

   // 在 parallel_for_each / rayon::scope 内：
   // batches.par_iter_mut().enumerate().try_for_each(|(worker_idx, batch)| {
   //     let _fp = DeterministicFpGuard::enter();
   //     let range = plan.worker_range(worker_idx, num_workers);
   //     kernel.run_batch(&plan, range, &world, SimdMode::Auto, ScoringMode::Pruned, batch)
   // })?;
   ```

2. **工作线程数无关与归并顺序无关。**
   - `plan.worker_range(worker_idx, num_workers)` 会将 `0..plan.work_count()` 切分为连续、无重叠且完整覆盖的区间。
   - `Kernel::prepare_commit(&plan, &batches)` 会严格校验每个 `BatchOutput` 绑定于当前 `plan`、已完整执行，且所有切片并集精确覆盖 `0..plan.work_count()`（无空洞、无重复、无视传入顺序）。
   - A 机器用 1 线程、B 机器用 8 线程运行同一帧，提交结果与 BLAKE3 摘要完全逐比特一致。

---

## 3. 资产管线（`KRISIXBN v1`）、跨资产校验与符号剥离

使用 `krisix-cook` 离线构建 Brain 与 HTN Domain，经由 `cook_bundle` 完成跨资产校验后打包为冻结的 `KRISIXBN v1` 二进制，并在运行时通过 `decode_bundle` 一次解码：

```rust
use krisix::prelude::*;
use krisix_cook::prelude::*;
use krisix_htn::prelude::*;
use krisix_spatial::prelude::*;

// 离线烘焙（构建脚本、CLI 工具或编辑器）：
let cooked = cook_bundle(
    &built_brain,
    BundleExtras::new()
        .with_spatial_grid(&grid_cfg)
        .with_htn_domain(&built_htn)
        // 发布版剥离调试符号（false）以最小化包体：
        .with_symbols(cfg!(debug_assertions)),
)?;

// 运行时单次解码：
let decoded = decode_bundle(
    &cooked.0,
    &WireLimits::default(),
    FieldLayoutSkew(0), // 本地缓存行偏移旋钮（不进入逻辑摘要）
    tile_pool_pages,    // 本地快照池容量（不进入逻辑摘要）
)?;
```

### 资产实践要点

- **跨资产 HTN 校验**：`cook_bundle` 会自动校验每个 HTN 原子任务的 `ActionId` 必须存在于 `BuiltBrain` 中，且 `targeted` 动作必须提供合法的 `TargetKey` 或 `FactKind::Target` 事实槽位，避免运行时才暴露配置错配。
- **零 `krisix-cook` 运行时部署**：仅加载预烘焙资产的正式客户端/服务端完全无需引入 `krisix-cook`，直接用 `krisix::wire_codec::decode_brain_envelope_owned`（`alloc`）或在 `#![no_std]` 下使用 `EnvelopeView::parse` 配合借用解码即可。
- **调试符号水合（Hydration）**：开发与测试构建保留 `DEBUG_SYMBOLS`，配合 `DebugSymbolTable::{hydrate_trace, hydrate_intent_slot, hydrate_intent_event}` 可将纯数值 ID 还原为可读的动作/状态/输入名，便于日志排障与不同步对比。

---

## 4. 容量估算与零分配初始化（`#![no_std]` 与 `alloc`）

三个运行时 crate（`krisix`、`krisix-spatial`、`krisix-htn`）在初始化预留完成后，**所有热路径（tick、查询、快照捕获与恢复）均保证 0 次堆分配**。

### `KernelConfig` 与 ADR-0004 `MandatoryLimits` 公式

推荐先通过 `KernelConfig::for_brain(&brain, max_agents, max_leases)` 生成基础配置，再按 ADR-0004 的五类强制工作最坏并发上界配置 `MandatoryLimits`（注意需包含休眠中的 Agent）：

```text
MandatoryCapacity >=
    max_feedback
  + max_events_and_invalidations
  + max_due_deadlines
  + max_expiring_leases
  + max_extension_mandatory
```

- 强制工作永远在消耗可选步频预算（`optional_budget`）**之前**全部准入。
- 一旦突发超限，`plan_tick` 会原子返回 `Err(KrisixError::MandatoryOverload)`，同时完整保留原有状态与所有待处理反馈/事件，绝不静默丢消息。
- 可在调用 `plan_tick` 前通过 `pending_feedback_len()`、`pending_events_len()`、`pending_invalidations_len()`、`pending_external_proposals_len()` 监控队列水位。

### `GridConfig::tile_pool_pages` 容量规划

先调用 `cfg.min_tile_pool_pages()?` 获取前后台双缓冲的最低页数，再为快照环预留 Tile-CoW 增量余量：

```text
tile_pool_pages >= cfg.min_tile_pool_pages()?
                 + (max_dirty_tiles_per_tick * rollback_ring_slots)
```

未被修改的“冷块”会在多个快照间通过引用计数零拷贝共享；仅当快照捕获后某块发生写入时，才会按需分配新的写时复制页，直到旧快照槽位被回收。

### `#![no_std]` 外部切片模式 vs. `alloc` 托管模式

- **启用 `features = ["alloc"]`**：直接使用 `Kernel::new_owned`、`kernel.alloc_snapshot()`、`kernel.alloc_batch_output(...)`、`ChunkedGridField::new_owned`、`grid.alloc_snapshot()`、`HtnPlanner::new_owned`、`HtnSnapshot::new_owned`。
- **纯 `#![no_std]`（`default = []`）**：通过 `KernelRequirements::compute`、`GridConfig::requirements`、`HtnRequirements::compute` 计算精确元素数量，从静态内存池切出借用切片传入 `new_in` / `from_buffers`。

---

## 5. 标准单帧生命周期与联合提交屏障（Core + Spatial + HTN）

同时集成 `krisix`、`krisix-spatial` 与 `krisix-htn` 时，请严格按以下 8 步组织每一帧：

1. **投影已提交的空间场结果（`Revision(F)`）**：
   读取上一帧已提交的网格/图场数据（`grid.sample(...)`、`graph.sample(...)`），投影到宿主的只读世界视图及 HTN 事实（`planner.set_fact(...)`）。本帧新开始的重型分片结果最早在 `F+1` 帧可见。
2. **提交本帧外部输入与提案**：
   - 提交执行反馈（`push_feedback`）、事件（`push_event`）与失效信号（`push_invalidation`）。
   - 将就绪的 EQS 预留（`propose_reservation_from_eqs`）与 HTN 当前步提案（`planner.propose_current_step`）推入 `kernel.push_external_proposal(...)`。
3. **（可选）分片前热快照兜底**：
   空间扩散与 HTN 分片搜索（`step_slice` / `step_plan`）会在第 `F` 帧期间更新各自的暂存工作区。如果宿主希望在单帧内某个 `prepare_commit` 失败时直接回退本帧全部分片暂存状态（而不回滚整格历史环），可在第 4 步前先捕获一组热快照，失败时统一 `restore`。
4. **推进有界扩展分片**：
   执行 `grid.step_slice(tick, cell_budget, SimdMode::Auto)?`、`graph.step_slice(...)`、`eqs.step_slice(...)`、`htn.step_plan(tick, expansion_budget)`。
   若扩展返回 `ExtensionMandatoryItem`（例如 EQS 或 HTN 超时强制项），立即转交给 `kernel.push_extension_mandatory(item)?`，确保即使 `optional_budget == 0` 也能唤醒对应 Agent。
5. **规划并并行评估 Core 批次**：
   执行 `kernel.plan_tick(...)` -> 多线程 `kernel.run_batch(...)`（每线程持 `DeterministicFpGuard`）-> `let prepared_k = kernel.prepare_commit(&plan, &batches)?;`。
6. **在发布 Core 之前检查 `prepared_verdict`**：
   对每个提交了外部提案的 HTN Agent，在 `publish_commit` **之前**读取仲裁结果：

   ```rust
   let verdict = kernel.prepared_verdict(&prepared_k, agent, channel)?;
   let outcome = match (verdict, planner.current_step()) {
       (Some(v), Some(step)) if v.accepted && v.action == step.action && v.target == step.target => {
           StepCommitOutcome::AcceptedInFlight
       }
       (Some(_), Some(_)) => StepCommitOutcome::Rejected,
       _ => StepCommitOutcome::None,
   };
   // （若宿主本帧反馈已完成在途步骤，则传入 StepCommitOutcome::StepCompleted）
   let prepared_h = planner.prepare_commit(tick, outcome)?;
   let prepared_g = grid.prepare_commit(tick)?;
   ```

7. **全员联合原子发布（All-or-Nothing）**：
   只有当**所有**参与者的 `prepare_commit` 全部返回 `Ok` 时，才统一调用不可失败的 `publish_commit`：

   ```rust
   let report = kernel.publish_commit(prepared_k, &batches, &mut trace, digests.as_mut());
   planner.publish_commit(prepared_h);
   grid.publish_commit(prepared_g);
   ```

   只要任意一方 `prepare_commit` 返回 `Err`，直接丢弃其他 `Prepared*` 凭证即可——所有已提交状态保持原样，且在 `plan_tick` 冻结之后异步推入的新输入也会自动保留到下一帧，不会被误清空。
8. **消费已提交意图驱动游戏逻辑**：
   遍历 `kernel.committed_events()` 与 `kernel.committed_slots()` 更新移动、战斗、动画与特效系统。

---

## 6. 回滚环（`reelback-core`）、分支纪元与 `EffectDelivery` 对账

### 预分配历史环与 Tile-CoW 回收铁律

启动时一次性分配长度为 `R` 的快照环（`kernel.alloc_snapshot()?`、`grid.alloc_snapshot()?`、`HtnSnapshot::new_owned(...)`）。

> **`ChunkedGridField` 必读**：在复用某个旧环形槽位重新 `capture` 之前，**必须**先调用 `grid.try_recycle(&mut ring[slot].grid)?`（或 `grid.recycle(...)`）释放旧快照持有的瓦片引用计数。忘记回收会导致 Tile-CoW 池页只增不减，最终触发 `SpatialError::CapacityExceeded`。

### 联合恢复屏障

回滚到历史帧 `T` 时：

```rust
// 1. 先校验并准备所有参与者（不修改任何已提交状态）：
let pk = kernel.prepare_restore(&slot.core)?;
let pg = grid.prepare_restore(&slot.grid)?;
let ph = planner.prepare_restore(&slot.htn)?;

// 2. 全部就绪后一次性发布：
kernel.publish_restore(&slot.core, pk);
grid.publish_restore(&slot.grid, pg);
planner.publish_restore(&slot.htn, ph);

// 3. 递增宿主自持的回滚分支纪元（不进入仿真摘要）：
host_branch_epoch = host_branch_epoch.wrapping_add(1);
```

### 存活回调重绑与废弃回调淘汰

由于 `HostBranchEpoch` 位于宿主侧且不污染仿真哈希，宿主按两条规则处理异步游戏回调：

1. 启动每个动画/技能/计时器回调时，记录 `(FeedbackKey, host_branch_epoch)`。
2. 回滚后或回调触发时，查询 `kernel.active_execution(key.agent, key.channel)`：
   - 若对应执行仍存活且 `(activation, execution)` 完全一致：将其重绑到新 `host_branch_epoch`，完成时正常提交一次 `ActionFeedback`。
   - 若已不存在或已被新 `ExecutionId` 替换：直接丢弃该废弃回调，严禁向内核投递过期反馈。

### 三种 `EffectDelivery` 策略处理规范

每条 `IntentEvent::Enter { key, action, target, delivery, effect_id }` 均明确携带交付语义：

| `EffectDelivery` | 宿主推荐处理方式 | 典型场景 |
| --- | --- | --- |
| `Continuous` | 每帧直接与 `kernel.committed_slots()` 对账，无需额外去重账本。 | 移动朝向、瞄准姿态、循环动画状态、举盾开关。 |
| `DeduplicatedEdge` | 维护有界 `EffectId` 账本（`effect_id -> executed_tick`）：仅当账本中不存在该 `EffectId` 时触发一次副作用，待帧号低于结算线后裁剪旧条目。 | 枪口火光、受击音效、一次性抛射物特效、提示弹窗。 |
| `DeferredUntilSettlement` | 按 `(tick, effect_id)` 暂存队列，仅当该帧确认不再回滚（`tick <= settled_tick`）后才真正执行。 | 权威经济结算、成就写入、埋点统计、外部 RPC 调用。 |

---

## 7. ECS / Bevy 单组件接入参考蓝图

Krisix 刻意不将 `bevy_ecs` 引入发布 crate，以便无缝服务于自研引擎、Godot GDExtension、C++/Rust 混合宿主以及 Bevy。在 Bevy 中只需极薄的单组件适配器：

```rust
// 在你的游戏 crate 中（同时依赖 `bevy` 与 `krisix`）：
use bevy::prelude::*;
use krisix::prelude::*;

#[derive(Component, Clone, Copy)]
pub struct KrisixAgent {
    pub id: AgentId,
    pub phase: PhaseSlot,
}

#[derive(Resource)]
pub struct AiRuntime {
    // 持有 `CompiledBrain` 与 `Kernel`、可复用 `BatchOutput` 以及快照环。
    pub tick: u64,
    pub trace_enabled: bool,
}

// 推荐的 FixedUpdate 系统执行顺序：
// 1. `sync_krisix_spawn_despawn`：按确定性的 `AgentId` 排序同步增删 Agent（严禁依赖 HashMap 或 Archetype 遍历顺序）。
// 2. `snapshot_world_into_read_view`：将位置、血量、候选目标与已提交空间场投影为只读 `WorldView`。
// 3. `step_krisix_kernel`：进入 `DeterministicFpGuard`，推进扩展分片并执行 `plan_tick -> run_batch -> prepare_commit -> publish_commit`。
// 4. `apply_krisix_intents`：消费 `committed_events()` 与 `committed_slots()` 驱动移动、战斗与动画组件。
```

> **提示**：在调用 `spawn_agent`、`despawn_agent`、`push_event`、`push_feedback` 或构造 `CandidateBatch` 前，请务必按 `AgentId` / `TargetKey` 排序，避免 ECS Archetype 物理遍历顺序泄漏到确定性输入中。

---

## 8. 跨平台检查点（`KRISIXCP v1`）与不同步（Desync）定位

### 使用 `SectionWriter::push_with` 零拷贝打包检查点

无需构造中间 `Vec<u8>`，可直接通过 `SectionWriter::push_with` 将 `CORE` 与各扩展段写入同一块预分配缓冲区：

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

### 跨机不同步（Desync）快速定位流程

1. 每帧结束比对 `kernel.canonical_digest()`（以及 `grid.canonical_digest()`、`planner.canonical_digest()`）。
2. 一旦发现某帧分叉，在问题窗口内传入 `StageDigestBuffer`（每帧容量 `StageDigestBuffer::STAGES_PER_TICK`，通过 `!buf.is_truncated()` 确认无截断）重放：
   - 对比 7 个阶段的逐阶段哈希（`StageId::FreezeValidate` .. `StageId::PublishIntents`），秒级锁定**首个分叉阶段**。
   - 打开 `TraceSink`（`TraceOff == TraceOn` 保证打开追踪不改变任何决策轨迹），配合 `DebugSymbolTable` 水合追踪日志，定位到具体 Agent、动作与输入值。
   - 核查两端是否均进入了 `DeterministicFpGuard`、绑定了相同的 `CompiledBrain` 哈希，且 `WorldView::gather_candidates` 顺序完全一致。

### v0.1.0 Wire v1 已知边界说明

- **单检查点单 `HTN_PLANNER` 段**：`KRISIXCP v1` 要求信封内每个 `SectionKind` 唯一，因此 `v0.1.0` 中 `SectionKind::HTN_PLANNER` 携带单个 `HtnPlanner` 状态。多 Agent HTN 项目可在宿主清单中分别封装各 Agent 的规划器检查点，或在 `v0.2` 升级多规划器容器段。
- **对端 `KernelConfig` 一致性**：从 `KRISIXCP v1` 恢复的对端需绑定相同的 `CompiledBrain` 哈希与一致的 `KernelConfig`（尤其是 `MandatoryLimits` 容量边界），以确保恢复后的超载与容量行为完全等价。

---

## 9. 上线前核对清单（Pre-Flight Checklist）

- [ ] 主仿真线程及**每一个**调用 `run_batch` / `step_slice` 的工作线程均进入了 `DeterministicFpGuard::enter()`。
- [ ] 所有来自 ECS/网络的输入（`spawn_agent`、`push_event`、`push_feedback`、`gather_candidates`）均按稳定键（`AgentId` / `TargetKey`）排序。
- [ ] `MandatoryLimits` 满足 ADR-0004 五类最坏并发上界（含休眠 Agent）。
- [ ] `GridConfig::tile_pool_pages` 在 `min_tile_pool_pages()` 基础上预留了快照余量，且回滚环覆写旧槽前均调用了 `grid.try_recycle`。
- [ ] HTN / EQS 联合提交前通过 `kernel.prepared_verdict` 取得仲裁结论，全员 `prepare_commit` 成功后才统一 `publish_commit`。
- [ ] 回滚恢复遵循全员 `prepare_restore -> publish_restore`，递增 `HostBranchEpoch` 并正确处理存活重绑与废弃丢弃。
- [ ] `DeduplicatedEdge` 经 `EffectId` 账本去重，`DeferredUntilSettlement` 等到 `tick <= settled_tick` 后执行。
- [ ] 发布版资产剥离了 `DEBUG_SYMBOLS`（`with_symbols(false)`），开发与 CI 保留符号用于追踪水合。
- [ ] CI 对每个目标平台实际运行了单元测试与跨指令集摘要校验。
