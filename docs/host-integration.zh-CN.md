# Krisix 宿主接入最佳实践指南

[English](host-integration.md) | [简体中文](host-integration.zh-CN.md)

本文档面向游戏引擎、联机服务器与回滚仿真（Rollback）宿主开发者，系统总结在生产环境中接入 `krisix`、`krisix-spatial`、`krisix-htn`、`krisix-crowd` 与 `krisix-cook` 的关键契约、典型坑位与推荐模式。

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
| 2.5D 影响力场、分片 2.5D `FlowField`、CSR 战术图、分片 EQS 查询 | **`krisix-spatial`** | 独立深度-1 扩展；F+1 可见性；引用计数 Tile-CoW 快照（`capture` / `capture_with_digest`）。 |
| 有界全序 HTN 规划器 | **`krisix-htn`** | 独立深度-1 扩展；扁平撤销栈；F+1 可见性；拒收隔离。 |
| 1 万–5 万级全宽跨单位 SIMD 人群与 F+1 团级军令 | **`krisix-crowd`** | 独立深度-1 扩展；分离存活/休眠位图 + 256 单位 CoW 页（伤亡零页复制）。 |
| 离线构建、编译器级多诊断与 Lint、`CookedBundle`、调试符号与检查点 Diff | **`krisix-cook`** | 可选离线/工具层 crate；`serde` 能力仅隔离在此 crate。 |

### 稳定标识与瞬态索引

- **可跨帧/跨快照持久化保存**：`AgentId`、`GroupId`、`PhaseSlot`、`ActionId`、`ChannelId`、`ScopeId`、`PoolId`、`SlotKey`、`TargetKey`、`ActivationId`、`ExecutionId`、`lease_id: u64`、`EffectId`、`EqsQueryId`。
- **每批次结束后必须丢弃**：`AgentIdx` 以及 `TickPlan` 内部工作索引仅为当帧物理槽位，严禁存入 ECS 组件、异步回调或存档。
- **始终成对比较 `(ActionId, TargetKey)`**：Krisix 将动作与具体目标作为一个整体处理迟滞（Hysteresis）、抢占与执行身份。

---

## 2. 浮点确定性（`DeterministicFpGuard`）与多线程范式

跨指令集逐比特一致（`Scalar4`、`Sse2`、`Avx2`、`Neon`、`Wasm128`）依赖两条铁律：

1. **所有参与仿真的线程都必须持有 `DeterministicFpGuard`。**
   任何调用 `Kernel::{plan_tick, run_batch, prepare_commit, publish_commit, tick_all, capture, capture_with_digest, restore, explain_agent_scoring_into, explain_agent_scoring}`、`ChunkedGridField::{step_slice, commit, capture, restore}` 或 `TacticalGraphField::step_slice` 的线程，都必须进入 `verim::fp_guard::DeterministicFpGuard` 作用域：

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
   let plan = kernel.plan_tick(&world, tick, optional_budget, digests.is_some())?;
   let num_workers = batches.len();

   // 在 parallel_for_each / rayon::scope 内：
   // batches.par_iter_mut().enumerate().try_for_each(|(worker_idx, batch)| {
   //     let _fp = DeterministicFpGuard::enter();
   //     batch.clear(trace_enabled);
   //     let range = plan.worker_range(worker_idx, num_workers);
   //     kernel.run_batch(&plan, range, &world, SimdMode::Auto, ScoringMode::Pruned, batch)
   // })?;
   ```

2. **工作线程数无关与归并顺序无关。**
   - `plan.worker_range(worker_idx, num_workers)` 会将 `0..plan.work_count` 切分为连续、无重叠且完整覆盖的区间。
   - `Kernel::prepare_commit(&plan, &batches)` 会严格校验每个 `BatchOutput` 绑定于当前 `plan`、已完整执行，且所有切片并集精确覆盖 `0..plan.work_count`（无空洞、无重复、无视传入顺序）。
   - A 机器用 1 线程、B 机器用 8 线程运行同一帧，提交结果与 BLAKE3 摘要完全逐比特一致。

`ScoringMode::Pruned` 要求每个符合条件的动作与目标组合都能通过 `WorldView::read_input` 取得有效输入。剪枝可能跳过部分读取及其错误。请在评分前校验输入，或在测试中用 `ScoringMode::Exhaustive` 覆盖所有评分轴。输入有效时，两种模式选出的胜者一致。

### 高吞吐 `WorldView` 批量读与离线动作重排

在大规模群体场景（如 RTS / MMO 万人级单位）中，可通过三项可选且零破坏的优化大幅降低宿主回调开销，同时严格维持跨指令集逐位一致：

1. **覆写 `WorldView::read_input_batch` 与 `WorldView::spatial_probe_batch`。**
   - `read_input_batch(&self, agent, targets, input, out: &mut [f32]) -> Result<(), KrisixError>` 可将按 `AgentId` 查 ECS/黑表的开销摊销到每个 SIMD chunk 仅一次（4-lane 后端为 4 个目标，AVX2 为 8 个目标），并允许无早退 `?` 分支的直线循环被 LLVM 自动向量化。两个批量接口在 `out.len() < targets.len()` 时均须返回 `Err(KrisixError::CapacityExceeded)`。返回后内核会在 SIMD 寄存器内一次性完成 `[0.0, 1.0]` 有穷校验（拒绝 NaN、±Inf 与负次正规数）及 `-0.0`/次正规数归零。
   - **确定性契约**：每个写入的 `out[i]` 必须与 `Self::read_input(agent, targets[i], input)` 逐位一致，不得依赖 `targets.len()`（不同 SIMD 后端宽度不同），且严禁使用硬件 FMA 或非 IEEE 近似指令。
   - 仅当整 chunk 全部存活时才会调用 `spatial_probe_batch(&self, kind, agent, targets, out) -> Result<(), KrisixError>`；一旦前序维度已剪掉部分目标，内核会自动退回单点 `spatial_probe`，确保已淘汰目标绝不触发昂贵的射线或空间探针。
2. **构建前调用 `BrainBuilder::optimize_scope_action_order()`。**
   - 接收 `&mut self`（在消耗性 `.build()?` 之前作为语句调用），将每个作用域内的动作按 `(channel 升序, weight 降序, 现任上限降序, priority 降序, ActionId 升序)` 重排：高权重动作先建立高下界使低权重动作在 `gather_candidates` 之前零轴整跳过，且按通道连续分组消除 `run_batch` 跨通道重复扫描。由于 `scope_actions` 顺序计入 `brain_hash`，该优化为显式可选，不调用时完全保留原始哈希。
3. **按需覆写 `WorldView::gather_candidates_into` 实现零拷贝分页流式枚举。**
   - 当候选目标来自空间查询、实时 ECS 过滤或程序化生成而非预先切片时，实现 `gather_candidates_into(&self, agent: AgentId, action: ActionId, cursor: u32, out: &mut [TargetKey]) -> Result<CandidatePage, KrisixError>` 即可避免临时 `Vec` 分配：从 `cursor = 0` 开始，返回 `CandidatePage { written, next: Some(next_cursor) }`（`next_cursor` 严格递增，`next: None` 结束）。`run_batch` 与 `Kernel::explain_agent_scoring_into` 遵循完全一致的确定性消费顺序。

```rust
impl WorldView for FastWorld {
    fn read_input(
        &self,
        agent: AgentId,
        target: TargetKey,
        input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        let raw = self.eval_axis(agent, target, input);
        NormalizedScore::try_new(raw)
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
        let agent_state = self.lookup_agent(agent)?;
        for (dst, &target) in out[..targets.len()].iter_mut().zip(targets.iter()) {
            *dst = self.eval_axis_with_state(agent_state, target, input);
        }
        Ok(())
    }
}

// 离线烘焙阶段（在 `.build()` 前调用）：
builder.optimize_scope_action_order();
let built = builder.build()?;
```

---

## 3. 资产管线（Wire v1 `KRISIXBN`）、声明式编排与热重载

使用 `krisix-cook` 离线构建 Brain、HTN Domain 与 Crowd Config——既支持命令式 Builder，也支持开启可选 `serde` 特性后通过声明式 `authoring::BundleDocument::compile()` 编译——经由 `cook_bundle` 完成跨资产校验后打包为 Wire v1 `KRISIXBN` 二进制（信封版本 1，各段 `schema_version = 1`），并在运行时通过 `decode_bundle` 一次解码：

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

// 运行时单次解码（使用 `WireLimits::DEFAULT` 或宿主自定义上限如 16 MiB）：
let decoded = decode_bundle(
    cooked.as_bytes(),
    &WireLimits::DEFAULT,
    DecodeOptions::new().with_spatial(FieldLayoutSkew(0), tile_pool_pages),
)?;
```

### 资产实践要点

- **声明式 `serde` 编排（`krisix-cook` 的 `serde` 特性）**：将 JSON/RON/TOML 反序列化为 `authoring::BundleDocument` 并调用 `doc.compile()`，复用完全一致的构建器、`diagnose_bundle` 与 `cook_bundle` 流水线。全部引用均按名称解析（支持作用域与子任务前向引用），数值 ID 完全由编译器自动分配，同时 4 个运行时 crate 保持零 `serde` 依赖。
- **跨资产 HTN 校验**：`cook_bundle` 和 `decode_bundle` 都会校验每个 HTN 原子任务的 `ActionId` 必须存在于 `BuiltBrain` 中，且 `targeted` 动作必须提供合法的 `TargetKey` 或 `FactKind::Target` 事实槽位。对于按目标槽位分区的配额池（`QuotaKeying::ByTargetSlot` / `ByGroupAndSlot`），动态目标事实的默认值和所有 `Set` 写入只能是 `TargetKey::Slot(_)` 或 `TargetKey::None`；宿主应在规划前填入槽位，目标为空时 `propose_current_step` 会拒绝提案。
- **在线参数热重载**：先调用 `classify_brain_compatibility`（或资产包级 `classify_bundle_compatibility`）判定变更级别（`Unchanged`、`SymbolsOnly`、`ParametersOnly`、`RebuildRequired`）。当结果为 `ParametersOnly`（如调整响应曲线、权重、迟滞、冷却、优先级或配额容量）时，可在帧间调用 `kernel.try_hot_reload_brain(Arc::new(new_brain))?`；当前槽位值完整保留，若在线执行、配额容量或存量租约超出收缩后的 `quota_lease_ticks` 上界，则会返回 `KrisixError::InvalidBrain` 且保证原状态零变化：

  ```rust
  match classify_brain_compatibility(kernel.brain(), &new_brain) {
      AssetCompatibility::Unchanged | AssetCompatibility::SymbolsOnly => {
          // 无需改动内核；按需替换宿主侧 DebugSymbolTable 即可。
      }
      AssetCompatibility::ParametersOnly => {
          kernel.try_hot_reload_brain(Arc::new(new_brain))?;
      }
      AssetCompatibility::RebuildRequired => {
          // 在干净边界按新 CompiledBrain 重建 Kernel。
      }
  }
  ```
- **资产解码**需要为 `krisix::wire_codec::decode_brain_*_owned` 和 `krisix_cook::decode_bundle(bytes, limits, options)` 启用 `alloc`。仅加载 Core 资产时可直接调用 `decode_brain_envelope_owned`，无需依赖烘焙器。上例需为 `krisix-cook` 启用 `alloc`、`spatial` 和 `htn`。`DecodeOptions` 指定本地布局偏移和页池容量，两者均不进入摘要。编译态运行时资产（`CompiledBrain`、`CompiledDomain`、`CompiledCrowdConfig`）均以 `Arc<[T]>` 持有不可变表，且 `DecodedBundle.symbols` 包装为 `Option<Arc<DebugSymbolTable>>`，因此 `DecodedBundle::clone()` 全字段均为 `O(1)` 零拷贝（向 `diff_checkpoints` 传入 `decoded.symbols.as_deref()`）；进程内构建完成后可直接经由 `BuiltHtnDomain::into_domain()` / `BuiltCrowdConfig::into_config()` 移交所有权给 `Arc::new(...)` 与 `new_shared`。
- **检查点零分配加载**可在 `#![no_std]` 下使用调用方提供的缓冲区。`EnvelopeView::parse_with_limits` 支持必需的 Core schema 1（`CORE_SCHEMA_VERSION`）。若还有必需的扩展段，用 `EnvelopeView::parse_with_support` 明确声明宿主支持的段类型和 Wire v1 版本。各段解码见第 8 节。
- **调试符号水合（14 张符号表）**：开发与测试构建保留 `DEBUG_SYMBOLS`，配合 `DebugSymbolTable::{hydrate_trace, hydrate_intent_slot, hydrate_intent_event}` 可将纯数值 ID 还原为可读名称，便于日志排障、可视化叠加与不同步对比。

---

## 4. 容量估算与零分配初始化（`#![no_std]` 与 `alloc`）

四个运行时 crate（`krisix`、`krisix-spatial`、`krisix-htn`、`krisix-crowd`）在初始化预留完成后，**所有热路径（tick、查询、快照捕获与恢复）均保证 0 次堆分配**。全部 `'static` 所有权运行时、编译资产、快照与批处理输出均实现 `Send + Sync + 'static`，可直接存入多线程 ECS `Resource`。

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
- 各队列的推入操作和 `plan_tick` 都可能返回 `KrisixError::MandatoryOverload`。宿主应保留被拒的输入，准入失败会保留此前已入队的输入。
- 可在调用 `plan_tick` 前通过 `pending_feedback_len()`、`pending_events_len()`、`pending_invalidations_len()`、`pending_extension_mandatory_len()` 与 `pending_external_proposals_len()` 监控全部五类队列水位。
- 需在不销毁 Agent 的前提下动态调整 AI LOD / 关注度频率时，可搭配 `Kernel::set_agent_sleep(id, sleeping)` 与 `Kernel::set_agent_cadence(id, period)`（以及 `agent_cadence_period(id)`）实时调节步频周期（`1 -> 4 -> 16`），完整保留当前执行、冷却、槽位与租约状态。
- 需表达实体级或小队级配额（如同一敌人最多被 2 人围攻、每小队最多 1 人侧翼包抄、单掩体独占）时，使用 `SpawnOptions`（`spawn_agent_with_options` / `set_agent_group`）分配 `GroupId`，并为配额池选择 6 模式 `QuotaKeying`（`Global`、`ByTargetSlot`、`ByTarget`、`ByGroup`、`ByGroupAndTarget`、`ByGroupAndSlot`）。
- 使用 `InputSource::Slot { key }`（支持读取 `SlotValue::Bool` 或 `SlotValue::Score` 槽位）与 `TransitionTrigger::OnSlotCompare`，即可直接由已提交 Agent 槽位（`Kernel::set_agent_slots` / `read_slot`）驱动考量轴评分与作用域转换，无需绕道 `WorldView`。

### `GridConfig::tile_pool_pages` 容量规划

`cfg.min_tile_pool_pages()?` 覆盖一组活动前后缓冲区。若相邻快照之间两个缓冲区的所有瓦片都可能改写，每个保留的快照都要额外预留一组。沙箱每个缓冲区有 16 块瓦片，快照环有 8 个槽位，共预留 `32 * (8 + 1) = 288` 页。未改写的瓦片继续共享页面。

```rust
cfg.tile_pool_pages = cfg.min_tile_pool_pages()? * (rollback_ring_slots + 1);
```

### `#![no_std]` 外部切片模式 vs. `alloc` 托管模式

- **启用 `features = ["alloc"]`**：直接使用 `Kernel::new_owned` / `Kernel::new_shared(Arc<CompiledBrain<'static>>, ...)`（支持 `'static` ECS `Resource` 零 `Box::leak` 所有权）、`kernel.alloc_snapshot()`、`kernel.alloc_batch_output(...)`、`ChunkedGridField::new_owned`、`FlowField::new_owned`、`grid.alloc_snapshot()`、`HtnPlanner::new_owned` / `HtnPlanner::new_shared(Arc<CompiledDomain<'static>>, ...)`、`HtnSnapshot::new_owned`，以及 `CrowdWorld::new_owned` / `CrowdWorld::new_shared(Arc<CompiledCrowdConfig<'static>>, ...)`。开启 `alloc` 时，全部 7 个运行时的借用实例（`from_buffers`）也同样支持不可失败的 `alloc_snapshot()`。
- **调用方提供缓冲区**时可使用空默认特性。用 `KernelRequirements::compute(&brain, kernel_cfg)?`、`grid_cfg.requirements()?`、`krisix_htn::planner::PlannerRequirements::compute(&domain, limits)?`（含 `working_monitors`/`staged_monitors`/`active_monitors` 所需的 `monitor_slots`）以及 `CrowdWorldConfig::{scratch_len, cadence_capacity}` 计算切片容量，再用 `Kernel::from_buffers`、`ChunkedGridField::from_buffers`、`HtnPlanner::from_buffers` 和 `CrowdWorld::from_buffers` 绑定。

---

## 5. 标准单帧生命周期与联合提交屏障（Core + Spatial + HTN）

**方案 A 在下一帧开始时发布已经完成的扩散结果。** 初始化时先捕获第 0 帧的干净联合快照。标记为 `t` 的快照包含 `t - 1` 帧暂存的工作，尚未应用第 `t` 帧的点击。输入按顺序单独保存。暂停预览若改写了网格，正式推进前先恢复这份干净的网格快照。

1. **先发布空间场。** 在 `tick = Tick(t)` 时，先准备所有参与的场，全部成功后再发布。扩散结果仅在 `t` 大于完成帧号时可见。`splat_stamp` 和 `set_wall` 等前台写入会使暂存扩散失效，也会推进 `FieldRevision`，因此修订号的数值可能与 `t` 不同。

   ```rust
   if tick.0 > 0 {
       let pg = grid.prepare_commit(tick)?;
       let graph_commit = graph.prepare_commit(tick)?;
       grid.publish_commit(pg);
       graph.publish_commit(graph_commit);
   }
   ```

2. **按序修改并冻结观测。** 先按原顺序执行本帧用户操作，再写入自主产生的热源（推荐使用 `set_walls_batch`、`set_cells_batch`、`splat_stamps_ex_batch` 做原子批量写入）。通过 `grid.sample(layer, cell)`、`grid.top_k_into(region, ...)`、`graph.sample_node(layer, index)` 或 `graph.sample_target(layer, target)` 构建只读世界视图，用 `planner.set_facts(&updates)?` 原子批量更新事实（查看 `FactChangeReport` 的执行监视器失效标记及 `facts_dirty_since_plan()`），并将反馈、事件和失效信号入队。
3. **推进 EQS 与 HTN。** 调用 `eqs.step_queries_on_grid(...)` / `eqs.step_queries_on_graph(...)`（或带双预算的 `step_queries_budgeted`）及 `planner.step_plan(tick, expansion_budget)`（排障时可用 `step_plan_traced` 挂接有界 `HtnTraceSink`）。按返回数量取出唤醒数组有效前缀，连同规划器可选唤醒项在规划前交给 `kernel.push_extension_mandatory`。EQS 通过读取接口保证 F+1 可见性，使用 `eqs.status_at_stamp(query_id, tick, graph.source_stamp())` 确认 `Some(EqsStatus::Ready)`。如需单帧有序预留降级（如首推掩体被抢时同帧自动退选次优掩体），使用 `reservation_proposals_into` 生成候选批次并通过 `kernel.push_external_proposals` 提交：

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
4. **记录本帧实际提交的 HTN 步骤。** 仅在提案成功进入 Core 队列后记录。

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

5. **评估 Core 并准备联合决策。** 调用一次 `kernel.plan_tick`，对每个工作区间执行 `kernel.run_batch`。发布前只需一行 `planner.resolve_step_commit_outcome(&kernel, &prepared_k, proposed_step)?` 即可统一解析 HTN 提交结论——其内部同时核对新提案的 `kernel.prepared_verdict`（`verdict.is_accepted()` 与精确 `(action, target)`）以及在途步骤的 `kernel.prepared_exit`（覆盖反馈完成、`max_duration_ticks` 超时、`quota_lease_ticks` 到期、宿主失效、作用域切换与同/跨通道 `ResourceMask` 抢占），零延迟闭合 ADR-0007 联合屏障。所有参与者均准备成功后统一发布（`prepare_commit` 已归并工作线程 trace，因此 `publish_commit` 不再借用 `&batches`）。

   ```rust
   let prepared_k = kernel.prepare_commit(&plan, &batches)?;
   let outcome = planner.resolve_step_commit_outcome(&kernel, &prepared_k, proposed_step)?;
   let prepared_h = planner.prepare_commit(tick, outcome)?;
   let report = kernel.publish_commit(prepared_k, &mut trace, digests.as_mut());
   planner.publish_commit(prepared_h);
   ```

6. **推进宿主状态并暂存扩散。** 按 `kernel.committed_slots()` 和 `kernel.committed_events()` 对账，推进确定性运动。执行 `grid.step_slice(tick, cell_budget, SimdMode::Auto)?` 和 `graph.step_slice(tick, edge_budget)?`，留待 `t + 1` 发布。若要让 `EveryTick` 每帧更新一次，预算必须足够完成整轮计算，沙箱对网格使用 `u32::MAX`。跨帧分片只在整轮完成的下一帧可见。接受新编辑之前捕获 `t + 1` 的干净快照。

失败时丢弃未用的准备凭证。Core 在准备失败后会保留已入队的输入。帧首发布、空间编辑与分片工作可能已经改变状态。若需整帧重试，从干净锚点联合恢复**所有**参与者和宿主状态，按原顺序重放一次输入。不可逆副作用留到结算后执行。

---

## 6. 回滚环（`reelback-core`）、分支纪元与 `EffectDelivery` 对账

### 预分配历史环与全 7 运行时对称回收铁律

启动时一次性分配长度为 `R` 的快照环——全部 7 个运行时统一提供不可失败的 `alloc_snapshot()`（`kernel.alloc_snapshot()`、`grid.alloc_snapshot()`、`flow.alloc_snapshot()`、`graph.alloc_snapshot()`、`eqs.alloc_snapshot()`、`planner.alloc_snapshot()`、`crowd.alloc_snapshot()`）以及 `capture`、`prepare_restore`、`publish_restore` 与单参与者 `restore`：

> **微秒级本机回滚 vs. 带摘要审计快照**：`Kernel`、`ChunkedGridField`、`FlowField` 与 `CrowdWorld` 均提供双档捕获模式。高频回滚环默认调用 `capture(&mut slot)?` 跳过哈希（`canonical_digest()` 为 `None`，CoW 恢复微秒级）；仅在需要 BLAKE3 完整性审计或 Wire v1 `KRISIXDL` 增量基线时调用 `capture_with_digest(&mut slot)?`。
>
> 销毁退役 CoW 快照前调用 fail-closed `grid.recycle(&mut ring[slot].grid)?`（及 `flow.recycle` / `crowd.recycle`）释放页引用计数。同一页池内复用有效槽位时，`capture` 也会回收旧引用。保留无用快照可能耗尽页池并返回 `CapacityExceeded`。宿主运动状态、有序输入和待结算副作用需要与同一组快照锚点对齐。

### 联合恢复屏障与内置 `krisix::reconcile` 对账组件

回滚到 `restore_tick`（将要重演的首帧）时，先完成全部参与者的 `prepare_restore`，再在统一发布屏障内推进回调纪元表（`CallbackEpochTable::on_restore`）并丢弃废弃分支的待结算副作用（`EffectDeliveryReconciler::on_rollback`）。两者均位于 `#![no_std]` `krisix::reconcile`，且严格位于仿真快照与 BLAKE3 摘要之外：

```rust
// 1. 先校验并准备所有参与者（不修改任何已提交状态）：
let pk = kernel.prepare_restore(&slot.core)?;
let pg = grid.prepare_restore(&slot.grid)?;
let graph_restore = graph.prepare_restore(&slot.graph)?;
let pe = eqs.prepare_restore(&slot.eqs)?;
let ph = planner.prepare_restore(&slot.htn)?;

// 2. 原子发布恢复、重绑幸存回调并裁剪废弃分支的待结算副作用
//    （已触发的 DeduplicatedEdge ID 保留在去重账本中）：
kernel.publish_restore(pk);
grid.publish_restore(pg);
graph.publish_restore(graph_restore);
eqs.publish_restore(pe);
planner.publish_restore(ph);
callbacks.on_restore(restore_tick, |key| kernel.validate_feedback(key).is_ok())?;
reconciler.on_rollback(restore_tick);
```

### 回滚时作废旧分支的回调

**D9 计数器复用风险。** 从第 15 帧回滚到第 10 帧时，快照会恢复激活和执行计数器。旧分支第 12 帧启动的任务与重演时新建的执行可能具有完全相同的 `(activation_id, execution_id)`，甚至整个 `FeedbackKey` 都一样。按键重绑迟到的回调会让旧任务错误地结算新执行。

1. 启动异步任务时调用 `callbacks.register(origin_tick, key)?`，仅把单调递增的 `RegistrationId` 交给异步回调；`CallbackEpochTable` 严格置于快照和仿真摘要之外。
2. 所有 `prepare_restore` 全部成功后，在联合恢复屏障内调用 `callbacks.on_restore(restore_tick, |key| kernel.validate_feedback(key).is_ok())?`，推进 `HostBranchEpoch`、仅保留 `origin_tick < restore_tick` 的幸存执行，立即作废废弃分支上的所有句柄。详见 [ADR-0006](adr/0006-rollback-feedback-and-effect-delivery.md)。
3. 回调返回时调用 `callbacks.admit_into(registration_id, status, &mut kernel)?`：内部同时校验当前分支纪元与存活执行身份，校验通过后入队 `ActionFeedback` 并在终态成功入队后自动关闭注册（遇到 `MandatoryOverload` 时保留注册可供重试）。

### 三种 `EffectDelivery` 策略处理规范

推荐使用 `EffectDeliveryReconciler`（或直接匹配 `IntentEvent::Enter(slot, delivery)`）：每帧发布后将 `kernel.committed_events()` 喂入 `reconciler.ingest_tick(...)`，确认水位推进时调用 `reconciler.advance_settlement(...)` 释放已结算副作用：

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
| `Continuous` | 每帧遍历 `kernel.committed_continuous_slots()`（或筛选 `committed_slots()`），每个槽位每帧执行一次，包括进入帧。 | 移动朝向、瞄准姿态、循环动画状态、举盾开关。 |
| `DeduplicatedEdge` | 由 `EffectDeliveryReconciler::ingest_tick` 配合有界账本与显式 `EdgeOverflowPolicy::{EvictOldest, SuppressNew}` 去重，永不向仿真返回准入错误；`advance_settlement` 自动裁剪已结算 ID。 | 枪口火光、受击音效、一次性抛射物特效、提示弹窗。 |
| `DeferredUntilSettlement` | 由 `EffectDeliveryReconciler::ingest_tick` 暂存于有界队列，回滚时经 `on_rollback(restore_tick)` 裁剪，确认后经 `advance_settlement(settled_tick, ...)` 按 `(tick, 发布序)` 释放。**不可丢失写入**：须检查 `report.overflowed_deferred == 0`（按最坏未结算窗口配置 `deferred_cap`），或由宿主持久保存待结算条目并幂等提交。 | 权威经济结算、成就写入、埋点统计、外部 RPC 调用。 |

> **严禁将投递去重账本容量耦合进确定性仿真准入**：`DeduplicatedEdge` 账本与确认水位（`settled_tick`）属于**宿主本地表现层状态**。`EffectDeliveryReconciler::ingest_tick` 刻意设计为无阻塞（通过 `ReconcileTickReport` 汇报淘汰/抑制次数而永不阻塞 `Kernel::publish_commit`），确保确认延迟更高的对端不会因账本满载而分叉。可通过 `kernel.intent_digest()` / `snap.intent_digest()`（与 `StageId::IntentPublication` 逐字节一致）直接比对规范前过滤意图摘要。

---

## 7. ECS / Bevy 单组件接入参考蓝图

Krisix 刻意不将 `bevy_ecs` 引入发布 crate，以便无缝服务于自研引擎、Godot GDExtension、C++/Rust 混合宿主以及 Bevy。在 Bevy 中只需极薄的单组件适配器：

```rust
// 在你的游戏 crate 中（同时依赖 `bevy` 与 `krisix`）：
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
    // （无需 `Box::leak`，切换关卡直接 Drop 释放内存）。
    pub brain: Arc<CompiledBrain<'static>>,
    pub kernel: Kernel<'static, 'static>,
    pub batch: BatchOutput<'static>,
    pub tick: u64,
    pub trace_enabled: bool,
}

// 单单位 HTN 规划器同理可通过 `HtnPlanner::new_shared(Arc::clone(&domain), ...)`
// 直接作为 `'static` ECS Component 或表项存放，彻底消除自引用生命周期问题。

// 推荐的 FixedUpdate 系统执行顺序：
// 1. `sync_krisix_spawn_despawn`：按确定性的 `AgentId` 排序同步增删 Agent（严禁依赖 HashMap 或 Archetype 遍历顺序）。
// 2. `snapshot_world_into_read_view`：将位置、血量、候选目标与已提交空间场投影为只读 `WorldView`。
// 3. `step_krisix_kernel`：进入 `DeterministicFpGuard`，推进扩展分片并执行 `plan_tick -> run_batch -> prepare_commit -> publish_commit`。
// 4. `apply_krisix_intents`：消费 `committed_events()` 与 `committed_slots()` 驱动移动、战斗与动画组件。
```

> **提示**：在调用 `spawn_agent`、`despawn_agent`、`push_event`、`push_feedback` 或构造 `CandidateBatch` 前，请务必按 `AgentId` / `TargetKey` 排序，避免 ECS Archetype 物理遍历顺序泄漏到确定性输入中。

移除 Agent 时，在推进查询或复用 `AgentId` 前须将 `kernel.despawn_agent(id)?`（或原子批量 `despawn_agents`）与 `eqs.cancel_agent_queries(id)` 配对调用，并同步退役/销毁该 Agent 对应的 `HtnPlanner`（如有）。`EqsPool::cancel_agent_queries` 会释放该 Agent 的全部查询槽位避免过期唤醒，而同步退役规划器可防止残留悬空的在途 `FeedbackKey`（否则后续 `resolve_step_commit_outcome` 会返回 `HtnError::InvalidSettlement`）。构建 Bevy 只读视图之前先发布上帧空间结果，移动之后再暂存下一轮扩散。

### 大规模战场 / 《全面战争》级万人架构（`Kernel` + `FlowField` + `CrowdWorld`，10,000–50,000+ 单位）

**切勿**将 50,000 个独立单兵直接注册为 `Kernel` Agent——每个 `Kernel` Agent 都带有完整多通道状态、冷却、槽位、配额仲裁与全量拷贝回滚快照（50k 代理下内存约 `55–150 MB`），且无目标单兵动作会导致水平目标 SIMD 通道空转。推荐依托 Krisix `v0.2.0` 全栈复用《全面战争》与《最高指挥官》的分层指挥模型：

| 战场层级 | 典型规模 | Krisix `v0.2.0` 对应落点 |
| --- | --- | --- |
| **军团 / 战区指挥官** | 2–8 支军队 | `HtnPlanner` + 动态边权 `TacticalGraphField` + `EqsPool`（0.2–2 Hz 宏观命令） |
| **编制 / 团级单位与武将** | 40–400 个编制（`200 × 250 = 50,000` 士兵） | `Kernel` Agent（Target-Paired IAUS、`ResourceMask` 阵型互斥锁、`QuotaKeying` 编组/攻城配额、动态 `set_agent_cadence` LOD，以及下帧人群直方图反馈 `action_counts_into` / `group_summaries_into`） |
| **战术势场与攻城流场** | `256 × 256 × 4` 势场 + `256 × 256 × 2` 攻城流场 | `ChunkedGridField`（逐层 `with_layer_diffusion`、`visit_region`/`top_k_into`、`splat_stamp_ex`）+ 多目标加权 `FlowField`（`set_weighted_goal`、`shift_origin`、`sample_direction_smooth`，中途 Tile-CoW 恢复 `105.5 µs`） |
| **海量单兵执行层** | 10,000–50,000+ 士兵 | `krisix-crowd::CrowdWorld` 按连续 `(archetype, group)` 批次跑全宽跨单位 SIMD、分组 `CrowdGroupCadence` 与稳定 `out.transitions()` 事件流（5 万士兵 4 线程 `2.87 ms`，CoW 恢复 `3.4 µs`） |

推荐的万人战场分层帧管线：

1. **帧 `F` 全参与者联合发布（`Kernel` + `FlowField` + `CrowdWorld`）**：50–200 个军团在 `Kernel` 中跑完整 IAUS / 作用域 / 配额 / HTN，采样 `ChunkedGridField::{sample_gradient, sample_batch}`、`FlowField::{sample_flow_batch, sample_direction_smooth}` 以及上帧 `CrowdWorld::{action_counts_into, group_summaries_into}` 兵力/士气汇总。先对**所有**参与运行时（`Kernel`、`FlowField`、`CrowdWorld`）全部完成 `prepare_commit`，再统一执行 `publish_commit`——**严禁**在任何参与者的 `prepare_commit` 与 `publish_commit` 之间调用 `set_group_orders` 或修改输入！
2. **联合发布后的 F+1 军令投射**：待帧 `F` 的全部运行时均完成 `publish_commit` 后，将已提交军令暂存至宿主缓冲，并在帧 `F+1` 调用 `CrowdWorld::plan_tick` 之前统一通过 `CrowdWorld::set_group_orders`（以及 `CrowdWorld::set_group_cadence`）投射。
3. **海量士兵层（`krisix-crowd::CrowdWorld`）**：按建制连续生成同团士兵，使 256 单位 `CrowdPage` 自然形成满宽同质 `(archetype, group)` SIMD 批次；按 `plan.worker_range(w, num_workers)` 派发到 `1..=16` 个工作线程（每个线程均须进入 `DeterministicFpGuard`），通过 `out.transitions()` 消费稳定 `(unit, group, previous, current)` 动画/战斗触发器。齐射伤亡与休眠调用 `CrowdWorld::despawn_units` / `set_group_sleep`（**零数据页 CoW 复制**）；高频本机回滚使用 `capture()` / `prepare_restore` / `recycle`。完整示例见 [`crates/krisix-crowd/examples/crowd_50k_regiments.rs`](../crates/krisix-crowd/examples/crowd_50k_regiments.rs)。

---

## 8. 跨平台检查点（Wire v1 `KRISIXCP`）与不同步（Desync）定位

### 使用 `SectionWriter::push_with` 零拷贝打包检查点

无需构造中间 `Vec<u8>`，可直接通过 `SectionWriter::push_with` 将 `CORE` 与各扩展段（Wire v1，段 `schema_version = 1`）写入同一块预分配缓冲区：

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

上例只保存 Core 和网格。凡是影响后续决策的段都应标为 `SectionFlags::REQUIRED`，按 `SectionKind` 升序写入。[ECS 示例](../sandbox/src/bin/ecs_integration.rs) 演示了包含活动查询的四方往返校验。

加载时用 `EnvelopeView::parse_with_support` 声明支持的版本，核对 `cp_view.header().magic == KRISIXCP_MAGIC`，缺少所需段时拒绝恢复。`decode_snapshot_payload_into`、`decode_eqs_checkpoint_into` 和 `decode_htn_checkpoint_into` 可零分配写入预分配的快照。多参与者联合恢复屏障中使用 `prepare_grid_wire_restore`、`prepare_flow_wire_restore` 与 `prepare_crowd_wire_restore`；单运行时恢复则可直接调用 `restore_grid_wire`、`restore_grid_delta`、`restore_flow_wire` 与 `restore_crowd_wire`。全部发布后比对规范摘要，包括 `eqs.canonical_digest()`。

### 七大运行时 Wire v1 检查点编解码速查表

七个运行时严格收敛为两套对称的 Wire v1 模式：**直连快照型运行时**（`Kernel`、`TacticalGraphField`、`EqsPool`、`HtnPlanner`）经由快照槽位编解码，而 **Tile/Page-CoW 型运行时**（`ChunkedGridField`、`FlowField`、`CrowdWorld`）直接由 `&Runtime` 编码并通过两阶段 `prepare_*_wire_restore` + `publish_*_wire_restore`（或单步 `restore_*_wire`）恢复：

| 运行时（`SectionKind`） | 编码入参 | 零分配编码（`#![no_std]`） | Owned 编码（`alloc`） | 恢复路径（联合屏障 / 单运行时快捷） |
| --- | --- | --- | --- | --- |
| `Kernel`（`CORE`） | `&KrisixSnapshot` | `snapshot_payload_len`, `encode_snapshot_payload` | `encode_snapshot_payload_owned`, `encode_core_checkpoint_owned` | `decode_snapshot_payload_into` -> `prepare_restore` + `publish_restore`（`restore`） |
| `ChunkedGridField`（`SPATIAL_GRID`） | `&ChunkedGridField` | `grid_checkpoint_len`, `encode_grid_checkpoint` | `encode_grid_checkpoint_owned` | `prepare_grid_wire_restore` + `publish_grid_wire_restore`（`restore_grid_wire`） |
| `TacticalGraphField`（`SPATIAL_GRAPH`） | `&GraphSnapshot` | `graph_checkpoint_len`, `encode_graph_checkpoint` | `encode_graph_checkpoint_owned` | `decode_graph_checkpoint_into` -> `prepare_restore` + `publish_restore`（`restore`） |
| `EqsPool`（`SPATIAL_EQS`） | `&EqsSnapshot` | `eqs_checkpoint_len`, `encode_eqs_checkpoint` | `encode_eqs_checkpoint_owned` | `decode_eqs_checkpoint_into` -> `prepare_restore` + `publish_restore`（`restore`） |
| `FlowField`（`SPATIAL_FLOW_FIELD`） | `&FlowField` | `flow_checkpoint_len`, `encode_flow_checkpoint` | `encode_flow_checkpoint_owned` | `prepare_flow_wire_restore` + `publish_flow_wire_restore`（`restore_flow_wire`） |
| `HtnPlanner`（`HTN_PLANNER` / `HTN_PLANNER_SET`） | `&HtnSnapshot`（`&[&HtnSnapshot]`） | `htn_checkpoint_len`, `encode_htn_checkpoint`（`encode_htn_planner_set`） | `encode_htn_checkpoint_owned`（`encode_htn_planner_set_owned`） | `decode_htn_checkpoint_into`（`decode_htn_planner_set_into`）-> `prepare_restore` + `publish_restore`（`restore`） |
| `CrowdWorld`（`CROWD_STATE`） | `&CrowdWorld` | `crowd_checkpoint_len`, `encode_crowd_checkpoint` | `encode_crowd_checkpoint_owned` | `prepare_crowd_wire_restore` + `publish_crowd_wire_restore`（`restore_crowd_wire`） |

### 面向存档/网络 `&self` 回调的一行 Owned 编码（`alloc`）

若引擎存档或网络检查点钩子仅传入 `&R` 不可变引用并期望返回 `Vec<u8>`，可直接调用对应的 `encode_*_owned` 便捷封装，免去手动算长与截断：`encode_brain_payload_owned`、`encode_snapshot_payload_owned`、`encode_core_delta_owned`、`encode_core_delta_envelope_owned`（`krisix::wire_codec`）、`encode_grid_config_owned`、`encode_grid_checkpoint_owned`、`encode_grid_delta_owned`、`encode_graph_checkpoint_owned`、`encode_eqs_checkpoint_owned`、`encode_flow_checkpoint_owned`（`krisix_spatial::wire_section`）、`encode_domain_payload_owned`、`encode_htn_checkpoint_owned`、`encode_htn_planner_set_owned`（`krisix_htn::wire_section`），以及 `encode_crowd_config_owned`、`encode_crowd_checkpoint_owned`（`krisix_crowd::prelude`）。高频本机回滚环（尤其是 5 万单位 `CrowdWorld` 或 `256×256` `FlowField`）仍建议在引擎内维护预分配 CoW 快照环（`capture` / `prepare_restore` / `recycle`），避免每帧字节序列化开销。

### 在一个检查点中保存多个 HTN 规划器

按 `AgentId` 严格升序把各规划器捕获到快照数组中。重复或乱序的 ID 会被拒绝。信封目录计数应包含一个必需的 `SectionKind::HTN_PLANNER_SET` 段，计算总长度时也要计入该段。下例在两端都使用预分配的数组。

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

// Receiver, after validating the envelope and required section.
let count = decode_htn_planner_set_into(payload, &mut slots.each_mut())?;
if count != planners.len() {
    return Err("unexpected planner count".into());
}
```

`decode_htn_planner_set_count` 只用于估算所需容量。解码后核对数量与预期名单，再为每个对应的规划器调用 `prepare_restore`。所有参与者都准备成功后才能发布。

### Core 和网格增量检查点（Wire v1 `KRISIXDL`）

保留 Core 基线快照（`kernel.capture_with_digest(&mut base_core)?`），在推进前调用 `grid.capture_with_digest(&mut base_grid)?`。编码完成前，网格快照必须留在原页池中。历史记录不再需要它时调用 `grid.recycle(&mut base_grid)?`。预分配好缓冲区后，`#![no_std]` 编解码器无需堆分配。

```rust
use krisix::wire::KRISIXDL_MAGIC;
use krisix::wire_codec::{apply_core_delta_into, core_delta_len, encode_core_delta};
use krisix_spatial::wire_section::{
    encode_grid_delta, grid_delta_len, prepare_grid_delta_restore, publish_grid_delta_restore,
};

let size = SectionWriter::envelope_len(2,
    core_delta_len(&base_core, &target_core)? + grid_delta_len(&base_grid, &grid)?)?;
let mut writer = SectionWriter::new(&mut wire_buf[..size], KRISIXDL_MAGIC, 2)?;
writer.push_with(SectionKind::CORE, CORE_SCHEMA_VERSION, SectionFlags::REQUIRED,
                 |out| encode_core_delta(&base_core, &target_core, out))?;
writer.push_with(SectionKind::SPATIAL_GRID, SPATIAL_SCHEMA_VERSION, SectionFlags::REQUIRED,
                 |out| encode_grid_delta(&base_grid, &grid, out))?;
let bytes = writer.finish()?;

// Receiver, with a separate destination slot and both validated payloads.
apply_core_delta_into(&base_core, core_payload, &mut dst)?;
let pk = kernel.prepare_restore(&dst)?;
let pg = prepare_grid_delta_restore(&receiver_grid, grid_payload)?;
// For a live rewind, retire abandoned registrations under the section 6 barrier.
kernel.publish_restore(pk);
publish_grid_delta_restore(&mut receiver_grid, pg);
```

应用前先核对 `KRISIXDL_MAGIC`、必需段和版本。Core 将增量合并到 `dst`，在 `prepare_restore` 中校验目标摘要。网格在准备阶段校验当前基线、重建后的摘要和可用的 Tile-CoW 页数。基线不匹配时需先取得正确的检查点。若世界包含五个子系统，还应写入完整的战术图、EQS 和规划器集合，并在上述两次发布前完成所有段的恢复准备。

### 跨架构二进制文件中继

[CI](../.github/workflows/ci.yml) 将 Linux x86_64 生成的资产包、检查点、增量和 `manifest.txt` 传给 Windows x86_64、Wasmtime 中的 32 位 `wasm32-wasip1 +simd128` 和可选的 macOS arm64。复现[中继测试](../crates/krisix-oracle/tests/parity.rs)时，在两台机器的工作区根目录分别执行对应命令。

```sh
KRISIX_RELAY_EMIT="$PWD/relay-packet" cargo test --locked -p krisix-oracle --test parity -- physical_cross_isa_relay_packet --nocapture
# Transfer the whole relay-packet directory to the receiver.
KRISIX_RELAY_VERIFY="$PWD/relay-packet" cargo test --locked -p krisix-oracle --test parity -- physical_cross_isa_relay_packet --nocapture
```

接收端先校验三个文件的哈希，再以 `FieldLayoutSkew(7)` 解码，发送端使用的偏移量为 `0`。接收端恢复第 12 帧，应用增量到第 16 帧，再续跑 50 帧到第 66 帧。`Scalar4` 和 `Auto` 各自在这三个时点核对 Core、网格、战术图、EQS、FlowField、三个规划器与 Crowd 的九份完整 32 字节 BLAKE3 摘要。两个变量都未设置时，测试在内存中完成，并额外验证 `Wide4`。

### 编译器级多诊断、符号溯源与跨机不同步（Desync）快速定位

在 CI 或编辑器烘焙资产前，调用 `BrainBuilder::diagnose()`、`HtnDomainBuilder::diagnose()`、`CrowdConfigBuilder::diagnose()` 与 `krisix_cook::validate::diagnose_bundle(&built, &extras)` 可在单遍扫描内收集全部独立结构错误与静态警告（`UnreachableScope`、`UnusedAction`、`UnusedQuotaPool`、`CrowdUnusedAction`）。

在相同帧比较两份完整的 Wire v1 `KRISIXCP` 检查点（如有增量先物化）。`DecodedBundle::diff_options()` 会自动绑定各扩展独立的符号溯源哈希（`symbols_brain_hash`、`symbols_htn_domain_hash`、`symbols_crowd_config_hash`）与网格几何；如需 2.5D 流场坐标路径可追加 `.with_flow_config(&flow_cfg)?`。启用 `krisix-cook` 的 `spatial`、`htn` 与 `crowd` 特性即可对全部段输出字段级明细：

```rust
use krisix_cook::diff::diff_checkpoints;

let options = decoded.diff_options()?;
let report = diff_checkpoints(left_cp, right_cp, &limits, decoded.symbols.as_deref(), options)?;
print!("{report}");
```

也可直接运行 `sandbox/` 下的命令行比对工具：

```sh
cargo run --manifest-path sandbox/Cargo.toml --bin krisix_diff -- left.krisixcp right.krisixcp --bundle bundle.krisixbn
```

1. 每帧结束比对 `kernel.canonical_digest()`（以及 `grid.canonical_digest()`、`planner.canonical_digest()`）。若只需在不分配 `StageDigestBuffer` 的前提下单独校验已提交的前过滤意图流（`committed_slots` + `committed_events`，剥离待处理宿主队列与投递账本），可直接调用 `kernel.intent_digest()`（或对任意已捕获/解码的 `KrisixSnapshot` 调用 `snap.intent_digest()`）。
2. 如需按需排查「为什么 Agent X 选了动作 A 而不是 B」且不拖慢热路径评分，在同一冻结 `WorldView` 与 `Tick` 上调用实例方法 `kernel.explain_agent_scoring_into(...)`（`alloc` 下可用 `kernel.explain_agent_scoring(...)`）对**已提交状态**执行 Stage 2 评分诊断（获取逐候选 `DecisionDisposition` 与逐轴 `ConsiderationBreakdown`；同帧 Stage 1 尚未提交的作用域切换或槽位写入将在提交后体现）；HTN 回溯诊断则通过 `planner.step_plan_traced` 挂接有界 `HtnTraceSink`：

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
3. 一旦发现某帧分叉，在问题窗口内传入 `StageDigestBuffer`（向 `plan_tick` 传 `record_stage_digests = true`，每帧容量 `StageDigestBuffer::STAGES_PER_TICK`，通过 `!buf.is_truncated()` 确认无截断）重放：
   - 对比 7 个阶段的逐阶段哈希（`StageId::FreezeValidate` .. `StageId::IntentPublication`），秒级锁定**首个分叉阶段**。
   - 启用 `TraceSink`。结构化 `TraceEvent { detail: TraceDetail, .. }` 直接记录 Stage 0–5 上下文，调用 `symbols.hydrate_trace(event)` 一行还原可读符号；已提交的意图边沿另用 `hydrate_intent_event` 解析。
   - 核查两端是否均进入了 `DeterministicFpGuard`、绑定了相同的 `CompiledBrain` 哈希，且 `WorldView::gather_candidates` / `gather_candidates_into` 顺序完全一致。

### v0.2.0 Wire v1 已知边界说明

- **Wire v1 载荷刷新**：`v0.2.0` 保持信封封装 `version = 1` 与分段 `schema_version = 1`，但因新增 `v0.2.0` 特性刷新了各段二进制布局（与 `v0.1.0` 不兼容）。请从源文件重新烘焙 `v0.1.0` 资产并重新生成检查点。
- **对端 `KernelConfig` 一致性**：从 `KRISIXCP` 恢复的对端需绑定相同的 `CompiledBrain` 哈希与一致的 `KernelConfig`（尤其是 `MandatoryLimits` 容量边界），以确保恢复后的超载与容量行为完全等价。

---

## 9. 上线前核对清单（Pre-Flight Checklist）

- [ ] 主仿真线程及**每一个**调用 `run_batch`、`step_slice` 或 `Kernel::explain_agent_scoring_into` 的工作线程均进入了 `DeterministicFpGuard::enter()`。
- [ ] 所有来自 ECS/网络的输入（`spawn_agent`、`push_event`、`push_feedback`、`gather_candidates` / `gather_candidates_into`）均按稳定键（`AgentId` / `TargetKey`）排序。
- [ ] `MandatoryLimits` 满足 ADR-0004 五类最坏并发上界（含休眠 Agent）。
- [ ] `GridConfig::tile_pool_pages` 在 `min_tile_pool_pages()` 基础上预留了快照余量，且回滚环销毁退役 CoW 快照前均调用了 `grid.recycle`（及 `flow.recycle` / `crowd.recycle`）。
- [ ] 前台写入前发布 F+1 空间结果。Core 和 HTN 联合发布前统一使用 `planner.resolve_step_commit_outcome(&kernel, &prepared_k, proposed_step)?`。按数据源 ID 和修订号复核 EQS 结果。
- [ ] 若覆写了 `WorldView::read_input_batch` / `spatial_probe_batch`，须在 4-lane 与 8-lane chunk 长度下验证与标量 `read_input` / `spatial_probe` 逐比特一致，并在 `out` 缓冲区不足时返回 `CapacityExceeded`。
- [ ] 回滚恢复遵循全员 `prepare_restore -> publish_restore`，并调用 `CallbackEpochTable::on_restore` 作废废弃分支回调、`EffectDeliveryReconciler::on_rollback` 裁剪待结算副作用后再重演。
- [ ] `DeduplicatedEdge` 经宿主本地无阻塞账本（`EffectDeliveryReconciler` 或等价实现）去重且不阻塞确定性仿真准入或触发故障锁死，`DeferredUntilSettlement` 等到 `tick <= settled_tick` 后执行。
- [ ] 发布版资产剥离了 `DEBUG_SYMBOLS`（`with_symbols(false)`），开发与 CI 保留符号用于追踪水合。
- [ ] CI 对每个目标平台实际运行了单元测试与跨指令集摘要校验。
