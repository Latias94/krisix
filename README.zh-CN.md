# Krisix

[English](README.md) | [简体中文](README.zh-CN.md)

纯 Rust、`#![no_std]`、`#![forbid(unsafe_code)]`、跨指令集逐比特一致的确定性游戏 AI 决策微内核。

Krisix 将**决策仲裁**与宿主游戏循环清晰解耦：宿主掌控世界状态、ECS 存储、线程池、回滚历史环与游戏副作用执行；Krisix 在单一原子提交屏障内，确定性地完成 Target-Paired IAUS 评分、动作通道与不可分割资源掩码冲突仲裁、全局配额租约分配、2.5D 空间影响力场与分片 EQS 更新，以及有界 HTN 规划推进。

- **宿主接入最佳实践指南**：[English](docs/host-integration.md) | [简体中文](docs/host-integration.zh-CN.md)
- **交互式 WASM SIMD128 在线沙盒**：[`sandbox/`](sandbox)（中英双语 12 人因果战术小队：实时 2.5D 危险热力图、点击单兵查看 IAUS 实时打分拆解、投掷威胁信标/切墙、真实 Tile-CoW 回滚重演验证，以及 Native vs WASM128 BLAKE3 摘要一致校验，通过 GitHub Pages 自动发布）
- **架构总览与决策记录**：[ARCHITECTURE.md](ARCHITECTURE.md) | [docs/adr/README.md](docs/adr/README.md)

## 核心保证

- **零 `unsafe` 与默认 `#![no_std]`**：5 个发布 crate 全部启用 `#![forbid(unsafe_code)]`；4 个运行时 crate（`krisix`、`krisix-spatial`、`krisix-htn`、`krisix-crowd`）默认 `#![no_std]` 且 `default = []`，支持调用方传入借用切片构造，热路径 0 次堆分配。
- **5/5 跨指令集逐比特 SIMD 一致性**：强制经由 `verim 0.3` 确定性算术（软件次正规数与 `-0.0` 规范化 + 显式 `DeterministicFpGuard`），在 `Scalar4`、`Sse2`、`Avx2`、`Neon`、`Wasm128` 五个后端上输出逐比特完全一致的 BLAKE3 规范摘要与 Wire v1 检查点。
- **单提交 7 阶段流水线**：`plan_tick -> run_batch -> prepare_commit / publish_commit` 保证工作线程数与归并顺序无关（`1..=16` 线程完全等价）、五类强制工作优先于可选步频预算准入、失败原子回退，以及 `TraceOff == TraceOn` 观测无副作用。
- **联合原子回滚与引用计数 CoW 快照**：热快照复用预分配内存，2.5D 影响力网格、2.5D 流场与 256 单位人群页均采用引用计数写时复制（`capture()` 提供微秒级本机回滚、`capture_with_digest()` 提供带哈希审计快照；人群分离存活/休眠位图实现大规模伤亡**零数据页 CoW 复制**），联合恢复先全员校验与准备再一次性发布。
- **冻结的 Wire v1 协议（`KRISIXBN v1`、`KRISIXCP v1` 与 `KRISIXDL v1`）**：可跨平台迁移的 `CookedBundle` 资产包（`CORE`、`SPATIAL_GRID`、`HTN_DOMAIN`、`CROWD_CONFIG` 及可选 `DEBUG_SYMBOLS`）与全子系统检查点（含 `SPATIAL_FLOW_FIELD` 与 `CROWD_STATE`），具备严格的前置 DoS 容量校验、流式 BLAKE3 完整性校验，且绝不泄漏物理内存布局。
- **多 Agent 与万人人群检查点**。`SectionKind::HTN_PLANNER_SET` 按 `AgentId` 升序打包多个规划器；`SectionKind::SPATIAL_FLOW_FIELD` 完整保留可续跑的反向 Dijkstra 搜索前沿；`SectionKind::CROWD_STATE` 按 `CrowdUnitId` 升序编码团级军令与士兵状态；`#![no_std]` `KRISIXDL v1` 编解码器可零分配写入和恢复 Core 与网格增量。
- **跨架构二进制中继**。[CI](.github/workflows/ci.yml) 将 Linux x86_64 实际生成的文件传给 Windows x86_64、Wasmtime SIMD128 和可选的 macOS arm64。接收端在恢复检查点、应用增量和续跑 50 帧后分别核对全部 9 份完整 32 字节 BLAKE3 摘要（Core、Grid、Graph、EQS、FlowField、3×HTN、Crowd）。
- **编译器级多诊断与不同步 Diff**。`krisix-cook` 一次扫描收集多条结构错误与静态警告（`BrainBuilder::diagnose`、`HtnDomainBuilder::diagnose`、`CrowdConfigBuilder::diagnose`、`diagnose_bundle`），将调试符号溯源绑定至 `brain_hash`（`extract_debug_symbols_with_hash`、`DecodedBundle::diff_options`），并用 `krisix_cook::diff::diff_checkpoints` 或 `sandbox/` 下的 `krisix_diff` CLI 对所有检查点段做结构化对比。

## Crate 架构（最大依赖 DAG 深度 ≤ 2）

5 个发布 crate 在 `v0.1.0` 同步版本发布：

| 深度 | Crate | 运行时模式 | 职责 |
| --- | --- | --- | --- |
| 0 | [`krisix`](crates/krisix) | `#![no_std]`, `default = []` | 稳定身份、规范分数、无状态 SIMD IAUS 原语、Target-Paired IAUS 评分、层次作用域、7 阶段 `Kernel`、批量原子 `despawn_agents`、全局 `QuotaPool` 租约、热快照与 Wire v1 编解码 |
| 1 | [`krisix-spatial`](crates/krisix-spatial) | `#![no_std]`, `default = []` | 掩码 2.5D 分块影响力场（`sample_gradient`/`sample_batch`/`splat_stamps_batch`、Tile-CoW 快照）、确定性 2.5D 分片反向 Dijkstra `FlowField`、CSR 战术图、分片 F+1 EQS 查询池与 Wire v1 段 |
| 1 | [`krisix-htn`](crates/krisix-htn) | `#![no_std]`, `default = []` | 有界全序 HTN 规划器（扁平撤销栈、F+1 步发布、原子延续与拒收隔离）与 Wire v1 段 |
| 1 | [`krisix-crowd`](crates/krisix-crowd) | `#![no_std]`, `default = []` | 1 万–5 万级全宽跨单位 SIMD 人群 AI（`1..=16` 线程）、分离存活/休眠位图 + 256 单位 CoW 页（伤亡零页复制）、版本化 ID 索引、F+1 团级军令与 Wire v1 段 |
| 2 | [`krisix-cook`](crates/krisix-cook) | `default = ["std"]` | 流式 `BrainBuilder` / `HtnDomainBuilder` / `CrowdConfigBuilder`、编译器级多诊断与静态 Lint、`CookedBundle`（`cook_bundle` / `decode_bundle`）、溯源绑定 `DebugSymbolTable`、全段结构化 `diff_checkpoints` 与隔离的可选 `serde` 支持 |

## 快速上手

在 `Cargo.toml` 中引入 `krisix`（开启 `alloc` 使用托管缓冲区）、`krisix-cook` 与 `verim`：

```toml
[dependencies]
krisix = { version = "0.1.0", features = ["alloc"] }
krisix-cook = "0.1.0"
verim = "0.3"
```

构建编译态大脑、接入只读 `WorldView` 并运行一帧确定性决策（全部错误类型均实现了 `Display` 与 `core::error::Error`，可直接配合 `?` 传播）：

```rust
use krisix::prelude::*;
use krisix_cook::prelude::*;

struct CombatWorld;

impl WorldView for CombatWorld {
    fn read_input(
        &self,
        _agent: AgentId,
        target: TargetKey,
        input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        let raw = match (target, input.0) {
            (TargetKey::Slot(SlotId(1)), 0) => 0.85,
            (TargetKey::Slot(SlotId(2)), 0) => 0.40,
            _ => 0.10,
        };
        NormalizedScore::try_new(raw)
    }

    fn gather_candidates(&self, _agent: AgentId, _action: ActionId) -> CandidateBatch<'_> {
        static TARGETS: [Candidate; 2] = [
            Candidate { target: TargetKey::Slot(SlotId(1)) },
            Candidate { target: TargetKey::Slot(SlotId(2)) },
        ];
        CandidateBatch(&TARGETS)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let _fp = DeterministicFpGuard::enter();

    let mut builder = BrainBuilder::new(1, 1);
    let root = builder.add_scope("combat", None, UnhandledCompletionPolicy::Stay);
    let attack = builder.add_action(
        "attack",
        ActionDraft::new(ChannelId(0))
            .targeted(true)
            .priority(10)
            .aggregation(Aggregation::Product)
            .consideration(
                InputSource::TargetPaired(InputKey(0)),
                ResponseCurve::polynomial(2),
            ),
    );
    builder.scope_action(root, attack);
    let built = builder.build()?;

    let mut kernel = Kernel::new_owned(
        &built.brain,
        KernelConfig::for_brain(&built.brain, 64, 16),
    )?;
    kernel.spawn_agent(AgentId(1), PhaseSlot(0))?;

    let mut batch = kernel.alloc_batch_output(false);
    let mut trace = NoopTrace;
    let report = kernel.tick_all(
        &CombatWorld,
        Tick(0),
        64,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut batch,
        &mut trace,
        None,
    )?;

    assert_eq!(report.event_count, 1);
    let exec = kernel.active_execution(AgentId(1), ChannelId(0)).unwrap();
    assert_eq!(exec.action, attack.0);
    assert_eq!(exec.target, TargetKey::Slot(SlotId(1)));
    Ok(())
}
```

如需了解多线程 `plan_tick -> run_batch -> prepare_commit / publish_commit`、基于 `Arc` 的 `'static` `Kernel::new_shared` / `HtnPlanner::new_shared`、基于 `Kernel::prepared_verdict` 与 `Kernel::prepared_exit` 的 `krisix-spatial` + `krisix-htn` 联合提交与取消屏障、高吞吐 `WorldView::read_input_batch` 与 `BrainBuilder::optimize_scope_action_order`、万人级大规模战场分层模式、`reelback-core` 回滚环、`EffectDelivery` 去重账本及 Bevy ECS 单组件适配蓝图，请阅读 [宿主接入最佳实践指南](docs/host-integration.zh-CN.md)。

## 验证与性能快照

以下数据均在 Apple M4（macOS `aarch64`，`verim 0.3`，`SimdMode::Auto -> Neon`，开启 `DeterministicFpGuard`）单核 `--release` 下实测，跨指令集一致性在 macOS `aarch64`（`Scalar4`、`Neon`）、Windows `x86_64`（`Scalar4`、`Sse2`、`Avx2`）与 `wasm32-wasip1`（`wasmtime -W simd=y`，`Scalar4`、`Wasm128`）三端实跑验证。

### 跨指令集一致性（5/5 实跑 SIMD 后端）

| 目标平台 | 实跑后端 | 冻结 `KRISIXCP v1` 摘要前缀 | Core 状态摘要前缀 | Grid 状态摘要前缀 |
| --- | --- | --- | --- | --- |
| macOS `aarch64` | `Scalar4`, `Neon` | `50ae28379a375839` | `f702cd415c468e27` | `2f0721a47d717258` |
| Windows `x86_64` | `Scalar4`, `Sse2`, `Avx2` | `50ae28379a375839` | `f702cd415c468e27` | `2f0721a47d717258` |
| `wasm32-wasip1` (`wasmtime -W simd=y`) | `Scalar4`, `Wasm128` | `50ae28379a375839` | `f702cd415c468e27` | `2f0721a47d717258` |

### 核心基准与验收门禁（Apple M4，单线程，`--release`）

| 工作负载 | 实测结果（p50 / p99） | 热路径分配 | 基线 / 验收结果 |
| --- | --- | --- | --- |
| B1/B2 全量：10,000 活跃 Agent × 8 动作 × 4 目标 × 4 轴（完整 7 阶段内核，单核） | `5.44 ms` / `5.64 ms`（`optimize_scope_action_order` 下 `4.72 ms`；48 B `LocalWinner` 下 `prepare 282 µs`） | `0` | 全帧 `Pruned == Exhaustive` 精确一致；搭配 `read_input_batch` 与 `optimize_scope_action_order` 进一步减少 `run_batch` 与跨通道扫描 |
| B1/B2 多核并行扩展（`1 / 2 / 4 / 8` 线程，`10,000` Agent） | `5.33` / `3.07` / `2.02` / `1.84 ms` | `0` | `run_batch` 8 核扩展约 `4×`；所有线程数状态摘要逐位一致 |
| B3/B4 全量休眠可扩展性（`active = 200`，`sleepers = 0 / 5k / 20k / 50k`） | `107` / `106` / `106` / `107 µs` | `0` | 50,000 休眠单位下平坦 `O(active)` 扩展 |
| B5 全量纯强制工作过载（`10,000` Agent，`optional = 0`，`224` 强制项） | `22.8 µs` | `0` | 过载原子保底、状态与队列零损 |
| B7 全量配额争抢（`10,000` Worker 争抢 `16` 容量池） | `1.06 ms` / `1.15 ms` | `0` | 冻结占用缓存 + 连续拒绝批处理 + 老化防饿死 |
| B8 全量 `256 × 256 × 4` 开放网格扩散 | `300 µs` / `319 µs` | `0` | `Auto (Neon) == Scalar4` 逐位一致（约 `8.73 亿格/秒`） |
| B11 全量 HTN（`32` 规划器 × `64` 工作单位/帧） | `11.3 µs` / `12.0 µs` | `0` | 细粒度工作量计费切片不变，严格 F+1 可见性 |
| B12/D5 全量 `256` Agent 五子系统 8 帧回滚突发（1 恢复 + 8 帧重演 + 8 捕获） | `4.53 ms` / `4.63 ms` | `0` | 联合捕获 `p99 = 376 µs`，联合恢复 `p99 = 409 µs`，逐位一致 |
| B13 全量 `256 × 256 × 2`（131,072 格）2.5D 攻城 `FlowField` | `40.9 ms` min 全量求解（1,024 批量采样 `8.4 µs`、中途快照恢复 `105.5 µs`） | `0` | 纯整数反向 Dijkstra 与 `flow_ref` 逐格一致，分片预算无关、F+1 可见性 |
| B14 全量全战人群（`50,000` 士兵 × 4 动作 × 3 轴 + `200` 军团） | `4.32 ms` min（1 线程）/ **`2.87 ms` min（4 线程）**；捕获 `2.4 µs` / 恢复 `3.4 µs`；500 处伤亡 `125.8 µs` | `0` | 1 线程 == 4 线程逐位一致；500 处分散伤亡 **0 次** `CrowdPage` CoW 页复制 |
| Shootout Task A：10,000 Agent × 4 动作 × 4 目标 × 4 轴（完整 7 阶段内核 + `read_input_batch`） | `2.53 ms` / `2.88 ms` | `0` | 与手写裸打分基线（`318 µs`，无生命周期/租约）10,000/10,000 胜者完全一致 |
| Shootout Task B：`256 × 256 × 4` 掩码影响力扩散 + 快照捕获 | `366 µs` 扩散 / `2.50 µs` 捕获 | `0` | 捕获比 `Vec::clone`（`17.4 µs`，8 次分配）快 7.0×；峰值 `3.04364` 精确一致 |
| Shootout Task C：200 次带回溯 HTN 分解 | `0.08 µs` / `0.17 µs` | `0` | 对比递归克隆 `Vec` 基线（1,800 次分配）p50 快 2.1×、p99 收紧 6.9× |
| L5 合成试玩裁判（`playtester`） | 4/4 对照组通过，4/4 变异体全检出 | — | 另含 3/3 相位饥饿、预留活锁与独立 HTN 故障回退裁判门禁 |
| 20,000 帧高频扰动长跑（`soak20k --ticks 20000`，100 次五子系统 8 帧联合回滚） | `3.17 µs` 前期 -> `2.17 µs` 后期 | `0` | 零延迟漂移、零页池泄漏（`max_pages = 16/16`、`retained_snapshot_pages = 0`）、逐位一致 |

## 隔离的验证与演示工作区

4 个独立工作区位于根 `Cargo.lock` 之外，确保基准、Fuzz 与浏览器依赖绝不污染 5 个发布 crate：

- [`bench/`](bench)：B1–B14 验收基准（`krisix_bench`）、L5 合成试玩裁判（`playtester`）、20k 帧零分配长跑（`soak20k`）与缓存拓扑实验（`cache_topology`）。
- [`shootout/`](shootout)：同裁判对比测试（当前对照手写标量基线；外部生态 crate 适配器在锁定版本前明确标为 `Uncovered`）。
- [`fuzz/`](fuzz)：`KRISIXBN v1`、`KRISIXCP v1`（含 `HTN_PLANNER_SET`）、`KRISIXDL v1`、checkpoint diff 与有状态内核生命周期的 5 路确定性语料与变异 Fuzz。
- [`sandbox/`](sandbox)：中英双语交互式 WASM32 SIMD128 浏览器沙盒（12 人因果战术小队、单兵 IAUS 实时打分拆解、点击投掷威胁信标/切墙、真实 6 帧 Tile-CoW 回滚重演证明与 10,000 单位 RTS 突发）及原生 `ecs_integration` 完整宿主接入示例。

## `v0.1.0` 已知边界

- **增量基线**。Core 与网格都要匹配记录的基线摘要。中继包在这两个增量段之外，还携带完整的战术图、EQS 和规划器集合。
- **恢复对端 `KernelConfig` 匹配**：跨机恢复 `KRISIXCP v1` 时需绑定相同 `CompiledBrain` 哈希及一致的 `KernelConfig` / `MandatoryLimits` 上界。
- **外部 `shootout/` 适配器**：`v0.1.0` 提供透明的手写 Rust 标量基线对照，第三方生态库适配器暂记为 `Uncovered`。

## 许可证

采用 [MIT](LICENSE-MIT) 或 [Apache-2.0](LICENSE-APACHE) 双重许可，可任选其一。
