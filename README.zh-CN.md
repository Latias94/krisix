# Krisix

[English](README.md) | [简体中文](README.zh-CN.md)

纯 Rust、`#![no_std]`、`#![forbid(unsafe_code)]`、跨指令集逐比特一致的确定性游戏 AI 决策微内核。

Krisix 将**决策仲裁**与宿主游戏循环清晰解耦：宿主掌控世界状态、ECS 存储、线程池、回滚历史环与游戏副作用执行；Krisix 在单一原子提交屏障内，确定性地完成 Target-Paired IAUS 评分、动作通道与不可分割资源掩码冲突仲裁、全局配额租约分配、2.5D 空间影响力场与分片 EQS 更新，以及有界 HTN 规划推进。

- **宿主接入最佳实践指南**：[English](docs/host-integration.md) | [简体中文](docs/host-integration.zh-CN.md)
- **交互式 WASM SIMD128 在线沙盒**：[`sandbox/`](sandbox)（中英双语 12 人因果战术小队：实时 2.5D 危险热力图、点击单兵查看 IAUS 实时打分拆解、投掷威胁信标/切墙、真实 Tile-CoW 回滚重演验证，以及 Native vs WASM128 BLAKE3 摘要一致校验，通过 GitHub Pages 自动发布）
- **架构总览与决策记录**：[ARCHITECTURE.md](ARCHITECTURE.md) | [docs/adr/README.md](docs/adr/README.md)

## 核心保证

- **零 `unsafe` 与默认 `#![no_std]`**：4 个发布 crate 全部启用 `#![forbid(unsafe_code)]`；3 个运行时 crate（`krisix`、`krisix-spatial`、`krisix-htn`）默认 `#![no_std]` 且 `default = []`，支持调用方传入借用切片构造，热路径 0 次堆分配。
- **5/5 跨指令集逐比特 SIMD 一致性**：强制经由 `verim 0.3` 确定性算术（软件次正规数与 `-0.0` 规范化 + 显式 `DeterministicFpGuard`），在 `Scalar4`、`Sse2`、`Avx2`、`Neon`、`Wasm128` 五个后端上输出逐比特完全一致的 BLAKE3 规范摘要与 Wire v1 检查点。
- **单提交 7 阶段流水线**：`plan_tick -> run_batch -> prepare_commit / publish_commit` 保证工作线程数与归并顺序无关（`1..=16` 线程完全等价）、五类强制工作优先于可选步频预算准入、失败原子回退，以及 `TraceOff == TraceOn` 观测无副作用。
- **联合原子回滚与引用计数 Tile-CoW 快照**：热快照复用预分配内存，2.5D 网格采用引用计数瓦片写时复制（冷瓦片像素零拷贝；瓦片句柄表按瓦片数线性复制），联合恢复先全员校验与准备再一次性发布。
- **冻结的 Wire v1 协议（`KRISIXBN v1` 与 `KRISIXCP v1`）**：可跨平台迁移的预烘焙大脑资产与仿真检查点，具备严格的前置 DoS 容量校验、流式 BLAKE3 完整性校验，且绝不泄漏物理内存布局。
- **多 Agent 检查点**。一个必需的 `SectionKind::HTN_PLANNER_SET` 段就能按 `AgentId` 升序保存多个规划器。`KRISIXDL v1` 的 `#![no_std]` 编解码器可零分配地写入和恢复 Core 与 Tile-CoW 网格的增量检查点。
- **跨架构二进制中继**。[CI](.github/workflows/ci.yml) 将 Linux x86_64 实际生成的文件传给 Windows x86_64、Wasmtime SIMD128 和可选的 macOS arm64。接收端在恢复检查点、应用增量和续跑 50 帧后分别核对完整的 32 字节 BLAKE3 摘要。
- **不同步诊断**。用 `krisix_cook::diff::diff_checkpoints` 或 `sandbox/` 下的 `krisix_diff` CLI [比较完整检查点](docs/host-integration.zh-CN.md)，可从结构化字段路径与浮点位模式定位小至 1 ULP 的差异。

## Crate 架构（最大依赖 DAG 深度 ≤ 2）

4 个发布 crate 在 `v0.1.0` 同步版本发布：

| 深度 | Crate | 运行时模式 | 职责 |
| --- | --- | --- | --- |
| 0 | [`krisix`](crates/krisix) | `#![no_std]`, `default = []` | 稳定身份、规范分数、Target-Paired IAUS 水平 SIMD 评分、层次作用域、7 阶段 `Kernel`、全局 `QuotaPool` 租约、热快照与 Wire v1 编解码 |
| 1 | [`krisix-spatial`](crates/krisix-spatial) | `#![no_std]`, `default = []` | 掩码 2.5D 分块影响力场（块直通 SIMD Neumann 扩散与引用计数 Tile-CoW 快照）、CSR 战术图、分片 F+1 EQS 查询池与 Wire v1 段 |
| 1 | [`krisix-htn`](crates/krisix-htn) | `#![no_std]`, `default = []` | 有界全序 HTN 规划器（扁平撤销栈、F+1 步发布、原子延续与拒收隔离）与 Wire v1 段 |
| 2 | [`krisix-cook`](crates/krisix-cook) | `default = ["std"]` | 流式 `BrainBuilder` 与 `HtnDomainBuilder`、跨资产校验、`cook_bundle` / `decode_bundle`、可选 `DebugSymbolTable`，以及仅限于 `CookedBrain` / `DebugSymbolTable` / `HydratedTrace` 的可选 `serde` 支持 |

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

如需了解多线程 `plan_tick -> run_batch -> prepare_commit / publish_commit`、基于 `Kernel::prepared_verdict` 的 `krisix-spatial` + `krisix-htn` 联合提交屏障、`reelback-core` 回滚环、`EffectDelivery` 去重账本及 Bevy ECS 单组件适配蓝图，请阅读 [宿主接入最佳实践指南](docs/host-integration.zh-CN.md)。

## 验证与性能快照

以下数据均在 Apple M4（macOS `aarch64`，`verim 0.3`，`SimdMode::Auto -> Neon`，开启 `DeterministicFpGuard`）单核 `--release` 下实测，跨指令集一致性在 macOS `aarch64`（`Scalar4`、`Neon`）、Windows `x86_64`（`Scalar4`、`Sse2`、`Avx2`）与 `wasm32-wasip1`（`wasmtime -W simd=y`，`Scalar4`、`Wasm128`）三端实跑验证。

### 跨指令集一致性（5/5 实跑 SIMD 后端）

| 目标平台 | 实跑后端 | 冻结 `KRISIXCP v1` 摘要前缀 | Core 状态摘要前缀 | Grid 状态摘要前缀 |
| --- | --- | --- | --- | --- |
| macOS `aarch64` | `Scalar4`, `Neon` | `50ae28379a375839` | `f702cd415c468e27` | `01f4aa71bf1cc905` |
| Windows `x86_64` | `Scalar4`, `Sse2`, `Avx2` | `50ae28379a375839` | `f702cd415c468e27` | `01f4aa71bf1cc905` |
| `wasm32-wasip1` (`wasmtime -W simd=y`) | `Scalar4`, `Wasm128` | `50ae28379a375839` | `f702cd415c468e27` | `01f4aa71bf1cc905` |

### 核心基准与验收门禁（Apple M4，单线程，`--release`）

| 工作负载 | 实测结果（p50 / p99） | 热路径分配 | 基线 / 验收结果 |
| --- | --- | --- | --- |
| Shootout Task A：10,000 Agent × 4 动作 × 4 目标 × 4 轴（完整 7 阶段内核） | `5.44 ms` / `7.65 ms` | `0` | 与标量裁判 10,000/10,000 胜者完全一致 |
| Shootout Task B：256×256×4 掩码影响力扩散 + 快照捕获 | `318 µs` 扩散 / `2.17 µs` 捕获 | `0` | 捕获比 `Vec::clone`（`15.8 µs`，8 次分配）快 7.3×；峰值 `3.04364` 精确一致 |
| Shootout Task C：200 次带回溯 HTN 分解 | `0.08 µs` / `0.17 µs` | `0` | 对比递归克隆 `Vec` 基线（1,800 次分配）p50 快 1.5×、p99 收紧 3.2× |
| B3/B4 休眠可扩展性（`active = 200`，`sleepers = 0 / 1,000 / 5,000`，`--quick`） | `308 µs` / `301 µs` / `288 µs` | `0` | 平坦 `O(active)` 扩展（`<= 1.00×`） |
| B5 纯强制工作过载（`1,000` Agent，`optional = 0`，`128` 强制项，`--quick`） | `17.0 µs` | `0` | 过载原子保底、状态与队列零损 |
| L5 合成试玩裁判（`playtester`） | 4/4 对照组通过，4/4 变异体全检出 | — | 另含 3/3 相位饥饿、预留活锁与 HTN 故障回退门禁 |
| 20,000 帧高频扰动长跑（`soak20k --ticks 20000`） | `2.79 µs` 前期 -> `1.96 µs` 后期 | `0` | 零延迟漂移、零存储水位泄漏（`24/32` 单位、`6/6` 租约） |

## 隔离的验证与演示工作区

4 个独立工作区位于根 `Cargo.lock` 之外，确保基准、Fuzz 与浏览器依赖绝不污染 4 个发布 crate：

- [`bench/`](bench)：B1–B12 验收基准（`krisix_bench`）、L5 合成试玩裁判（`playtester`）、20k 帧零分配长跑（`soak20k`）与缓存拓扑实验（`cache_topology`）。
- [`shootout/`](shootout)：同裁判对比测试（当前对照手写标量基线；外部生态 crate 适配器在锁定版本前明确标为 `Uncovered`）。
- [`fuzz/`](fuzz)：`KRISIXBN v1`、`KRISIXCP v1` 与有状态内核生命周期的确定性语料与变异 Fuzz。
- [`sandbox/`](sandbox)：中英双语交互式 WASM32 SIMD128 浏览器沙盒（12 人因果战术小队、单兵 IAUS 实时打分拆解、点击投掷威胁信标/切墙、真实 6 帧 Tile-CoW 回滚重演证明与 10,000 单位 RTS 突发）及原生 `ecs_integration` 完整宿主接入示例。

## `v0.1.0` 已知边界

- **增量基线**。Core 与网格都要匹配记录的基线摘要。中继包在这两个增量段之外，还携带完整的战术图、EQS 和规划器集合。
- **恢复对端 `KernelConfig` 匹配**：跨机恢复 `KRISIXCP v1` 时需绑定相同 `CompiledBrain` 哈希及一致的 `KernelConfig` / `MandatoryLimits` 上界。
- **外部 `shootout/` 适配器**：`v0.1.0` 提供透明的手写 Rust 标量基线对照，第三方生态库适配器暂记为 `Uncovered`。

## 许可证

采用 [MIT](LICENSE-MIT) 或 [Apache-2.0](LICENSE-APACHE) 双重许可，可任选其一。
