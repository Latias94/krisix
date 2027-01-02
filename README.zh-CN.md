<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/logo-light.svg">
  <img alt="Krisix" src="docs/assets/logo-dark.svg" width="88">
</picture>

# Krisix

**纯 Rust 打造的确定性 `#![no_std]` 游戏 AI 决策微内核**

跨指令集逐比特一致的决策仲裁、2.5D 影响力场与流场、有界 HTN 规划、5 万级全战人群 AI 以及有界战术前瞻搜索——在回滚网络同步下依然全程开启宽 SIMD、多线程与零分配快照。

[![CI](https://github.com/Latias94/krisix/actions/workflows/ci.yml/badge.svg)](https://github.com/Latias94/krisix/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT%20or%20Apache--2.0-45efb5)](#许可证)
[![Rust](https://img.shields.io/badge/Rust-1.88%2B-ffb454)](Cargo.toml)
[![no_std](https://img.shields.io/badge/no__std-default%20%3D%20%5B%5D-38bdf8)](#cargo-特性开关)
[![WASM](https://img.shields.io/badge/WASM-simd128-7965d6)](#cargo-特性开关)
[![unsafe](https://img.shields.io/badge/unsafe-forbid-10b981)](#工作区架构)

[**交互式 WASM 在线沙盒**](https://latias94.github.io/krisix/) · [**宿主接入最佳实践**](docs/host-integration.zh-CN.md) · [**架构总览与 ADR**](ARCHITECTURE.md) · [**基准性能**](#基准性能与验收) · [**开箱示例**](#开箱可运行示例) · [API 文档](https://docs.rs/krisix)

[English](./README.md) · **简体中文**

</div>

| [战术小队 · 2.5D 危险热力图与 IAUS](crates/krisix/examples/hello_kernel.rs) ([在线试玩 ↗](https://latias94.github.io/krisix/)) | [流场寻路 · 2.5D 攻城与破墙重算](crates/krisix-spatial/examples/spatial_flow_field.rs) |
| :---: | :---: |
| ![12 人战术小队实时采样 2.5D ChunkedGridField 危险热力场，独占 QuotaPool 掩体租约并触发 0b11 双手急救抢占。](docs/assets/gifs/tactical-squad-iaus.gif) | ![2.5D 分片反向 Dijkstra FlowField 经跨层传送门绕行城墙，在 F+1 瞬间切入破口并经 Tile-CoW 零比特回滚复原。](docs/assets/gifs/flow-field-siege.gif) |
| **[人群军团 · F+1 军令与伤亡零页复制](crates/krisix-crowd/examples/crowd_50k_regiments.rs)** | **[联合回滚 · 6 帧 Tile-CoW 零比特重演](sandbox/src/bin/ecs_integration.rs)** ([在线试玩 ↗](https://latias94.github.io/krisix/)) |
| ![6 支 256 人建制军团执行 F+1 冲锋军令，箭雨齐射制造真实分散伤亡且 CrowdPage CoW 复制数为 0。](docs/assets/gifs/crowd-regiments.gif) | ![突发威胁信标导致 BLAKE3 摘要分叉；经原子联合 Tile-CoW 回滚 6 帧并重演原始输入后 32/32 字节完全一致。](docs/assets/gifs/rollback-replay.gif) |

以上四张动图均由 Krisix 确定性运行时直接实时渲染，画面中的 32 字节规范 BLAKE3 摘要均于每帧实测校验。

## 为什么选择 Krisix？

- **回滚期间全程开启 5/5 跨指令集宽 SIMD。** 强制经由 [`verim 0.4`](https://crates.io/crates/verim) 确定性算术（软件次正规数与 `-0.0` 规范化 + 显式 `DeterministicFpGuard`），在 `Scalar4`、`Sse2`、`Avx2`（8 路宽）、`Neon` 与 `Wasm128` 上生成逐比特一致的 BLAKE3 摘要与 Wire v1 检查点，并经由 9 份子系统摘要的物理二进制接力验证。
- **零 `unsafe`、默认空特性 `#![no_std]`、热路径零堆分配。** 6 个发布 crate 全部强制 `#![forbid(unsafe_code)]`；5 个运行时 crate（`krisix`、`krisix-spatial`、`krisix-htn`、`krisix-crowd`、`krisix-search`）默认 `#![no_std]` 且 `default = []`，支持调用方借用切片构造（`from_buffers`）与可选 `alloc`/`std` 托管构造，零 ECS/Tokio/Rayon 绑定，稳态分配严格为 0。
- **实时与回合制双通的单提交 7 阶段流水线（`1..=16` 线程无关）。** `plan_tick -> run_batch -> prepare_commit / publish_commit` 保证任意线程数与逆序归并结果逐位一致，原生提供 24 B 零膨胀 `TargetKey::Positioned`、双池原子 `QuotaBindings` 与 8 模式 `QuotaKeying`（`ByVantageCell` / `ByGroupAndVantageCell`）、宿主驱动 `SlotKey::Group` 组黑板、共享 `CooldownGroupId`、Stage 2 Top-K（`ArgMax`、Q24 确定性 `TopKSoftmax`、单帧 `TopKFallback`）、零拷贝 `ActionWeightOverlay`、`DecisionSet::Only(AgentId)` / `tick_agent`、无状态同步直算，以及 `TraceOff == TraceOn` 追踪与含排名/概率的 `krisix::explain` 决策归因。
- **全 7 运行时对称快照、微秒级 CoW 回滚与宿主对账。** 全部 7 个运行时统一提供 `alloc_snapshot`、`capture`、`prepare_restore`、`publish_restore`、`restore`（Core/Grid/FlowField/Crowd 区分懒摘要 `capture` 与审计 `capture_with_digest`，CoW 运行时提供 fail-closed `recycle`）；可选 `krisix::reconcile` 在仿真摘要外封装 `CallbackEpochTable` 与无阻塞 `EffectDeliveryReconciler`。`CrowdWorld` 分离顶层 `alive_bits`/`sleep_bits` 与 256 单位 `CrowdPage`，支持按团 `CrowdGroupWeightOverlay` 阵型偏置，大规模齐射伤亡触发 **0 次**数据页 CoW 复制（`50,000` 士兵 4 线程 **`2.87 ms`**，恢复仅 **`3.4 µs`**）。
- **Wire v1 协议（`KRISIXBN`、`KRISIXCP`、`KRISIXDL`，段 `schema_version = 1`）。** 支持 `CookedBundle`（`SectionKind` `1..=10` + `100`）、全子系统检查点（含 `HTN_PLANNER_SET`、`SPATIAL_FLOW_FIELD`、`CROWD_STATE`）与 `#![no_std]` 增量帧，内置前置 DoS 上限（`WireLimits::DEFAULT`）、流式 BLAKE3 校验且绝不泄漏物理布局（`FieldLayoutSkew` 无关）。
- **编译器级离线烘焙、声明式 `serde` 编排与热重载（`krisix-cook`）。** 命令式构建器（`BrainBuilder`、`HtnDomainBuilder`、`CrowdConfigBuilder`）与可选 `serde` 声明式 `authoring::BundleDocument` 共享同一套单遍诊断与静态 Lint（`diagnose*`），输出 16 表溯源绑定 `DEBUG_SYMBOLS`、热重载兼容性分级（`classify_*_compatibility` + `Kernel::try_hot_reload_brain`），并通过 `diff_checkpoints` 或 `krisix_diff` CLI 精准定位跨机不同步字段。

## 30 秒快速上手

需要 Rust **1.88+**（Edition 2024）。克隆仓库后可直接运行全部独立示例：

```sh
cargo run -p krisix --features alloc --example hello_kernel
cargo run -p krisix-spatial --features alloc --example spatial_flow_field
cargo run -p krisix-htn --features alloc --example htn_tactical_plan
cargo run -p krisix-crowd --features std --release --example crowd_50k_regiments
cargo run -p krisix-search --features std --example tactical_2ap_search
cargo run -p krisix-cook --all-features --example cook_and_diff
```

在项目中引入 `krisix`（开启 `alloc` 使用托管缓冲）、`krisix-cook` 与 `verim`：

```toml
[dependencies]
krisix = { version = "0.3", features = ["alloc"] }
krisix-cook = "0.3"
verim = "0.4"
```

构建编译态大脑、接入只读 `WorldView` 并运行一帧确定性决策（全部 6 个错误枚举均实现了 `Display` 与 `core::error::Error`，可直接配合 `?` 传播）：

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

> 正在接入自研引擎、Bevy ECS、回滚网络环（`reelback-core`）或全战级万人战场？请阅读单一真源的 [**宿主接入最佳实践指南**](docs/host-integration.zh-CN.md)，涵盖标准帧序、`Kernel::new_shared` / `HtnPlanner::new_shared` `'static` 所有权、Core + HTN 联合提交屏障（`resolve_step_commit_outcome`）、`krisix::reconcile` 回调与副作用对账、热重载兼容性及跨机不同步排查流程。

## 基准性能与验收

### 跨指令集实跑一致性与 9-Digest 物理接力（Wire v1）

由 `FieldLayoutSkew(0)` 发送端真实落盘的 `KRISIXBN` + `KRISIXCP` + `KRISIXDL`（Wire v1，段 `schema_version = 1`）物理包，跨机传输后以 `FieldLayoutSkew(7)` 解码，在第 12 帧恢复、第 16 帧应用增量与第 66 帧续跑三个节点逐一校验全部 **9 份完整 32 字节 BLAKE3 摘要**（Core、Grid、Graph、EQS、FlowField、3×HTN、Crowd，共 **27/27** 项状态摘要 + 3 项文件哈希）：

| 目标平台 | 实跑 SIMD 后端 | 9-Digest 物理接力 | 冻结 `KRISIXCP` v1 前缀 | Core 摘要前缀 | Grid 摘要前缀 |
| --- | --- | --- | --- | --- | --- |
| macOS `aarch64` | `Scalar4`, `Neon` | **27/27 一致** | `f48ad0c1f4415a88` | `9ca559e50fe69812` | `5c69759f6863eab8` |
| `wasm32-wasip1`（`wasmtime -W simd=y`） | `Scalar4`, `Wasm128` | **27/27 一致** | `f48ad0c1f4415a88` | `9ca559e50fe69812` | `5c69759f6863eab8` |
| Windows / Linux `x86_64` | `Scalar4`, `Sse2`, `Avx2`（8 路宽） | *由 CI `relay-emit` / `relay-verify-native` 验证* | `f48ad0c1f4415a88` | `9ca559e50fe69812` | `5c69759f6863eab8` |

### 核心内核、空间场、HTN 与 5 万人人群基准

以下数据均在 Apple M4（macOS `aarch64`，`v0.1.0` 基线 `verim 0.3`，`SimdMode::Auto -> Neon`，开启 `DeterministicFpGuard`）`--release` 下实测，全部工作负载热路径维持 **0 次堆分配**：

| 工作负载 | 线程 | 实测结果 | 关键亮点 / 验收不变量 |
| --- | ---: | --- | --- |
| **B1/B2**：`10,000` 活跃 Agent × 8 动作 × 4 目标 × 4 轴 | 1T | **5.44 / 5.64 ms** *(p50/p99)* | `optimize_scope_action_order` 下 `4.72 ms`；`prepare 282 µs`；`Pruned == Exhaustive` |
| **B1/B2**：`10,000` 活跃 Agent 多核扩展 | 1 / 2 / 4 / 8T | **5.33 / 3.07 / 2.02 / 1.84 ms** | `run_batch` 8 核扩展约 `4×`；任意线程数摘要逐位一致 |
| **B3/B4**：休眠可扩展性（`active = 200`，`sleepers = 0..50k`） | 1T | **107 / 106 / 106 / 107 µs** | 50,000 休眠单位下平坦 `O(active)` 扩展 |
| **B5**：纯强制工作过载（`10k` Agent，`224` 强制项） | 1T | **22.8 µs** | 过载原子保底、状态与队列零损 |
| **B7**：配额争抢（`10k` 竞争者 → `16` 容量池） | 1T | **1.06 / 1.15 ms** *(p50/p99)* | 冻结占用缓存 + 连续拒绝批处理 + 老化防饿死 |
| **B8**：`256 × 256 × 4` 开放 2.5D 网格扩散 | 1T | **300 / 319 µs** *(p50/p99)* | 约 `8.73 亿格/秒`；`Auto (Neon) == Scalar4` 逐位一致 |
| **B11**：有界 HTN（`32` 规划器 × `64` 工作单位/帧） | 1T | **11.3 / 12.0 µs** *(p50/p99)* | 扁平撤销栈切片不变，严格 F+1 可见性 |
| **B12/D5**：`256` Agent 五子系统 8 帧回滚突发 | 1T | **4.53 / 4.63 ms** *(p50/p99)* | 联合捕获 `p99 = 376 µs`，恢复 `p99 = 409 µs`，零比特误差 |
| **B13**：`256 × 256 × 2`（131,072 格）2.5D 攻城 `FlowField` | 1T | **40.9 ms** 求解 / **8.4 µs** 千格批量采样 | 中途 Tile-CoW 恢复 **`105.5 µs`**（懒摘要提速 673×） |
| **B14**：全战人群（`50,000` 士兵 × 4 动作 × 3 轴 + `200` 军团） | 1T / 4T | **4.32 ms** / **2.87 ms** *(min)* | 4 线程 **57 ns/兵**；捕获 **`2.4 µs`**、恢复 **`3.4 µs`**；500 伤亡 **`125.8 µs`**（**0** 页复制） |

### 第三方同裁判对比、配对蒙特卡洛评测、合成裁判与长跑

| 验收套件 | 实测结果 | 基线 / 门禁结论 |
| --- | --- | --- |
| **Shootout Task A**：`10k` Agent × 4 动作 × 4 目标 × 4 轴（`v0.3.0`，Neon） | IAUS `5.13 ms` / Kernel `9.08 ms` *(计时 **0** 分配)* | `emergent 1.9.0`（`3.83 ms`，**100,000** 次分配）与手写标量（`364 µs`，`0` 分配）；100% 精确 `(ActionId, TargetKey)` 一致 + 平局/否决/置换检验 |
| **Shootout Task B**：`256 × 256 × 4` 掩码扩散 + 快照捕获 | `345 µs` 扩散 / **`2.38 µs`** 捕获 *(0 分配)* | 捕获比 `Vec::clone`（`19.4 µs`，8 次分配）快 **8.2×**；峰值 `3.04364` 精确一致 |
| **Shootout Task C**：`200×` 带回溯 HTN 分解 | **`0.12 / 0.21 µs`** *(0 分配)* | 对比递归克隆 `Vec` 基线（`0.17 / 1.42 µs`，1,800 次分配）p99 收紧 **6.8×** |
| **Shootout Task D**：`512` Agent × `64` 帧响应式分层行为（`StateScope` + IAUS） | **`54.3 / 150.1 µs`** *(计时 **0** 分配)* | 比 `bonsai-bt 0.14.0`（`131.8 / 336.3 µs`，**292,864** 次分配）p50 快 **2.4×**；32,768/32,768 动作、冷却与世界结果精确一致 |
| **配对蒙特卡洛平衡评测**（`krisix_eval --pairs 500`，1,000 场 2v2） | **`+0.7800` 净胜差** *(95% CI `[+0.7436, +0.8164]`)* | `lookahead_tt` `890-0-110` 胜 `greedy_1step`（`40,974` TT 命中、`8,301` 截断、`0` 未完成）；镜像自对局 `paired_delta == 0.0` |
| **L5 合成试玩裁判**（`playtester`） | **4/4 对照通过，4/4 变异全检出** | 另含 3/3 相位饥饿、预留活锁与独立 HTN 故障回退裁判门禁 |
| **20k 帧高频扰动长跑**（`soak20k`，100 次 8 帧联合回滚） | `3.17 µs` 前期 → `2.17 µs` 后期 *(0 分配)* | 零延迟漂移、零页池泄漏（`max_pages = 16/16`、`retained = 0`）、逐位一致 |

[验收基准说明](bench/README.md) · [同裁判对比](shootout/README.md) · [Fuzz 语料说明](fuzz/README.md)

## 工作区架构

6 个发布 crate 在 **`v0.3.0`** 同步版本发布，组成最大依赖深度 ≤ **2** 的严格 DAG（由 [`ci/check_boundaries.py`](ci/check_boundaries.py) 强制校验）：

| 深度 | Crate | 职责 | 运行时模式 | MSRV | `unsafe` |
| ---: | --- | --- | --- | ---: | --- |
| 0 | [`krisix`](crates/krisix) | 稳定身份（`GroupId`/`SlotKey::Group`/`CooldownGroupId`/24 B `TargetKey::Positioned`）、规范分数、无状态 SIMD IAUS 与 Top-K（`TopKSoftmax`/`TopKFallback`）、`ActionWeightOverlay`、`DecisionSet`/`tick_agent`、7 阶段 `Kernel`、双池 8 模式 `QuotaKeying`、`explain`、`reconcile`、热重载、快照与 Wire v1 | `#![no_std]`, `default = []` | 1.88 | 禁止 |
| 1 | [`krisix-spatial`](crates/krisix-spatial) | 2.5D 影响力网格（逐层扩散、`clear_layer`、真零 CoW 静态层、`Cylinder` 查询、类型化印记、Tile-CoW）、多目标加权 `FlowField` + `shift_origin` + 正向 `reachable_from_into`、动态边权 CSR 图（`reachable_from_into`）、分片与无状态即时 EQS（`GridCylinder`）及有序预留 | `#![no_std]`, `default = []` | 1.88 | 禁止 |
| 1 | [`krisix-htn`](crates/krisix-htn) | 有界全序 HTN 规划器（扁平撤销栈、方法执行监视器、`resolve_step_commit_outcome`、只读 `preview_plan_into`、`finish_slices`、`HtnTraceSink`、F+1 发布与 `HTN_PLANNER_SET` Wire v1） | `#![no_std]`, `default = []` | 1.88 | 禁止 |
| 1 | [`krisix-crowd`](crates/krisix-crowd) | 1 万–5 万级跨单位 SIMD 人群 AI（`1..=16` 线程）、分离 `alive_bits`/`sleep_bits` + 256 单位 CoW 页、分组步频、`CrowdGroupWeightOverlay`、稳定转换流、指挥官直方图与 F+1 团级军令 | `#![no_std]`, `default = []` | 1.88 | 禁止 |
| 1 | [`krisix-search`](crates/krisix-search) | 非递归、调用者缓冲的有界 Beam、Minimax/Alpha-Beta 与 Expectimax（`ContinueActor` / `OpponentReply` / `Chance`）、PV-safe 确定性置换表（`tree_search_with_tt_into`）、`ActorAction<A>` 多角色播种、有符号定点 `SearchScore`、PV 诊断与 `iaus` Top-K 桥接 | `#![no_std]`, `default = []` | 1.88 | 禁止 |
| 2 | [`krisix-cook`](crates/krisix-cook) | 命令式构建器 + 可选 `serde` 声明式 `authoring::BundleDocument`、多诊断与静态 Lint、`CookedBundle` Wire v1、16 表 `DEBUG_SYMBOLS`、热重载分级与全段 `diff_checkpoints` | `#![no_std]` + `default = ["std"]` | 1.88 | 禁止 |

未发布的 `krisix-oracle` 位于 DAG 之外，使用 7 套零依赖纯标量参考预言机（`m1_ref`、`m2_ref`、`m3_ref`、`flow_ref`、`crowd_ref`、`reachability_ref`、`search_ref`）对全部 6 个发布 crate 做交叉验证。

## Cargo 特性开关

5 个运行时 crate 默认 `default = []`（纯 `#![no_std]`，通过 `from_buffers` 使用调用方借用切片）。开启 `alloc` 可获得托管构造器（`new_owned` / `new_shared`）：

| Crate | 特性 | 默认 | 作用 |
| --- | --- | --- | --- |
| `krisix`、`krisix-spatial`、`krisix-htn`、`krisix-crowd`、`krisix-search` | `alloc` | 关 | 启用 `new_owned` / `new_shared`、托管搜索与快照输出缓冲及托管 Wire v1 解码辅助函数 |
| `krisix`、`krisix-spatial`、`krisix-htn`、`krisix-crowd`、`krisix-search` | `std` | 关 | 自动开启 `alloc` 并透传 `verim/std` 运行时 AVX2 检测（运行时仍保持 `#![no_std]`） |
| `krisix-cook` | `std` | **开** | 包含 `alloc` 并透传标准库支持 |
| `krisix-cook` | `alloc` | 随 `std` | 启用构建器、诊断、打包、`DebugSymbolTable` 与结构化检查点 Diff |
| `krisix-cook` | `spatial`、`htn`、`crowd` | 关 | 各自独立开启空间、HTN 与人群资产烘焙、校验和结构化 Diff |
| `krisix-cook` | `serde` | 关 | 隔离的 `serde` 支持（声明式 `authoring::*Document`、`CookedBundle`、诊断、调试符号、Trace 与 Diff 报告） |

编译 WebAssembly 时指向 `wasm32-unknown-unknown`，若运行环境支持 SIMD128 可附加 `-C target-feature=+simd128`（不开启时 `Scalar4` 产出完全逐比特一致的摘要）。

## 开箱可运行示例

| 示例 | 运行命令 | 演示内容 |
| --- | --- | --- |
| [hello_kernel](crates/krisix/examples/hello_kernel.rs) | `cargo run -p krisix --features alloc --example hello_kernel` | Depth-0 `CompiledBrain::bind`、容量为 1 的 `QuotaPool` 争抢、`Auto` 与 `Scalar4 Exhaustive` 回滚逐位一致 |
| [spatial_flow_field](crates/krisix-spatial/examples/spatial_flow_field.rs) | `cargo run -p krisix-spatial --features alloc --example spatial_flow_field` | 2.5D 危险网格与梯度、带跨层传送门的分片 `FlowField`、破墙重算、`shift_origin`/`set_origin` 与 Tile-CoW 零比特回滚 |
| [htn_tactical_plan](crates/krisix-htn/examples/htn_tactical_plan.rs) | `cargo run -p krisix-htn --features alloc --example htn_tactical_plan` | 复合 HTN 任务分解、方法执行监视器、严格 F+1 可见性、拒收零泄漏、`FeedbackKey` 结算与快照回滚 |
| [crowd_50k_regiments](crates/krisix-crowd/examples/crowd_50k_regiments.rs) | `cargo run -p krisix-crowd --features std --release --example crowd_50k_regiments` | 50,000 士兵 `CrowdWorld`、F+1 团级军令、`CrowdGroupCadence`、`1T == 4T` 多核一致与分散伤亡零页复制证明 |
| [tactical_2ap_search](crates/krisix-search/examples/tactical_2ap_search.rs) | `cargo run -p krisix-search --features std --example tactical_2ap_search` | 2-AP 战棋前瞻搜索：串联 `ContinueActor` 连招（泼油→火箭）、75%/25% `Chance` 期望估值、`OpponentReply` 规避敌方反杀及 PV 明细 |
| [cook_and_diff](crates/krisix-cook/examples/cook_and_diff.rs) | `cargo run -p krisix-cook --all-features --example cook_and_diff` | 多资产 `BrainBuilder` + `CrowdConfigBuilder`、`diagnose_bundle`、`CookedBundle` 往返与结构化 `diff_checkpoints` |
| [authoring_and_hot_reload](crates/krisix-cook/examples/authoring_and_hot_reload.rs) | `cargo run -p krisix-cook --features serde --example authoring_and_hot_reload` | 声明式 `BundleDocument::compile()`、`classify_bundle_compatibility` 与保留槽位状态的在线 `Kernel::try_hot_reload_brain` |
| [ecs_integration](sandbox/src/bin/ecs_integration.rs) | `cargo run --manifest-path sandbox/Cargo.toml --bin ecs_integration` | 四子系统宿主完整闭环（Core + Grid + EQS + HTN）、`krisix::reconcile`、`KRISIXCP` v1 检查点与实时 BLAKE3 校验 |

## 隔离的验证与演示工作区

4 个独立工作区位于根 `Cargo.lock` 之外，确保基准、Fuzz 与浏览器依赖绝不污染 6 个发布 crate：

- [`bench/`](bench)：B1–B14 验收基准（`krisix_bench`）、500 对双边换位蒙特卡洛平衡评测器（`krisix_eval`）、L5 合成试玩裁判（`playtester`）、20,000 帧零分配长跑（`soak20k`）与缓存拓扑实验（`cache_topology`）。
- [`shootout/`](shootout)：同裁判对照手写 Rust 标量基线及锁定版本的第三方库（`emergent = "=1.9.0"`、`bonsai-bt = "=0.14.0"`）的性能评估套件。
- [`fuzz/`](fuzz)：针对 `KRISIXBN`、`KRISIXCP`、`KRISIXDL` Wire v1、checkpoint diff 与有状态内核生命周期的 5 路确定性语料与变异 Fuzz。
- [`sandbox/`](sandbox)：中英双语交互式 WASM32 SIMD128 浏览器沙盒、`ecs_integration` 原生示例与 `krisix_diff` 命令行工具。

## `v0.3.0` 已知边界

- **Wire v1 布局刷新**：`v0.3.0` 保持信封封装 `version = 1` 与分段 `schema_version = 1`，同步刷新 1.0 前 `CORE` 与 16 表 `DEBUG_SYMBOLS` 布局（双池 `QuotaBindings`、`SlotKey::Group` / `KRISIXDL` bit 7、`CooldownGroupId`、`TargetKey::Positioned` tag `4`、`QuotaKeying` tag `6`/`7` 与 `GridCylinder` tag `3`）；从 `v0.2.0` 升级时需重新烘焙资产与检查点。
- **增量基线**：`KRISIXDL` 的 Core 与网格增量要求对端持有匹配的基线摘要；多子系统中继包在两段增量之外同步携带完整的战术图、EQS、流场、规划器集合与人群状态段。
- **恢复对端 `KernelConfig` 一致**：跨机恢复 `KRISIXCP` 时需绑定相同 `CompiledBrain` 哈希及一致的 `KernelConfig` / `MandatoryLimits` 容量上界，确保超载语义一致。
- **外部 `shootout/` 适配器**：`shootout/` 已锁定并实测 `emergent = "=1.9.0"`（Task A）与 `bonsai-bt = "=0.14.0"`（Task D）；`Cranium`、`bevy_stigmergy`、`htn-rs`、`BehaviorTree.CPP` 与 `dogoap` 仍标为 `Uncovered`。

## 文档与贡献

- **交互式 WASM 在线沙盒**：[latias94.github.io/krisix](https://latias94.github.io/krisix/)
- **宿主接入最佳实践**：[English](docs/host-integration.md) · [简体中文](docs/host-integration.zh-CN.md)
- **架构总览与 ADR**：[ARCHITECTURE.md](ARCHITECTURE.md) · [docs/adr/README.md](docs/adr/README.md)
- **版本更新日志**：[CHANGELOG.md](CHANGELOG.md)
- **工作区验证门禁**：提 PR 前请完整运行 [AGENTS.md](AGENTS.md) 中的校验矩阵。

## 许可证

采用 [MIT](LICENSE-MIT) 或 [Apache-2.0](LICENSE-APACHE) 双重许可，可任选其一。
