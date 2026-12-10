# Phase A-2：ExecutionError、CompiledWholeStep::launch 与 DG-06 资源 ID 审计

> 固定上游：`magnitudedev/magnitude@d55e0b301857fac8f44dfac7db367a4d32c02b81`
> 研究分支基线：`phase-a2/dual-guard-unwind-interleaving@75328e3b7302b2d2fe5e960edf9f482497e6bbaf`
> Harness 基线：`phase-a2/ownership-harness@2f350c135e384505e65f639eb1e9e66908f209ba`
> 本报告性质：固定源码静态审计 + 现有 Harness 测试代码审计；没有新增生产补丁，也没有新增 CI 执行。

## 1. ExecutionError 定义与传播

固定源码位置：`inference/seismic/compiler/src/errors.rs`。

`ExecutionError` 是编译器/运行时共享的执行错误分类，不是资源所有权或完成状态证明。当前变体包括：
- `DataCheckFailed`
- `AllocationFailed`
- `AllocationCapacity`
- `DeviceRefused`
- `ConstructionContradiction`
- `SubmissionFailed`
- `SynchronizationFailed`
- `DeviceLost`
- `IssueAndCompletionFailed { issue, completion }`

`IssueAndCompletionFailed` 同时保留 issue 与 terminal-completion 两个错误。其 Display 文本包含两者；但 `std::error::Error::source()` 只返回 `issue`，没有把 `completion` 暴露为标准 source 链的下一层。这是诊断链信息不对称，不改变结构体字段中仍保存两个错误的事实。

CUDA Direct 层的 `submission(DriverError)` 映射规则是：
- `is_device_loss()` → `ExecutionError::DeviceLost`
- 其他 DriverError → `ExecutionError::SubmissionFailed`

`DirectBatch::launch_whole_step_no_sync` 的返回类型进一步区分提交边界：
- Graph Launch 成功前的错误 → `WholeStepLaunchError::NotSubmitted(ExecutionError)`
- Graph Launch 成功后的 event-record / flush Result 错误 → `WholeStepLaunchError::IssuedUnfenced(ExecutionError)`

Runtime CUDA 的错误转换把 `IssueAndCompletionFailed` 映射为 `CallError::Unfenced`，并把 completion 错误作为 fence 错误保留；不能把它降级成普通的已完成错误。

## 2. 生产 CompiledWholeStep::launch 实际路径

固定源码位置：`inference/seismic/runtime/src/native/graph.rs` 的 `CompiledWholeStep` 与 `launch`；`inference/seismic/runtime/src/driver.rs` 的 `WholeStepTracker` / `WholeStepLaunchPermit`；CUDA Direct 层的 `direct.rs`。

生产调用顺序：
1. `tracker.acquire_for_launch(has_writes)`，取得 `WholeStepLaunchPermit`。
2. 取得 `native.order` 锁，并在锁内再次检查 tracker terminal quarantine。
3. 若全局 quarantine epoch 改变，扫描本 compiled step 的 allocation access 列表，拒绝与 quarantined tracker 冲突的资源。
4. 若 Fill epoch 改变，构建 Compute queue 的前置 fences。
5. 调用 `DirectBatch::launch_whole_step_no_sync`。
6. 成功时构造 `NativeSubmission`，将 `Arc::clone(self.retained)` 交给 submission；获取 completion 后调用 `permit.finish_ok(completion, has_writes)`。
7. `NotSubmitted` 时显式 drop permit 并返回普通 `CallError::Execution`。
8. `IssuedUnfenced` 时 forget retained Arc 副本，调用 `permit.quarantine_unfenced(fence)`，返回 `CallError::Unfenced`。

关键边界：生产的 `WholeStepLaunchPermit::finish_ok` 在 completion fence 已成功建立并转交给 NativeSubmission 后递减 encoding；它不等 GPU completion 才结束。GPU completion 期间，`NativeSubmission` 持有 retained aggregate。这与 Harness 中 permit handoff 后由 `WholeStepSubmission` 继续持有 aggregate 的模型方向一致。

## 3. WholeStepLaunchGuard 与生产代码映射结论

`WholeStepLaunchGuard` 当前只存在于 CPU-only Harness：
- `phase-a2/ownership-harness/src/lib.rs`；
- 它同时持有 `WholeStepLaunchPermit`、`BindingLease` 和共享 Phase；
- `Prepared` Drop 可按 NotSubmitted 路径释放；
- `SubmittingUnknown / IssuedUnfenced / FencedInFlight / Uncertain` Drop 会 quarantine permit 与 retained aggregate；
- 只有 `FencedInFlight` 允许 handoff 给 completion owner。

固定上游生产代码中没有同名 `WholeStepLaunchGuard`。生产实现是 `CompiledWholeStep::launch(&self)` 的局部 permit + `self.retained` + DirectBatch Result 分支，不能把 Harness Guard 直接标注为生产已有实现。

### 已确认的 panic/unwind 映射缺口（需进一步做生产级复现）

生产 `WholeStepLaunchPermit::drop` 在 `armed` 时只执行 checked_sub(1) 并唤醒 waiter；它不会像 Harness permit Drop 那样设置 quarantine、保留 tracker 或隔离 retained aggregate。

Direct 层 `launch_whole_step_no_sync` 在 Graph Launch 成功后建立局部 `replayed` Arc，然后用闭包收集 post-launch API 的 `Result`。普通 Result 错误会进入 `IssuedUnfenced` 分支并 quarantine GraphExec；但 Rust panic 不会自动变成该 Result 错误，unwind 会绕过该分支。

因此，若 post-launch 调用在 Graph Launch 已成功后 panic：
- Direct 局部 `replayed` 不会执行显式 `quarantine_execs`；
- `host_gated` 不会执行显式 `mem::forget`；
- 外层生产 permit Drop 只递减 encoding，不进入 terminal quarantine；
- retained aggregate 仍暂时由 `CompiledWholeStep` 的 `self.retained` 持有，但如果 unwind 后调用者释放最后一个 descriptor owner，就不能仅凭当前代码证明该 aggregate 会被永久保留。

这是源码控制流缺口与条件性风险，不是已经复现的 CUDA UAF，也不证明每种 panic 都会导致提前释放。下一步需要把 RAII fail-closed guard 的所有权边界接入生产路径，或用生产集成故障注入证明等价保护。

## 4. DG-06 现有测试究竟证明了什么

固定 Harness Commit 的 `tests/dual_guard.rs::dg_06_backend_unwind_then_caller_unwind_quarantines_exactly_once`：
- 后端资源标记名为 `backend`，调用方资源标记名为 `caller`；
- 两层分别有 drop counter；
- 后端 unwind 后再触发 caller guard Drop；
- 断言 quarantine 长度为 2；
- 断言两个 drop counter 均为 0。

它证明：该测试场景下两层资源均未析构，且 quarantine 中有两个元素。

它**尚未证明**：按资源 ID 的 exactly-once ownership。原因：
- `Mark` 有 `id` 字段，但 DG-06 未读取它（Run #55 已记录该 dead_code warning）；
- `Quarantine` 仅保存 Vec，测试只断言 `len() == 2`；
- 没有按 ID 统计每个资源的 owner 数、retirement 次数、drop 次数；
- 没有断言同一 ID 不会被两个 guard 重复 quarantine，也没有断言不同 ID 不会被错误合并或遗漏。

所以 DG-06 名称中的 “exactly once” 目前是场景级表述，不能作为资源 ID 粒度 exactly-once 的证据。

## 5. DG-06 下一轮最小增强方案

为每个资源建立稳定测试 ID，并由测试专用 Registry/Census 记录事件：
- `Created(id)`
- `Transferred(from, to, id)`
- `Quarantined(owner, id)`
- `Retired(owner, id, outcome)`
- `Dropped(id)`

每个 ID 必须满足：
1. 任意时刻只有一个逻辑 owner，或明确标记为共享 Arc 引用并单独统计 strong-owner 数；
2. 所有权转移必须有唯一 from/to 记录；
3. Uncertain 路径每个 ID 恰好进入一次 quarantine；
4. 同一 ID 不得被重复 quarantine / 重复 retire；
5. Quarantined ID 的 drop 计数必须为 0；
6. NotSubmitted 或有正面 completion evidence 的路径，最终每个 ID 恰好 retire/drop 一次；
7. 注入 backend unwind + caller unwind、handoff 失败、completion query error、重复 Drop 等路径，并逐 ID 对账。

测试断言应基于 Map<ID, Counters/OwnerState>，不能只用总数断言。保留当前总量断言作为辅助不变量。

## 6. 本轮结论分级

- **A：固定上游源码直接证实** — ExecutionError 变体、错误转换、CompiledWholeStep::launch 调用顺序、生产 permit Drop 行为、Direct 层 Result 错误分支。
- **B：Harness 测试代码直接证实** — 当前 DG-06 的两个资源都未析构且进入 quarantine sink；WholeStepLaunchGuard 是 CPU-only 模型。
- **C：待验证** — 生产路径 panic 注入、descriptor 最后一个 owner 的释放时序、CUDA graph 是否仍访问 backing、生产 RAII guard 修复后的端到端验证。

## 7. 固定源码链接

- [ExecutionError 定义与实现](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/compiler/src/errors.rs#L174-L203)
- [ExecutionError Display / source](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/compiler/src/errors.rs#L448-L494)
- [CUDA Direct WholeStep launch](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/direct.rs#L2655-L2755)
- [CompiledWholeStep::launch](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/runtime/src/native/graph.rs#L8652-L8780)
- [Production WholeStepLaunchPermit](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/runtime/src/driver.rs#L441-L635)
- [Harness WholeStepLaunchGuard](https://github.com/czp3200-code/MaxHermes-Magnitude-Research/blob/2f350c135e384505e65f639eb1e9e66908f209ba/phase-a2/ownership-harness/src/lib.rs#L574-L644)
- [DG-06 test](https://github.com/czp3200-code/MaxHermes-Magnitude-Research/blob/2f350c135e384505e65f639eb1e9e66908f209ba/phase-a2/ownership-harness/tests/dual_guard.rs#L132-L149)

## 8. 下一步

1. 实现 DG-06 resource-ID census，并为 DG-07/DG-08 增加相同的逐 ID 所有权断言。
2. 为生产 `CompiledWholeStep::launch` 建立可注入 panic seam，分别覆盖 GraphLaunch 前、GraphLaunch 成功后、done/end Event Record、flush、submission handoff。
3. 将 Harness Guard 与生产 RAII 结构逐字段映射，明确生产 guard 应持有的 GraphExec、retained aggregate、permit 和 completion owner。
4. 在独立研究修复分支提出最小生产补丁；固定上游 Commit 不变。
5. 分开报告 CPU Harness、生产集成测试与 CUDA 实机证据。
