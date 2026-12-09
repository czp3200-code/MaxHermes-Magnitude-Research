# Phase A-2：BindingLease 退休错误与 GraphPool/Event 生命周期闭环审计

> 上游仓库：`magnitudedev/magnitude`
> 固定上游 Commit：`d55e0b301857fac8f44dfac7db367a4d32c02b81`
> 前置研究归档：`e8d71e43fb974bcf6a390da8a712972e1cb52ea9`
> 本报告范围：WholeStep 正常/异常提交的所有权转移、NativeSubmission 退休、BindingLease 回收、GraphExec quarantine、GraphPool pending_drop、EventPool 查询策略。
> 方法：固定 Commit 文件内容逐段核验；未执行 CUDA 实机故障注入。

## 0. 本轮新增结论摘要

本轮沿 `CompiledWholeStep::launch → DirectBatch::launch_whole_step_no_sync → NativeSubmission → RouteSubmission::retire → DirectSubmission::drop` 追踪，确认一个此前报告未闭合的关键边界：

**CUDA DirectSubmission 在 end Event 同步失败时会 quarantine GraphExec，但 NativeSubmission 的 BindingLease 仍会在其 Drop 结束后正常析构。**

其安全性依赖一个更强的语义前提：同步失败必须意味着相关 GPU 工作已经终止。当前实现对所有 `ended()` 错误统一吞掉，而 CUDA 后端又把错误区分为 `DeviceLost` 与一般 `SubmissionFailed`。因此，不能把任意同步错误都视为 GPU 已停止的证明。

这是一个**P0 条件性所有权闭环缺口**：如果出现非 terminal 的同步错误，GraphExec 可能仍被保留，但其 backing allocations / runs / leases 可能被释放。是否存在可实际触发的非 terminal 错误序列，需要 fake-driver 与实机注入验证；本报告不声称已经复现 UAF。

## 1. 固定 Commit 的证据位置

### 1.1 WholeStep launch 和 retained aggregate

文件：`inference/seismic/runtime/src/native/graph.rs`

- `finalize_compiled_whole_step`：约 8216–8251 行。
- `CompiledWholeStep::launch`：约 8689–8768 行。

`finalize_compiled_whole_step` 将以下对象放进一个 `Arc<dyn Any + Send + Sync>`：

1. `Arc<DirectGraph>`
2. `Arc<WholeStepTracker>`
3. `WholeStepGraphReservation`
4. `runs`
5. `binding_leases`

正常 launch 在 `launch_whole_step_no_sync` 成功返回后，将 `Arc::clone(&self.retained)` 传给 `NativeSubmission::from_cuda_direct`。显式 `IssuedUnfenced` 错误路径则 forget retained clone，并调用 `permit.quarantine_unfenced`。

### 1.2 WholeStep Launch Permit 的 unwind 行为

文件：`inference/seismic/runtime/src/driver.rs`

`WholeStepLaunchPermit::Drop` 当前只减少 `state.encoding` 并在归零时唤醒等待者；它不设置 `state.quarantined`，不增加 `GLOBAL_WHOLE_STEP_QUARANTINE_EPOCH`，也不永久保留 tracker。

与之对照，显式 `quarantine_unfenced` 会设置 terminal quarantine、增加全局 epoch、释放 encoding 并 forget tracker clone。

因此，Graph Launch 后发生 Rust unwind、但未走到显式 `IssuedUnfenced` 分支时，tracker 会经普通 Drop 退出 encoding 状态，而不会自动进入 terminal quarantine。该结论是固定源码直接事实。

### 1.3 Backend WholeStep launch 的 panic 窗口

文件：`inference/seismic/backends/cuda/src/direct.rs`

`DirectBatch::launch_whole_step_no_sync`：约 2665–2744 行。

顺序为：

1. 创建 end Event；
2. 若 host-gated，创建 host-gated flight guard 和 done Event；
3. 调用 `GraphExec::launch`；
4. Launch 成功后才创建 `replayed = vec![Arc::clone(&graph.exec)]`；
5. 执行 done Event Record、end Event Record、flush；
6. 只有 post-launch Result 错误分支才调用 `quarantine_execs(replayed)` 和 `mem::forget(host_gated)`；
7. 正常路径通过 `guard.release_when(|| matches!(done.query(), Ok(true)))` 延迟释放 host-gated guard。

该函数没有独立 RAII guard 覆盖 launch 成功到 completion proof 建立之间的 unwind 窗口。Result 错误路径的 quarantine 不会自动覆盖 panic/unwind。

### 1.4 NativeSubmission 的 BindingLease 所有权

文件：`inference/seismic/runtime/src/native/mod.rs`

`NativeSubmission`：约 4094–4135 行。

- `from_cuda_direct` 将 retained aggregate 放入 `BindingLease`。
- `NativeSubmission::drop` 先调用 `self.route.retire()`。
- 字段 `_lease` 在结构体析构结束时自然析构；没有自定义 `Drop` 将其自动转入 quarantine。
- `BindingLease::quarantine(self)` 存在于 `graph_replays.rs`，但 WholeStep 的正常 `NativeSubmission::drop` 并不调用它。

这意味着 lease 安全依赖 `route.retire()` 对完成状态的判断正确。

### 1.5 DeviceCompletion::retire 的错误语义

文件：`inference/seismic/runtime/src/completion.rs`

`DeviceCompletion::retire` 默认实现：

```rust
fn retire(&self) {
    match self.ended() {
        Ok(()) | Err(_) => {}
    }
}
```

注释规定：工作结束时要么完成，要么 fault；fault 也意味着设备不再执行该工作，所以释放资源只需等待其 end。

但实现将所有 `Err` 合并处理。它没有区分：

- 已证明执行终止的 device/context fault；
- 不能证明执行终止的其他 driver/API/context 错误。

因此，注释中的“fault 已结束”前提必须由各后端的错误映射严格保证，不能仅由 `Result::Err` 推导。

### 1.6 CUDA DirectSubmission Drop 的行为

文件：`inference/seismic/backends/cuda/src/direct.rs`

- `DirectSubmission`：约 2885–2898 行。
- `DirectSubmission::drop`：约 2987–3015 行。
- `GraphExecOwner`：约 1489–1515 行。

若 end Event 尚未标记完成，Drop 会尝试 `end.synchronize()`：

- 成功：释放 Event，并允许 replayed GraphExec Arc 正常析构；
- 失败：将 `replayed` 移入进程级 `QUARANTINED_EXECS`；
- 但该 quarantine 只持有 `Arc<GraphExecOwner>`，不持有 WholeStep retained aggregate 中的 runs / bound allocations / BindingLease。

`GraphExecOwner` 自身持有 `_retained_owners`（external-op module owners），但它不是 WholeStep 的 backing-allocation lease。

### 1.7 CUDA 错误映射

文件：`inference/seismic/backends/cuda/src/direct.rs`

`submission(DriverError)` 仅在 `error.is_device_loss()` 时映射为 `ExecutionError::DeviceLost`，其他错误映射为 `ExecutionError::SubmissionFailed`。

文件：`inference/seismic/backends/cuda/src/driver.rs`

- `DriverError::is_device_loss`：约 447–457 行。
- `DriverError::is_busy`：约 460–466 行。
- `classify_query_status`：约 1307–1318 行。
- `Event::synchronize` / `Event::query`：约 1390–1430 行。

`is_device_loss` 使用显式错误码集合；`is_busy` 与 device-loss 在 code 46 上重叠。一般 `SubmissionFailed` 并不自动具有“设备已停止执行”的语义。

## 2. 新发现：GraphExec quarantine 与 BindingLease quarantine 不对称

### 2.1 已证实控制流

当 `NativeSubmission` Drop 时：

1. 调用 `RouteSubmission::retire()`；
2. `retire()` 调用 `ended()`；
3. `ended()` 返回 Err 时，默认 `retire()` 忽略错误；
4. CUDA `DirectSubmission::drop` 若 Event synchronize 失败，会 quarantine GraphExec；
5. `NativeSubmission` 的 `_lease` 随后自然析构；
6. 该 WholeStep retained aggregate 中的 runs、BindingLease 集合、Reservation、Tracker 等可能被释放。

### 2.2 为什么这是条件性 P0

若同步错误确实表示 CUDA context/device 已 fault 且相关工作不再执行，则释放 backing lease 是安全的，尽管 GraphExec quarantine 可能属于额外保守保留。

若同步错误只是 driver/API/context 层面的失败，无法证明设备工作已终止，则第 5 步可能在 GPU 仍访问资源时释放 backing storage。

因此，真正缺失的不是“再多保留一个 GraphExec”，而是统一的**资源退休判定**：

- `Completed`：有明确完成证明；
- `TerminalFault`：有明确终止证明，可安全退休资源，但必须把 fault 传播给 submitter；
- `Uncertain`：既无完成证明，也无终止证明，必须同时 quarantine GraphExec 与完整 BindingLease/backing aggregate。

任何无法归类的错误都必须进入 `Uncertain`，不能默认等同于 `TerminalFault`。

### 2.3 修复方向

建议将当前 `Result<(), ExecutionError>` 退休语义提升为显式分类结果，例如：

```rust
enum Retirement {
    Completed,
    TerminalFault(ExecutionError),
    Uncertain(ExecutionError),
}
```

具体类型可按项目风格调整，核心是不要把所有 Err 折叠成“已结束”。

同时：

1. 让 CUDA completion 适配层提供明确的 terminal-fault 分类；
2. `NativeSubmission::drop` 在 `Uncertain` 时将整个 `BindingLease` 转入 quarantine，而不是只依赖 DirectSubmission quarantine GraphExec；
3. 对 `TerminalFault` 释放 backing lease 前，必须有可审计的 CUDA 语义依据；
4. 统一 DirectBatch / WholeStep / 普通 DirectSubmission 的资源退休策略；
5. quarantine 容器应按 device/context 分组并记录原因，便于诊断和 context teardown 回收。

## 3. Panic-Safe Ownership Guard：双层 Guard 才能闭环

单独在 `CompiledWholeStep::launch` 外包一个 tracker guard 不够，因为 backend 内部持有 host-gated flight guard，而 GraphExec replay 引用也在 launch 成功后才创建。

建议拆成两层：

### 3.1 Backend IssuedWholeStepGuard

在调用 `cuGraphLaunch` 前建立，至少持有：

- GraphExecOwner 强引用；
- host-gated flight guard（若有）；
- launched 状态；
- completion-proof 状态。

状态转移：

- `Prepared`：尚未 launch，普通 Drop 可释放；
- `IssuedUnproven`：launch 已成功、无 completion proof；unwind 必须 quarantine GraphExec 并永久保留 host-gated permit；
- `Proven`：end Event 已成功记录且 flush 成功；显式 disarm 并转移给 DirectSubmission。

注意：end Event Record 成功只是建立了 stream-order completion marker，不代表事件已经完成；它可作为异步 completion proof 的句柄，但资源仍需由 DirectSubmission 持有直到 query/synchronize 得到完成或 terminal fault。

### 3.2 Caller WholeStepPanicGuard

在进入 backend 前建立，持有：

- `Arc<retained>`；
- WholeStepLaunchPermit；
- 已提交状态。

unwind 且 launch 状态未知/已提交时：

- tracker 进入 terminal quarantine（或更保守的 uncertain quarantine）；
- retained aggregate 进入完整 lease quarantine；
- 不能只让 `WholeStepLaunchPermit::drop` 减少 encoding。

NotSubmitted 正常返回时显式 disarm；正常成功时把 retained 转交给 NativeSubmission；IssuedUnfenced 正常返回时复用已有 quarantine 流程，避免重复登记。

Guard 的 Drop 实现必须避免在 unwind 中再次 panic；锁获取和计数不变量应设计成不会触发第二次 panic/abort。

## 4. GraphPool eviction 与 pending_drop

文件：`inference/seismic/runtime/src/native/graph_replays.rs`

- `TakenGraphs::drop`：约 110 行附近，归还 checked_out 计数。
- `evict_until`：约 1404–1450 行。
- `take_idle_drops`：约 1294–1309 行。
- `partition_ready_drops`：约 1316–1328 行。
- `fit_to`：约 1145–1155 行。

已确认：

1. eviction 不选择 `checked_out != 0` 的实例；
2. 不淘汰被 pin 的实例；
3. 按保护度、最近使用时间和 identity 选择 victim；
4. CUDA 的 `updates_in_flight() == false`，被淘汰但仍在 flight 的实例进入 `pending_drop`；
5. 只有 `idle() == Ok(true)` 才会从 pending_drop 移出并析构；
6. `idle()` 返回 Err 会被 `unwrap_or(false)` 处理，继续留在 pending_drop。

结论：pending_drop 对 query error 是 fail-closed，不会因查询错误直接销毁 GraphExec；代价是 terminal fault 或永久 query failure 可能使实例一直滞留到 Replays/Device teardown。该路径表现为保守保留/潜在资源滞留，而不是提前释放。

需要继续验证：Device/context teardown 是否确定释放 pending_drop，及 teardown 时 GraphExec::drop 在 context 已失效情况下如何处理 destroy 失败。

## 5. EventPool 状态

文件：`inference/seismic/backends/cuda/src/executor.rs`

- `PooledEvent::drop` 将 Event 交给 `release_stream_sync`；
- `release_stream_sync` 对 query 结果使用 `unwrap_or(false)`；
- `Ok(true)` 才进入 ready；
- `Ok(false)` 或 Err 都进入 in_flight；
- acquire 扫描 in_flight 时同样只有 `Ok(true)` 才回收；
- overflow Event 在 host-gated flight 存在时进入 deferred_destroy。

这条 EventPool 回收路径是 fail-closed：query error 不会把 Event 直接放回 ready。

但必须区分：
- Event 句柄不被复用；
- GraphExec 不被销毁；
- backing allocation 不被释放。

它们是三种不同资源。EventPool 的 fail-closed 不能代替 BindingLease quarantine。

## 6. CUDA 异步错误传播的分类边界

固定 Commit 的 `classify_query_status` 将：
- CUDA_SUCCESS → `Ok(true)`；
- CUDA_ERROR_NOT_READY → `Ok(false)`；
- 其他错误 → Err。

`Event::query` 与 `Stream::query` 对 Err 再经 `Driver::check` 映射为 DriverError。CUDA Driver API 允许某些查询/同步接口报告先前异步 launch 错误，因此 query Err 不能当作 NOT_READY，也不能不经分类就当作 completion proof。

现有路径策略：

- EventPool：Err → 未完成（保守保留）；
- GraphPool pending_drop：Err → 非 idle（保守保留）；
- WholeStep host-gated done query：`matches!(Ok(true))`，Err → 不释放 permit；
- 动态 DirectBatch host-gated done query：前置研究已发现 `unwrap_or(true)`，Err → 视为完成。该不一致仍需按具体错误码与 host-gate 安全语义审计。

错误码分类必须覆盖至少：
- NOT_READY；
- ILLEGAL_ADDRESS / ASSERT / ILLEGAL_INSTRUCTION / LAUNCH_FAILED / LAUNCH_TIMEOUT 等 terminal device fault；
- DEVICE_UNAVAILABLE（当前 `is_busy` 与 `is_device_loss` 同时包含 code 46）；
- INVALID_CONTEXT / DEINITIALIZED；
- INVALID_HANDLE / INVALID_VALUE；
- OUT_OF_MEMORY；
- 其他未知 driver errors。

对每个错误码，分别判断：是否证明 GPU work 终止、是否允许释放 backing storage、是否允许复用 Event、是否允许销毁 GraphExec、是否允许解除 host-gated permit。不能用一个 `is_device_loss()` bool 直接回答所有资源问题。

## 7. 故障注入与修复验证矩阵

当前 `CompiledWholeStep::fail_next_event_record` 只注入 post-launch Result 错误，不能模拟 Rust unwind。应增加仅测试可用的 panic 阶段注入。

| 注入点 | 预期状态 | 断言 |
|---|---|---|
| Graph Launch 前 panic | Prepared / NotSubmitted | 不 quarantine；reservation 与 permit 正常释放 |
| Graph Launch 成功后立即 panic | IssuedUnproven | GraphExec、retained、tracker、host-gate 均被隔离 |
| done Event Record 后 panic | IssuedUnproven | Event 不被复用；backing 不释放 |
| end Event Record 后、flush 前 panic | IssuedUnproven | Event 记录不等于已经完成；仍需保留全部资源 |
| flush 返回 NOT_READY | Submitted/InFlight | 不误判为错误或完成 |
| flush 返回 terminal device fault | TerminalFault 或 Uncertain（按 API 语义） | 资源释放必须依据明确分类 |
| end Event synchronize 返回 terminal fault | TerminalFault | 错误传播；确认该 fault 的终止语义后方可释放 backing |
| end Event synchronize 返回一般 SubmissionFailed | Uncertain | GraphExec + BindingLease 一起 quarantine |
| Event query 返回 NOT_READY | InFlight | 不回 ready、不销毁 Graph、不释放 backing |
| Event query 返回异步错误 | TerminalFault/Uncertain | 不把 Err 直接转换为完成 |
| GraphPool idle query 返回 Err | PendingDrop | 不析构、不复用；记录错误与滞留原因 |
| CompiledWholeStep unwind 后被释放 | Quarantined | Weak backing、module owner、reservation、tracker 的存活符合策略 |
| Device/context teardown | Teardown | 所有 quarantine/pending_drop 的最终释放边界可证明 |

### 测试分层

1. **CPU-only RAII/unwind**：用 Arc/Weak、Drop 计数和 catch_unwind 验证 guard 状态机与 backing 生命周期。
2. **Fake CUDA Driver**：对 launch / event record / query / synchronize / flush 注入逐个错误码；验证分类结果与资源计数。
3. **真实 GPU**：在 RTX 3090 Ti 上验证异步 kernel fault、host-gated parked graph、completion event 和同步错误。
4. **Teardown**：验证 context/device 退出后 quarantine 与 pending_drop 不会永久持有无法释放的资源，或明确记录不可回收边界。

CPU-only 测试只能证明 Rust 所有权和状态转移，不能证明真实 CUDA 错误码的终止语义。

## 8. 结论分级

### A：固定 Commit 源码直接证实

- WholeStep retained aggregate 包含 GraphExec、Tracker、Reservation、runs 和 BindingLease 集合。
- 正常成功路径把 retained 放入 NativeSubmission 的 BindingLease。
- NativeSubmission Drop 先 retire route，再自然析构 BindingLease。
- DeviceCompletion::retire 将 ended() 的所有 Err 忽略。
- CUDA DirectSubmission Drop 在 end synchronize 失败时 quarantine GraphExec。
- QUARANTINED_EXECS 只持有 GraphExecOwner；WholeStep backing aggregate 位于另一条 BindingLease 所有权链。
- CUDA 一般 driver error 映射为 SubmissionFailed，device-loss 错误映射为 DeviceLost。
- WholeStepLaunchPermit 普通 Drop 只减少 encoding，不进入 quarantine。
- WholeStep backend 没有覆盖 launch 成功到 completion proof 建立窗口的 panic 专用 RAII guard。
- GraphPool pending_drop 与 EventPool 对 query Err 都采取 fail-closed 保留策略。

### B：跨文件控制流推断

- 若 CUDA end Event synchronize 返回无法证明 work 终止的一般错误，NativeSubmission 仍可能释放 BindingLease，而 DirectSubmission 只保留 GraphExec；这构成 backing storage 可能早于 GPU work 释放的 P0 条件性风险。
- WholeStep launch panic 可能绕过显式 quarantine 分支，普通 permit Drop 让 tracker 恢复可继续编码状态；若 descriptor 随后释放，retained aggregate 也可能释放。
- GraphPool pending_drop 对永久 query error 可能长期滞留实例。

### C：待实验 / 待 API 语义核验

- 哪些具体 CUDA synchronize/query 错误码能严格证明相关 work 已终止；
- 是否存在非 terminal 错误导致上述 BindingLease/GraphExec 不对称；
- 实际 UAF、module unload race 或 host-gate deadlock 能否复现；
- terminal context fault 后 GraphPool pending_drop 的最终回收行为；
- context teardown 时 Event / GraphExec destroy 失败的实际后果。

## 9. 下一轮工作

1. 建立 CUDA 错误码 × 资源退休许可矩阵，核验 Driver API 对每类错误的终止语义。
2. 追踪 `GraphExecOwner`、`DirectGraph`、external-op owner 与 backing Allocation 的完整引用关系。
3. 为 BindingLease 引入可审计的 Completed / TerminalFault / Uncertain 退休协议。
4. 设计并实现双层 panic-safe guard 的最小测试补丁（仅研究分支，不修改上游）。
5. 为 GraphPool pending_drop 和 EventPool in_flight 增加 fault reason / teardown 观测，验证最终清理边界。
6. 将动态 DirectBatch 的 `unwrap_or(true)` 与 WholeStep 的 `Ok(true)` 策略差异纳入统一错误语义审计。

---

本报告只记录固定 Commit 可证实的控制流、跨文件推断和待验证实验，不声称已复现真实 CUDA UAF、死锁或驱动故障。
