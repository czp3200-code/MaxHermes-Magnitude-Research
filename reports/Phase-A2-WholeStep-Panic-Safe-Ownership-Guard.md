# Phase A-2：WholeStep Panic-Safe Ownership Guard 与 GraphPool/Event 状态审计（阶段性）

> 上游仓库：`magnitudedev/magnitude`
> 固定上游 Commit：`d55e0b301857fac8f44dfac7db367a4d32c02b81`
> 前置研究归档：`f63c2737ccbfcfe3cb6fcd289dd04cd207aebee5`
> 本报告：固定 Commit 源码静态审计 + NVIDIA CUDA Driver API 文档核验。
> 未执行真实 GPU panic / driver fault injection；所有实验项均明确标为待验证。

## 0. 本轮重要修正

前一轮报告根据 GitHub 代码搜索，没有找到 `launch_whole_step_no_sync` 的内部调用者。本轮直接读取固定 Commit 的 `runtime/src/native/graph.rs` 后，发现该结论不完整：

**固定 Commit 中存在明确的内部调用者：`CompiledWholeStep::launch`。**

调用点位于 `inference/seismic/runtime/src/native/graph.rs`，约 8690–8758 行；它直接调用 `DirectBatch::launch_whole_step_no_sync`。

必须区分两条路径：

1. 动态 WholeStep：`native::cuda::issue_whole_sequence` → `batch.replay(graph)` → `commit_no_sync / abandon_no_sync`。
2. 预编译 WholeStep：`CompiledWholeStep::launch` → `launch_whole_step_no_sync` → `NativeSubmission::from_cuda_direct`。

此前“未找到调用者”只反映了搜索结果，不是完整调用图证明。此处正式修正。

## 1. 预编译 WholeStep 的正常所有权闭环

### 1.1 编译阶段

`native/graph.rs` 的 `compile_whole_step` / `compile_whole_step_dag`：

1. 计算精确 `GraphCensus`。
2. 调用 `GraphHold::try_reserve_whole_step(required_census)`。
3. 获得 `WholeStepGraphReservation`，防止同一私有 GraphHold 被并发超额借用。
4. 调用 CUDA 编译入口，生成 `DirectGraph`。
5. `finalize_compiled_whole_step` 创建 `retained` Arc，内容包括：
   - DirectGraph；
   - WholeStepTracker；
   - WholeStepGraphReservation；
   - runs；
   - binding_leases。

所以 GraphHold reservation、GraphExec、外部 module owner、runs 与 binding leases 最终进入同一 completion/descriptor ownership aggregate。

### 1.2 正常 launch

`CompiledWholeStep::launch` 顺序：

1. `WholeStepTracker::acquire_for_launch`。
2. 获取 native submission order lock。
3. 检查 tracker terminal quarantine。
4. 检查共享 allocation 的 global quarantine epoch。
5. 检查 Fill queue fences。
6. 调用 `launch_whole_step_no_sync`。
7. 成功时通过 `NativeSubmission::from_cuda_direct` 将 `retained` 放入 BindingLease。
8. `permit.finish_ok(completion, has_writes)`，登记 completion 并释放 encoding permit。

这条正常路径的资源所有权转移是明确的。

### 1.3 IssuedUnfenced 错误路径

`CompiledWholeStep::launch` 在收到 `WholeStepLaunchError::IssuedUnfenced` 后：

- `mem::forget(Arc::clone(&self.retained))`；
- `permit.quarantine_unfenced(fence.clone())`；
- 返回 `CallError::Unfenced`。

这会永久保留：
- GraphExec / DirectGraph；
- GraphExecOwner 中的 retained module owners；
- WholeStepGraphReservation；
- runs / backing allocations / binding leases；
- whole-step tracker。

tracker 进入 terminal quarantine，阻止后续冲突 host access、Fill ordering 和再次 launch。这里是显式错误路径的安全闭环。

## 2. P0：预编译 WholeStep 的 panic/unwind 缺口

### 2.1 已证实的代码事实

`launch_whole_step_no_sync` 在 `cuGraphLaunch` 成功后：

- 创建局部 `replayed = vec![Arc::clone(&graph.exec)]`；
- 创建局部 host-gated flight permit（若 graph host-gated）；
- 执行 done Event Record、end Event Record、Flush；
- 只有 post-launch 操作正常返回 `Err` 时，才执行 `quarantine_execs(replayed)` 和 `mem::forget(host_gated)`。

该函数没有一个独立 RAII guard，能在 Rust unwind 时自动把“已提交但无 completion proof”的状态转为 quarantine。

### 2.2 上层 tracker 的 unwind 行为

`WholeStepLaunchPermit::Drop` 当前只：

- 将 `encoding` 减一；
- 必要时唤醒等待者。

它不会自动设置 `state.quarantined`，不会递增 global quarantine epoch，也不会永久保留 tracker。

只有显式调用 `quarantine_unfenced` 才会执行上述操作。

### 2.3 条件性故障链

如果 panic 发生在 Graph Launch 已成功之后、正常成功/错误分支完成之前：

1. 后端局部 replayed Arc 按普通 Drop 处理，而不是进入 `QUARANTINED_EXECS`。
2. 局部 host-gated guard 按普通 Drop 处理，而不是 `mem::forget`。
3. 上层 WholeStepLaunchPermit unwind Drop 只减少 encoding，不会把 tracker 置为 terminal quarantine。
4. 若调用方 catch_unwind 后释放 CompiledWholeStep，`retained` aggregate 可能被释放，其中包含 reservation、runs、binding leases。
5. 之后共享 allocation 的 host / Fill 操作可能没有看到这次 panic 对应的 terminal quarantine。

这是**控制流层面已经成立的 panic-safety 缺口**；是否在特定 GPU/驱动状态下表现为实际 UAF、module unload race 或 host-gate deadlock，仍需故障注入验证。

### 2.4 与 DirectBatch::end 的区别

动态 WholeStep 的 `DirectBatch::end(sync_on_error)` 已经对 Result 错误进行显式分支：

- `sync_on_error == false`：forget host-gated guard，quarantine replayed GraphExec；
- 同步成功：允许释放 host-gated guard；
- 同步失败：forget host-gated guard，quarantine replayed GraphExec。

但这并不能覆盖 Rust panic，因为显式 Result 分支不会在 unwind 时自动执行。

## 3. GraphPool eviction：已确认的保护层

固定版本 `runtime/src/native/graph_replays.rs`：

- `TakenGraphs` RAII checkout；
- `checked_out` 阻止 lookup→issue 窗口内被驱逐；
- `pinned` 保留仍被活跃 GraphHold / flight 预算要求的图；
- `evict_until` 按 `(protection > 0, used, identity)` 选择 victim；
- `pending_drop` 延迟尚未 idle 的图；
- `take_idle_drops` 仅在 `idle() == Ok(true)` 时回收；
- `idle()` 返回 Err 时通过 `unwrap_or(false)` 保守保留。

`DirectBatch::replay` 在 Graph Launch 成功后，会将 GraphExec Arc 加入 `self.replayed`，并在记录 `graph.launched` Event 前 arm BatchFence。正常提交后该 Arc 进入 DirectSubmission；DirectSubmission Drop 在 completion synchronize 失败时 quarantine GraphExec。

### GraphPool 账本的修正

固定版本 `backends/cuda/src/graph_cost.rs` 明确说明：

- CUDA 销毁 Graph 后，驱动保留的 Graph memory 可供后续实例复用；
- `GraphPool::dropped` 只减少 live census；
- `peak_bytes` 与 context-lifetime ledger charge 不因单个 Graph eviction 而释放；
- 账本高水位在 CUDA Context Drop 时解除。

所以 live census 下降不等于底层 GPU driver memory 已归还，也不能单独作为提前释放证据。

## 4. Event 状态与异步错误传播

### 4.1 EventPool 的保守行为

`backends/cuda/src/executor.rs`：

- PooledEvent Drop 时进入 `release_stream_sync`；
- `event.query().unwrap_or(false)`：query 失败按未完成处理，进入 `in_flight`；
- 后续 acquire 扫描 in_flight 时同样只有 `Ok(true)` 才回到 ready；
- query error 不会直接使事件被复用。

这是 fail-closed 的 EventPool 回收策略。

### 4.2 需要重点审计的不一致

动态 `DirectBatch::replay` 的 host-gated permit 延迟释放使用：

`done.query().unwrap_or(true)`

即 query 错误按完成处理。

而专用 `launch_whole_step_no_sync` 使用：

`matches!(done.query(), Ok(true))`

query 错误按未完成处理。

两条路径策略不一致。现阶段将其列为 P1 审计点，不能仅凭代码推断为 bug：必须结合 CUDA 异步错误码，确定 query 错误时 GPU work 是否已终止，以及 MemoryGate permit 是否可以安全退休。

### 4.3 NVIDIA Driver API 核验

NVIDIA CUDA Driver API 文档对 `cuEventRecord`、`cuEventQuery`、`cuStreamQuery`、`cuGraphExecDestroy` 等接口提示：它们可能返回先前异步 launch 的错误。

因此：
- Event Record 返回错误不一定意味着错误只发生在本次 Event Record；
- Query 返回错误不能直接等价为普通 NOT_READY；
- 必须区分操作自身参数/句柄错误、前序异步 kernel fault、context/device loss；
- 不能仅凭任意同步 API 返回 Err 就声称 GPU 工作仍在执行，也不能把任意 Err 当作完成证明。

官方参考：
- https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__EVENT.html
- https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__STREAM.html
- https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__GRAPH.html

### 4.4 固定 Commit 的查询错误分类

进一步读取 `backends/cuda/src/driver.rs`：

- `classify_query_status`：0 → `Ok(true)`；`CUDA_ERROR_NOT_READY` → `Ok(false)`；其他任何代码 → `Err(code)`。
- `Driver::check` 只把非零返回码包装成 `DriverError`，不会判断该错误来自当前 API，还是 NVIDIA 文档所说的先前异步 launch。
- `DriverError::is_device_loss` 使用显式错误码集合（包括 illegal address、launch timeout/failed、assert、illegal instruction 等）。
- `is_busy` 也把 code 46（DEVICE_UNAVAILABLE）列为 busy，而 `is_device_loss` 同时包含 code 46；两者不是互斥分类，不能直接拿一个 bool 当作资源安全判据。
- `Event::Drop` 在成功进入 Context 时调用 event destroy；`GraphExec::Drop` 会进入 `changing_memory()` 后调用 graph exec destroy。

因此，后续必须逐错误码定义三态结果，而不是简单二态“成功/失败”：

1. **Completed**：有明确 completion proof。
2. **TerminalFault**：有明确证据表明该 context/device 的相关执行已终止。
3. **Uncertain**：既没有完成证明，也不能证明执行已终止；必须保留资源与 host-gated permit。

特别要验证 code 46 的 busy/device-loss 双重归类，以及异步执行错误如何影响 `cuEventQuery`、`cuStreamQuery` 与 `cuStreamSynchronize` 的资源安全决策。

## 5. 故障注入设计

现有 `CompiledWholeStep::fail_next_event_record` 是 Result 错误注入，不是 Rust panic 注入；`FAIL_AFTER_PUBLICATION` 是提交发布后的 unwind 测试，也不能覆盖 Graph Launch 与 completion record 之间的窗口。

建议新增仅测试可用的阶段化故障注入：

| 注入点 | 状态 | 需要验证 |
|---|---|---|
| Graph Launch 前 | NotSubmitted | reservation / permit 正常释放 |
| Graph Launch 成功后立即 panic | IssuedUnfenced | GraphExec、host permit、tracker、backing 全部隔离 |
| done Event Record 后 panic | IssuedUnfenced | Event 不误回 ready；host permit 不提前退休 |
| end Event Record 后、Flush 前 panic | IssuedUnfenced | 不能把 Event Record 成功误当作 GPU 完成 |
| Flush 返回异步错误 | 不确定 | 错误分类、quarantine 与 tracker terminal state |
| Event Query 返回 NOT_READY | InFlight | 不回池、不回收 Graph |
| Event Query 返回异步错误 | Fault/Uncertain | 不得错误复用；验证 host-gate permit 策略 |
| Stream Synchronize 返回 device/context error | Uncertain/Fault | 不释放 backing/module owner，直到有可靠终止证明 |
| GraphPool eviction 时 idle query 错误 | PendingDrop | Graph 不被销毁或复用 |
| CompiledWholeStep panic 后 descriptor Drop | Unfenced | Weak backing、module owner、reservation、tracker 仍存活 |

测试分层：
1. CPU-only unwind 测试：验证 RAII 状态机、tracker quarantine、Arc/Weak 生命周期。
2. CUDA fake-driver 层：逐个注入 launch / record / query / sync / flush 返回码。
3. RTX 3090 Ti 实机：验证 host-gated parked graph、异步 kernel fault、真实 completion。
4. Context teardown：验证 quarantine 资源最终释放边界。

## 6. 最小修复方向（研究建议，尚未修改上游）

### P0-A：后端引入 IssuedWholeStepGuard

Guard 至少持有：
- GraphExec Arc；
- host-gated flight permit；
- backing/retained lease；
- launched 状态；
- completion 已可靠建立状态。

若 unwind 时 launched=true 且无可靠 completion proof：
- quarantine GraphExec；
- forget host-gated permit；
- 永久保留 backing lease；
- 不调用可能阻塞在 start_gate 的 stream synchronize。

成功时显式 disarm 并转移到 DirectSubmission。

### P0-B：上层 WholeStepLaunchPermit 增加 panic-safe 状态

在调用后端入口之前进入“结果未知、按可能已提交处理”的状态：
- 正常返回 NotSubmitted：显式取消该保守状态；
- 正常返回成功：finish_ok；
- 正常返回 IssuedUnfenced：quarantine_unfenced；
- unwind：默认 terminal quarantine，避免 Drop 仅减少 encoding。

同时让上层 panic guard 持有 `Arc<retained>`，unwind 时保守保留整个 aggregate。

### P1：统一 host-gated Event Query 语义

明确 `unwrap_or(true)` 与 `matches!(Ok(true))` 的不同意图。除非驱动错误分类能够证明错误代表工作已终止，否则 permit 退休应采用 fail-closed 策略。

## 7. 当前结论分级

### A：固定 Commit 源码直接证实
- `CompiledWholeStep::launch` 是 `launch_whole_step_no_sync` 的内部调用者。
- WholeStep 正常成功路径将 retained aggregate 转入 NativeSubmission BindingLease。
- IssuedUnfenced 路径永久保留 retained aggregate 并 quarantine tracker。
- WholeStepLaunchPermit 的普通 Drop 只减少 encoding，不设置 quarantine。
- 后端专用 launch 函数没有 panic 专用 RAII quarantine guard。
- GraphPool eviction 有 checkout / pinned / pending_drop / idle 多层保护。
- GraphPool CUDA ledger 采用 context-lifetime high-water mark。
- EventPool query 错误不会把 in-flight event 直接放回 ready。
- 动态 replay host permit query-error 策略与专用 WholeStep 路径不同。

### B：跨文件控制流推断
- Graph Launch 后 panic 可绕过显式 IssuedUnfenced 分支。
- unwind 可能让 tracker 从 encoding 状态恢复为可用，但没有进入 terminal quarantine。
- 若 descriptor 随后释放，retained backing 与 reservation 可能一起释放。
- host-gated guard 的普通 Drop 可能使 MemoryGate 过早认为 flight 已退休。

### C：待实验
- 真实 CUDA 错误码下 Graph 是否仍可能执行；
- query error 是否代表异步工作终止；
- host-gated panic 是否造成实际阻塞或 driver context-lock 风险；
- module unload / backing release 是否能在实机复现竞态；
- GraphPool pending_drop 在 context fault 后的最终清理行为。

## 8. 下一步

1. 完整追踪 `CompiledWholeStep`、`WholeStepTracker`、`WholeStepGraphReservation` 与 BindingLease 的 Drop 顺序。
2. 对比动态 `issue_whole_sequence` 与预编译 `CompiledWholeStep::launch` 两条路径的 panic 保护差异。
3. 逐一审计 Event::query / Stream::query / synchronize 的错误分类函数及 DriverError 分类。
4. 审计 GraphPool pending_drop 在错误和 context teardown 下的生命周期。
5. 形成可测试的 panic-safe guard 状态机与故障注入补丁设计。

---

本报告只记录固定 Commit 可证实的控制流和待验证风险；未声称已复现真实 CUDA UAF、死锁或驱动故障。
