# Phase A-2：双层 Panic-Safe Guard、GraphPool teardown 与 Fake CUDA Driver 验证设计

> 上游仓库：`magnitudedev/magnitude`
> 固定上游 Commit：`d55e0b301857fac8f44dfac7db367a4d32c02b81`
> 前置研究归档：`c28486369616a71c4569d90625087066755ef8fe`
> 范围：BindingLease 退休、WholeStep 双层 panic guard、GraphPool pending_drop、EventPool、Context teardown、Fake Driver 测试缝。
> 结论分级：A = 固定源码直接事实；B = 跨文件控制流推断；C = 待实现/实验。
> 本报告不声称已在 RTX 3090 Ti 上复现 UAF 或驱动故障。

## 0. 本轮结论

1. `BindingLease` 已有完整依赖隔离原语：`quarantine(self)` 将所有 `OwnedDep` 移入进程级 `QUARANTINED_LEASES`。缺口在于 `NativeSubmission::drop` 当前不根据退休结果调用它。
2. WholeStep backend 的 `IssuedUnfenced` Result 分支有显式 quarantine，但没有覆盖 Rust unwind 的 RAII guard。Launch 成功后到 completion fence 建立前仍是关键窗口。
3. GraphPool `pending_drop` 对 idle query Err 采取 fail-closed；`clear_unheld` 只清空 `entries.graphs`，不清空 `pending_drop`。因此 pending_drop 可能在无后续 fit 的情况下保留到 Replays 自身销毁。
4. EventPool 对 query Err 不回收 Event 到 ready，避免错误复用；它不能替代 GraphExec 和 backing lease 的 quarantine。
5. Context teardown 由 `ContextInner::before_drop` 执行。它清理预热 events、transfer stream、pinned staging 并调用 primary-context release；当前没有显式的统一 context synchronize，也没有检查这些 destroy/release 调用的返回值。
6. 固定 Commit 的 Driver 由动态加载的真实 CUDA 库构建，`Driver::load()` 使用进程级 OnceLock；当前源码没有通用 Fake CUDA Driver 注入接口。要做可靠的 CPU-only 故障注入，需要增加窄接口/测试 seam，而不是假称已有 fake driver。
7. 修复应分为：backend-issued guard + caller-retained guard；统一退休状态 Completed / TerminalFault / Uncertain；Fake Driver 测试验证所有权，不替代真实 GPU 语义验证。

## 1. BindingLease 与退休协议

### 1.1 源码事实（A）

文件：`inference/seismic/runtime/src/native/graph_replays.rs`

- `BindingLease` 在约 48–71 行持有 `owned: Vec<OwnedDep>`。
- `BindingLease::quarantine(self)` 将全部 owned dependencies 追加到静态 `QUARANTINED_LEASES`。
- 该 API 是 consuming API，隔离后 lease 本体不再析构其依赖。

文件：`inference/seismic/runtime/src/native/mod.rs`

- `NativeSubmission` 在约 4094–4103 行包含 `_lease: BindingLease`。
- `from_cuda_direct` 在约 4109–4120 行把 retained aggregate 放入 lease。
- `NativeSubmission::drop` 在约 4128–4134 行只调用 `self.route.retire()`；随后字段自然析构。
- `DeviceCompletion::retire` 默认实现对 `ended()` 的 Ok 和 Err 均不采取不同动作（前置报告已定位）。

### 1.2 修复要求

退休函数必须返回显式状态，而不是将所有 Err 合并：

```rust
enum Retirement {
    Completed,
    TerminalFault(ExecutionError),
    Uncertain(ExecutionError),
}
```

语义：

- `Completed`：completion boundary 明确完成；lease 可正常析构。
- `TerminalFault`：有证据证明相关 work/context 已终止；传播 fault 后可按资源级策略退休。
- `Uncertain`：没有完成证明，也没有终止证明；必须 quarantine 整个 BindingLease/backing aggregate。

不能以 `ExecutionError::DeviceLost` 单一枚举替代资源退休许可；错误传播分类和资源释放许可是两个维度。

建议把 `retire` 设计成显式消费 lease 的操作（例如 `retire(self, outcome)`），避免 Drop 内部隐式决定。若保留 Drop 兜底，Drop 只能采取保守 Uncertain quarantine。

## 2. 双层 Panic-Safe Ownership Guard

### 2.1 Backend 层：IssuedWholeStepGuard

文件：`inference/seismic/backends/cuda/src/direct.rs`

`DirectBatch::launch_whole_step_no_sync` 约 2665–2744 行的控制顺序：

1. 建立 end Event；
2. host-gated 时建立 flight guard 和 done Event；
3. 调用 GraphExec launch；
4. launch 成功后才创建 replayed GraphExec Arc 集合；
5. record done Event、record end Event、flush；
6. 只有 post-launch Result Err 分支才 quarantine GraphExec 并 forget host-gated guard；
7. 正常路径才把 host-gated guard 交给 done-event 查询闭包。

**问题：** 结果错误分支能隔离，但 Rust panic/unwind 不保证进入该分支。尤其 launch 成功到 replayed Arc / event fence 建立之间，没有一个 RAII 对象覆盖整个窗口。

建议状态：

- `Prepared`：尚未成功 launch；Drop 可普通释放。
- `IssuedUnfenced`：GraphLaunch 已成功，completion fence 尚未建立；Drop 必须 quarantine GraphExec 和 host-gated guard。
- `FencedInFlight`：done/end Event 已成功记录且 flush 成功；资源转交 DirectSubmission，仍未代表 GPU work 已完成。
- `Completed`：Event query/synchronize 得到完成证明。
- `TerminalFault` / `Uncertain`：按统一退休协议处理。

guard 必须在 GraphLaunch 之前创建，并预先持有 GraphExecOwner 强引用和 host-gated guard。GraphLaunch 成功后应立即、无分配地标记 `IssuedUnfenced`。只有建立 completion fence 并成功 flush 后，才允许 disarm 并把 Event / GraphExec 引用转交 DirectSubmission。

注意：end Event Record + flush 成功只表示 completion marker 已经入队，不代表 work 已完成；因此状态应叫 `FencedInFlight`，不能叫 `Completed`。

### 2.2 Caller 层：WholeStepPanicGuard

文件：`inference/seismic/runtime/src/native/graph.rs` 与 `runtime/src/driver.rs`

caller guard 在调用 backend 前建立，持有：

- retained aggregate（其中包含 DirectGraph、Tracker、WholeStepGraphReservation、runs、binding leases）；
- WholeStepLaunchPermit；
- backend issuance 状态共享 token；
- 所有权转交标记。

行为：

- `Prepared / NotSubmitted`：正常释放 retained 与 permit。
- `IssuedUnfenced`：完整 retained aggregate 转入 lease quarantine；tracker 进入 terminal/uncertain quarantine；permit 不得普通 Drop 复位。
- `FencedInFlight`：成功构造 NativeSubmission 前，caller guard 仍持有 retained；转换成功后将 retained 转入 NativeSubmission。
- unwind：按共享 issuance token 判断；状态未知时一律 Uncertain quarantine。
- 成功交接：显式 disarm，避免 Drop 二次处理。

### 2.3 双层 guard 必须覆盖的时序

```text
Caller guard created
    |
Backend guard created (GraphExec + host-gate)
    |
cuGraphLaunch
    |-- failed -> Prepared / NotSubmitted
    |-- succeeded -> IssuedUnfenced (mark immediately)
                       |
                 record done Event
                       |
                 record end Event
                       |
                 flush
                       |-- panic/error -> both guards quarantine
                       |-- success -> FencedInFlight
                                      |
                               DirectSubmission owns exec/events
                               NativeSubmission owns retained lease
                                      |
                               completion retirement
```

### 2.4 Drop 实现约束

- Drop 中不能 `expect()` 一个可能 poisoned 的 quarantine Mutex；应使用 `PoisonError::into_inner`。
- Drop 中不得触发第二次 panic；状态更新应使用原子操作或无 panic 的锁处理。
- 资源字段建议使用 `Option<T>`，在 Drop 中 `take()` 后转移。
- quarantine 必须保留完整 aggregate，不可只保留 GraphExecOwner。
- 对无法证明状态的 unwind，宁可永久 quarantine，也不能假定 NotSubmitted。
- 需要显式记录 quarantine reason、device/context identity、stage 和资源数量；日志记录不能成为释放资源的前提。

## 3. GraphPool eviction / pending_drop / teardown

### 3.1 eviction 与 pending_drop（A）

文件：`inference/seismic/runtime/src/native/graph_replays.rs`

- `ReplayEntries` 同时维护 `graphs` 与 `pending_drop`。
- `evict_until`（约 1404 行起）只收集 `checked_out == 0` 且不属于 taken identities 的实例；并跳过 pinned graph。
- `partition_ready_drops`（约 1316 行起）对 `!updates_in_flight` backend 执行 `idle()`：只有 `Ok(true)` 才直接析构，其余进入 `pending_drop`。
- `take_idle_drops`（约 1294 行起）也只有 `Ok(true)` 才移出 pending_drop；Err 保留。
- `fit_to` 会先尝试回收 pending_drop，再执行预算 eviction。
- `clear_unheld`（约 1241 行起）只 `take(&mut entries.graphs)`，没有显式 drain `entries.pending_drop`。

### 3.2 结论与风险边界

**A：** query Err 不会直接使 pending graph 被销毁；这是 fail-closed。

**A：** clear_unheld 不主动清空 pending_drop。

**B：** 如果没有后续 fit，pending_drop 中的实例可能一直保留到 Replays 自身 Drop。该行为可能延迟 GraphExec / Device / Context 资源释放。

**B：** 不能单凭 pending_drop 持有 GraphExec 就认定 GPU 访问安全。必须同时验证每次已发射 replay 都由 DirectSubmission 持有 GraphExec Arc；DirectSubmission Drop 在无法同步时会将 replayed GraphExec 转入进程级 quarantine。这个 Arc 链是 pending_drop 最终析构安全的重要前提。

**待实验：** pending_drop query 永久 Err、最后一个 family/slot/GraphHold 释放、DeviceInner 销毁、DirectSubmission 同步失败的交错时序。断言 GraphExecOwner Drop 不会早于最后一个 in-flight submission 的 completion/quarantine。

### 3.3 GraphHold 与 private WholeStep reservation

文件：`inference/seismic/runtime/src/native/mod.rs`

- `WholeStepGraphReservation` 持有 `Arc<GraphHold>`；正常 Drop 归还 debited census。
- quarantine 通过 `mem::forget` reservation 可永久保留 debit。
- private GraphHold 的 `unhold` 只缩减 `private_census`；普通 hold 的最后一个 drop 才会调用 `clear_unheld_graphs`。
- `GraphHold` / reservation 是 runtime 预算与授权生命周期，不等同 CUDA EventPool 或 CUDA Context 的生命周期。

## 4. EventPool 生命周期

文件：`inference/seismic/backends/cuda/src/executor.rs`

- `PooledEvent::drop` 将 Event 交回 EventPool。
- `release_stream_sync` 使用 `event.query().unwrap_or(false)`；query Err 视为未完成，进入 `in_flight`。
- acquire 扫描 in_flight 时只有 query true 才回收为可用 Event。
- overflow Event 若存在 active host-gated flight 则进入 `deferred_destroy`；没有 active flight 时才执行实际 Drop。
- EventPool 本身持有 timed/sync/stream_sync/deferred_destroy 多组事件。

**A：** Event query Err 不会直接让 Event 回到 ready。

**B：** EventPool 的 fail-closed 只能保证 Event 不被过早复用，不能保证 BindingLease 不释放，也不能独立证明 GraphExec 不会被销毁。

**待实验：** 永久 query Err + active host-gated flight + EventPool overflow + Context teardown；分别断言 Event 不复用、deferred_destroy 不在 flight 中 destroy、最后 teardown 行为可观测。

## 5. Context teardown

文件：`inference/seismic/backends/cuda/src/driver.rs`

- `Context` 是 `Arc<Context>`，内部包裹 `ScopedDrop<ContextInner>`。
- `ContextInner::before_drop`（约 980–1043 行）取出 blocking_events 和 small_transfer_staging。
- 若能 enter context，则销毁 blocking events、transfer stream、释放 staging。
- 随后调用 `primary_context_release(ordinal)`。
- 最后回收 stack_charges 与 graph_charge 的记账。
- 当前这些底层 destroy/release 返回码没有被传播；若 `enter()` 失败，预热 events、transfer stream、staging 的销毁分支会被跳过，但 primary_context_release 仍被调用。
- 注释说明 CUDA 的 graph memory 记账在 context release 时释放。

文件：`inference/seismic/backends/cuda/src/direct.rs`

- `GraphExecOwner` 持有 `Device`。
- CUDA `Device` 持有 `Arc<Context>`、stream、blocks、GraphPool、EventPool 等。
- 因此 GraphExecOwner 存活期间，其 backend Context 通过 Device 引用链保持存活。
- 进程级 `QUARANTINED_EXECS` 持有 GraphExecOwner；这是保守 quarantine，但也意味着对应 Device/Context 可被长期保留。
- runtime 的 `QUARANTINED_LEASES` 同样可能长期保留 retained aggregate 和 WholeStep reservation。

**结论：** 当前 quarantine 是 fail-safe 的进程级保留策略，不是有界、可回收的 teardown 机制。若 GPU/context terminal fault 后仍无法证明安全释放，资源可能保留到进程退出。不能在缺乏终止证明时为了“清理内存”直接清空 quarantine。

### Teardown 设计建议

1. 按 device/context generation 分桶 quarantine，避免不同设备错误互相影响。
2. Context 进入 `Closing` 后禁止新 launch / replay。
3. 对所有 stream/event 建立 teardown completion barrier；若 barrier 成功，才能逐项 drain。
4. 若 barrier 返回无法分类的错误，保持 quarantine；不要将 `Context::before_drop` 当成自动证明。
5. 把 `ContextInner::before_drop` 的 destroy/release 错误做诊断计数或 tracing；Drop 不能 panic，但不能静默丢掉可观测性。
6. 为 quarantine 记录 retained bytes、GraphExec 数、Event 数、context id、原因和首次发生时间；明确进程退出前无法回收的资源。
7. 只有确认相关 work 不可能再访问资源，才允许释放 BindingLease / GraphExec / Event。

## 6. Fake CUDA Driver：现有测试基础与缺口

### 6.1 现有源码结构（A）

- `Driver::load_library` 动态加载 Windows `nvcuda.dll` 或 Linux `libcuda.so.1`。
- `Driver::load()` 使用进程级 `OnceLock<Result<Arc<Driver>, String>>`。
- `Driver` 保存一组 CUDA Driver API 函数指针和动态库句柄。
- `driver.rs` 中现有 `cfg(test)` 测试包含纯函数/状态辅助测试，但没有通用 Fake Driver vtable 注入入口。
- 因此当前代码不能直接通过现有公开测试 API 对所有 CUDA API 调用逐一注入错误。

### 6.2 最小测试 seam

优先避免重写整个 backend。建议把故障敏感操作抽成窄接口：

```rust
trait CompletionDriver {
    fn graph_launch(&self, graph: &GraphExec, stream: &Stream) -> Result<(), DriverError>;
    fn event_record(&self, event: &Event, stream: &Stream) -> Result<(), DriverError>;
    fn event_query(&self, event: &Event) -> Result<bool, DriverError>;
    fn event_synchronize(&self, event: &Event) -> Result<(), DriverError>;
    fn stream_flush(&self, stream: &Stream) -> Result<(), DriverError>;
    fn stream_synchronize(&self, stream: &Stream) -> Result<(), DriverError>;
}
```

生产实现委托现有 Driver 函数指针；Fake 实现从脚本队列读取下一次调用的结果，并维护调用计数、事件状态和资源销毁日志。接口只覆盖提交/退休路径，避免把整个 CUDA API 都虚拟化。

注意：不能在 `extern "C"` callback 中 panic 跨 FFI 边界。要模拟 Rust unwind，应在 Rust wrapper 层调用成功后、状态切换点之间显式触发测试 panic。

### 6.3 故障注入矩阵

| 场景 | 注入位置 | 预期状态 | 核心断言 |
|---|---|---|---|
| launch 前失败 | graph_launch Err | Prepared | lease 正常 Drop；不 quarantine |
| launch 后立即 panic | mark Issued 后 | IssuedUnfenced | GraphExec + retained + tracker + host-gate 全保留 |
| done Event record Err | event_record(done) | IssuedUnfenced | 不释放 backing；不复用 Event |
| end Event record Err | event_record(end) | IssuedUnfenced | 同上 |
| flush Err | stream_flush | IssuedUnfenced | 同上 |
| event query NOT_READY | event_query | InFlight | Event 不回 ready；GraphExec/backing 存活 |
| event query terminal code | event_query | TerminalFault 或 Uncertain | 按明确 code policy；fault 必须传播 |
| event query INVALID_HANDLE | event_query | Uncertain | 不允许仅凭 Err 释放 backing |
| event synchronize INVALID_CONTEXT | event_synchronize | Uncertain，直到 teardown 证据 | 完整 quarantine |
| event synchronize terminal async fault | event_synchronize | TerminalFault（需逐码证据） | fault 传播，退休条件单独验证 |
| event synchronize unknown code | event_synchronize | Uncertain | 完整 quarantine |
| pending_drop idle Err | graph.idle | PendingDrop | 不析构 GraphExec |
| context enter Err | teardown enter | Closing/Uncertain | 不声称子资源已销毁；记录跳过项 |
| context destroy/release Err | teardown destroy | TeardownFault | 不 panic；错误可观测 |

每个用例应断言：
- 状态机状态与 DriverError -> ExecutionError 映射；
- GraphExecOwner Drop 次数；
- Event destroy / reuse 次数；
- BindingLease 的每个 OwnedDep Drop 次数；
- Arc strong count / Weak::upgrade；
- WholeStepTracker quarantine epoch；
- WholeStepGraphReservation debit；
- host-gated permit release 次数；
- pending_drop 长度；
- context release 发生顺序。

## 7. CPU-only RAII / unwind 测试

这些测试不需要 CUDA GPU：

1. 使用 `Arc<DropCounter>` 模拟 GraphExec、backing allocation、module owner、tracker、reservation。
2. 用 `Weak` 断言 IssuedUnfenced 状态下对象仍可 upgrade。
3. 用 `catch_unwind(AssertUnwindSafe(...))` 在每个状态转移边界触发 panic。
4. 对 Prepared、IssuedUnfenced、FencedInFlight、Completed、Uncertain 分别验证 Drop 结果。
5. 验证 Backend guard 和 Caller guard 同时 unwind 时只 quarantine 一次，不重复释放。
6. 验证 poisoned quarantine mutex 通过 poison recovery 仍可安全追加。
7. 验证错误路径和 panic 路径拥有相同的保留语义。

CPU-only 测试只能证明 Rust 所有权/状态机，不证明 CUDA 错误码真实语义，也不证明 GPU work 是否停止。

## 8. RTX 3090 Ti 实机验证顺序

只在隔离测试进程、独立 context 和小分配上进行：

1. 正常 graph launch / event record / event synchronize。
2. event query NOT_READY 到 SUCCESS 的状态变化。
3. 安全可控的异步 kernel fault（必须避免影响桌面显示或其他任务）。
4. context teardown 与 outstanding event / graph 的交错。
5. quarantine 保留期间检查资源仍可见；确认 terminal teardown 后检查是否释放。
6. 不以强制 reset 正在使用的显示 GPU 作为普通测试手段；设备重置测试应在可恢复的专用环境执行。

实机实验结果必须记录驱动版本、CUDA Driver API 版本、GPU、操作系统、注入方式、错误码和日志；不把 fake 结果升级为实机事实。

## 9. 本轮结论分级

### A：固定 Commit 源码直接证实

- BindingLease 有 consuming quarantine API，可保留全部 OwnedDep。
- NativeSubmission Drop 先 retire route，之后自然析构 lease。
- WholeStep backend 的显式 post-launch Err 路径有 quarantine，但缺少覆盖 unwind 的 backend RAII guard。
- GraphPool pending_drop 只在 idle Ok(true) 时回收。
- clear_unheld 只清空 graphs map，不主动 drain pending_drop。
- EventPool query Err 不回 ready。
- GraphHold reservation 持有 Arc<GraphHold>；private hold 释放只缩减 private census。
- ContextInner::before_drop 执行底层 teardown，但忽略 destroy/release 返回码。
- Driver::load 使用 OnceLock 加载真实 CUDA 动态库；当前没有通用 Fake Driver 注入接口。

### B：跨文件控制流推断

- 当前退休协议可能出现 GraphExec 已 quarantine、Backing Lease 却自然析构的不对称。
- WholeStep panic/unwind 可能绕过 Result 错误分支。
- pending_drop 的永久 query Err 会造成资源延迟保留；其安全性依赖每个 in-flight DirectSubmission 继续持有或 quarantine GraphExec。
- 进程级 quarantine 可保安全，但可能长期保留 Device/Context 和显存/主机资源。
- Context teardown 不是 completion proof；不能用 Context Drop 替代逐资源退休判定。

### C：待实现/实验

- 双层 guard 最小补丁与 catch_unwind 测试。
- Fake CompletionDriver 注入接口。
- 每类 CUDA error code 的 TerminalFault / Uncertain 许可表。
- pending_drop 与最后一个 submission 的所有权交错测试。
- RTX 3090 Ti 实机异步 fault 与 Context teardown 验证。
- quarantine 的可观测性、按 context 分桶和安全 drain 协议。

## 10. 下一步执行顺序

1. 在研究分支实现 CPU-only 双层 guard 状态机和 panic 注入测试。
2. 增加窄版 Fake CompletionDriver，先覆盖 launch / event record / query / synchronize / flush。
3. 把 `Retirement` 状态引入 NativeSubmission / DeviceCompletion，并确保 Uncertain 消费 BindingLease quarantine。
4. 增加 GraphPool pending_drop teardown 测试，明确它与 DirectSubmission Arc quarantine 的关系。
5. 增加 Context teardown 错误可观测性测试。
6. 所有测试通过后再安排 RTX 3090 Ti 安全实机注入。
7. 不修改上游固定 Commit；所有修复原型只放 MaxHermes 研究分支/报告，保持基线可复现。

---
本报告记录固定 Commit 源码事实、跨文件推断和实验计划。未声称已实现修复、已运行 fake-driver 测试或已在真实 GPU 上复现故障。
