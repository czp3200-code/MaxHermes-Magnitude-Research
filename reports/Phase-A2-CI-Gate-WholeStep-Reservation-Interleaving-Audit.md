# Phase A-2：CI Gate、WholeStep Reservation 与交错生命周期复核

> 上游仓库：`magnitudedev/magnitude`
> 固定上游 Commit：`d55e0b301857fac8f44dfac7db367a4d32c02b81`
> 研究仓库：`czp3200-code/MaxHermes-Magnitude-Research`
> 研究基线归档：`2eae196116fbb88114d4509a0aa72251af345b37`
> 本报告只归档审计与测试计划；不修改上游源码，不合并 PR。
> 证据等级：A = 固定 Commit / CI 日志直接证实；B = 跨函数控制流推断；C = 待补测试或实机验证。

## 0. 本轮结论

1. 实验 PR #1 的 GitHub Actions Run #9 已成功执行 `cargo test --all-targets`，日志明确显示 9 passed、0 failed。该结果只证明独立 CPU-only ownership model 在该提交上编译并通过 9 个测试，不证明 CUDA FFI、实际 CUDA 错误码、GraphPool/EventPool/Context teardown 的生产实现安全。
2. Harness 当前已覆盖 launch pre-submit error、launch adapter panic、post-launch done-event record error、caller unwind、lease retirement 三态、fenced submission 默认 quarantine、event query/synchronize error；尚未覆盖 GraphPool pending_drop、EventPool deferred_destroy、Context teardown，也未覆盖成功 completion query 驱动自动 retirement。
3. 固定上游 Commit 的 WholeStepLaunchPermit Drop 在 armed 时只递减 tracker.encoding 并唤醒等待者；它不区分 Prepared、SubmittingUnknown、IssuedUnfenced，也不将 tracker 置入 quarantine。若 backend 在 GraphLaunch 之后、返回 WholeStepLaunchError 之前发生 Rust unwind，调用栈不会进入 CompiledWholeStep::launch 的 IssuedUnfenced Result arm；permit 的普通 Drop 路径因此不能单独保证保留语义。此处是本轮双层 guard 的首要生产修复目标。
4. WholeStepGraphReservation Drop 使用 poisoned-lock expect 与 census minus expect；这在 Drop/unwind 路径中存在二次 panic 风险（条件：对应 Mutex 已 poisoned 或内部 census invariant 已破坏）。这是源码直接可见的 panic-safety 缺口，不代表已复现。
5. GraphPool pending_drop 和 EventPool deferred_destroy 必须联合验证。它们分别保护 Graph instance 与 Event handle，不互相替代，也不能仅凭一个池子的 fail-closed 推导另一个池子或 BindingLease 已安全。
6. ContextInner::before_drop 通过 enter 成功分支销毁 blocking events、transfer stream、pinned staging，随后调用 primary_context_release；这些 destroy/release 返回值没有传播或显式记录。需要故障注入验证跳过/失败路径的资源与诊断行为。

## 1. CI Gate 事实

- PR：[#1 — Draft Phase A-2 CPU-only ownership harness](https://github.com/czp3200-code/MaxHermes-Magnitude-Research/pull/1)
- Head commit：`f3fe3210e642eaad63c7e5cefeba647a3e716df0`
- Base commit：`2eae196116fbb88114d4509a0aa72251af345b37`
- Workflow：`.github/workflows/phase-a2-cpu.yml`
- Run：[#9](https://github.com/czp3200-code/MaxHermes-Magnitude-Research/actions/runs/48430293219)
- Job：`cpu-ownership`
- 命令：`cargo test --all-targets`
- Runner：Ubuntu 26.04
- 日志结果：library 0 tests；integration suite 9 passed / 0 failed / 0 ignored。

9 个测试名称：
- `launch_error_is_proven_not_submitted_and_releases_backend_resource`
- `post_launch_event_failure_quarantines_backend_resources`
- `panic_inside_launch_adapter_is_unknown_and_quarantined`
- `caller_guard_quarantines_retained_lease_after_issued_unfenced_unwind`
- `lease_completed_and_terminal_fault_retire_but_uncertain_quarantines`
- `fenced_submission_drop_is_fail_closed_until_explicit_retirement`
- `explicit_completion_retirement_releases_submission_resources`
- `event_query_error_does_not_release_in_flight_resources`
- `event_synchronize_error_does_not_release_in_flight_resources`

CI Gate 判定：CPU harness compile/test gate = PASS；生产集成 gate = NOT RUN；CUDA hardware gate = NOT RUN。PR 仍为 open draft；本轮没有合并 PR。

## 2. Harness 代码复核

审计文件：
- `phase-a2/ownership-harness/src/lib.rs`
- `phase-a2/ownership-harness/tests/ownership.rs`
- `.github/workflows/phase-a2-cpu.yml`

### 已覆盖（A）

- `SubmittingUnknown` 在调用 fake graph_launch 前写入，fake adapter panic 后 BackendGuard Drop 将资源送入 quarantine。
- launch 返回 Err 时显式回退到 Prepared，按 NotSubmitted 释放 backend resource。
- launch 成功后 record_done Err 返回 IssuedUnfenced，BackendGuard Drop quarantine。
- CallerGuard 在 IssuedUnfenced 下 Drop 时 quarantine BindingLease。
- BindingLease 的 Completed / TerminalFault / Uncertain 显式 retirement 行为。
- BackendSubmission 未显式 retirement 而 Drop 时 fail-closed quarantine。
- query / synchronize 返回 Err 后，测试再 Drop submission，验证资源不会普通释放。

### 尚未覆盖或模型限制（A）

- FakeCudaDriver 没有建模 GraphPool / EventPool / Context；目前只有 CompletionDriver 提交与完成调用。
- query/synchronize 测试只断言错误后 Drop quarantine；没有 query=true 或 synchronize=Ok 后自动推进到 Completed 的集成状态转换。
- `CallerGuard::handoff` 目前只转移 lease，没有校验阶段或验证 handoff 与 backend submission 的原子性交接。
- 未测试 BackendGuard 与 CallerGuard 同时 unwind 时的完整资源集合、双重 quarantine 和 exactly-once Drop。
- 未测试 panic 注入在 record_done、record_end、flush 三个 post-launch 窗口。
- `TerminalFault` 是测试调用方直接指定的证明分类；Harness 没有验证 CUDA 错误码是否足以证明 GPU 已停止访问资源。
- 当前 Harness 不含 Magnitude workspace crate 依赖，不是生产代码的编译测试。

结论：Harness 是有效的 CPU RAII 状态模型原型；不应称为 CUDA fake driver 完整实现，也不能称为生产补丁测试。

## 3. 固定 Commit 源码证据

### 3.1 Backend WholeStep launch

文件：`inference/seismic/backends/cuda/src/direct.rs`

- `DirectBatch::launch_whole_step_no_sync` 起始约 L2665。
- 在 GraphLaunch 前获取 end Event；host-gated 路径获取 flight guard 和 done Event。
- GraphLaunch 成功后创建 replayed GraphExec Arc，然后执行 done Event record、end Event record、flush。
- 仅 post_launch Result Err 分支显式 `quarantine_execs(replayed)` 与 `mem::forget(host_gated)`。
- 该 Result Err 分支不覆盖 Rust unwind；需要 backend RAII guard 从 launch 前开始持有 GraphExecOwner 与 host-gated guard。

建议状态：
`Prepared -> SubmittingUnknown -> IssuedUnfenced -> FencedInFlight -> Completed`
另设 `TerminalFault / Uncertain`。其中 FencedInFlight 只表示 completion marker 已记录并 flush，不表示 GPU work 已完成。

### 3.2 Caller permit

文件：`inference/seismic/runtime/src/driver.rs`

- `WholeStepLaunchPermit` 定义约 L459。
- `finish_ok` 写入 completion fences、递减 encoding、清除 armed。
- `quarantine_unfenced` 写入 tracker quarantine、递减 encoding、唤醒 waiter，并永久保留 tracker Arc。
- `Drop for WholeStepLaunchPermit` 在 armed 时只锁 tracker state、递减 encoding 并通知 waiter；没有按 issuance phase 分流。
- 锁使用 `expect("whole-step hazard lock poisoned")`，encoding 使用 checked_sub(...).expect(...)。

生产修复方向：permit 必须由 caller-side guard 持有；guard Drop 根据共享 issuance token 区分 proven pre-submit 与 uncertain/issued。Uncertain/IssuedUnfenced 必须调用 quarantine 语义，而不是普通 permit Drop。Drop 内不能因 poisoned mutex 或 underflow 再次 panic；对无法证明的状态保留资源与 tracker。

### 3.3 WholeStepGraphReservation

文件：`inference/seismic/runtime/src/native/mod.rs`

- `WholeStepGraphReservation` 定义约 L412。
- Drop 约 L417–427：锁 `hold.debited` 使用 expect，`debited.minus(self.census)` 使用 expect。
- `try_reserve_whole_step` 约 L513–530：在 hold census 内 debit，并返回 RAII reservation。
- `finalize_compiled_whole_step` 将 graph、tracker、reservation、runs、binding_leases 组合进 retained Arc（`native/graph.rs` 约 L8233–8239）。

Reservation 必须随完整 retained aggregate 一起 quarantine。不能只保留 GraphExec 而让 reservation 或 binding leases 提前 Drop。

### 3.4 Caller result 分支

文件：`inference/seismic/runtime/src/native/graph.rs`

- WholeStep backend 调用约 L8735。
- Ok 路径构造 NativeSubmission、取 completion 并调用 permit.finish_ok。
- NotSubmitted 路径普通 drop permit。
- IssuedUnfenced 路径 forget retained Arc clone 并调用 permit.quarantine_unfenced。
- 该 match 只处理正常返回的 Result；panic unwind 不会进入这些 arm。

### 3.5 GraphPool pending_drop

文件：`inference/seismic/runtime/src/native/graph_replays.rs`

- `clear_unheld` 约 L1241，只 take `entries.graphs`；不显式 drain `entries.pending_drop`。
- `take_idle_drops` 约 L1294：仅当 updates_in_flight 或 idle() 为 Ok(true) 才移出 pending_drop；Err/false 留存。
- `partition_ready_drops` 约 L1316：idle() 不为 Ok(true) 时放入 pending_drop。
- `fit_with` 先 drain_idle_drops，再执行 eviction。

交错测试必须同时记录 GraphExecOwner Drop、DirectSubmission 的 replayed Arc、pending_drop 长度和最终 Replays/Device drop 顺序。不能仅断言 pending_drop 长度。

### 3.6 EventPool deferred_destroy

文件：`inference/seismic/backends/cuda/src/executor.rs`

- `defer_or_drop` 约 L112：active host-gated flight 时放入 deferred_destroy；否则 drain deferred 并 drop event。
- `drain_deferred_if_safe` 约 L135：只有观察到无 active host-gated flight 才 drain。
- `release_stream_sync` 约 L240：event.query().unwrap_or(false)；未完成或 query Err 进入 in_flight，完成后进 ready 或 overflow。
- deferred_destroy 和 stream_sync.in_flight 是不同队列，必须分开断言。

交错测试：active flight 开始 → PooledEvent release/query NOT_READY 或 Err → overflow 进入 deferred_destroy → flight release → 后续 event release/池操作 → 检查 event 是否被过早 destroy、过早复用或长期滞留。另测 EventPool 与 Context teardown 同时退出。

### 3.7 Context teardown

文件：`inference/seismic/backends/cuda/src/driver.rs`

- `ContextInner::before_drop` 约 L987。
- 先 take blocking_events 与 small_transfer_staging。
- `enter()` 成功时 destroy events、destroy transfer stream、free pinned staging。
- 随后调用 primary_context_release。
- 这些 CUDA destroy/release 调用的返回值没有传播；enter 失败时前述子资源销毁分支被跳过。

故障注入至少覆盖 enter failure、event_destroy failure、stream_destroy failure、free_host failure、primary_context_release failure，以及有 outstanding GraphExec/Event/host-gated flight 时 teardown。

## 4. 最小生产修复补丁设计（尚未实现）

### Patch A：Backend IssuedWholeStepGuard

在 `launch_whole_step_no_sync` 内，GraphLaunch 前创建 guard，持有 GraphExecOwner 强引用、host-gated flight guard 和状态 token。

- Prepared：launch 尚未成功，Drop 可释放。
- SubmittingUnknown：已进入 driver launch 调用但尚无明确返回；unwind 必须 quarantine。
- IssuedUnfenced：GraphLaunch 返回成功；record/flush 之前任何 Err 或 unwind 都 quarantine。
- FencedInFlight：done/end event record 与 flush 全部成功；把 exec/event 所有权转交 DirectSubmission 后 disarm。
- Completed：只能由明确的 completion query/synchronize 证据推进。

### Patch B：Caller WholeStepLaunchGuard

在 backend 调用前建立，持有完整 retained aggregate、WholeStepLaunchPermit、共享状态 token 和交接标记。

- Prepared + 明确 NotSubmitted：允许正常释放。
- SubmittingUnknown / IssuedUnfenced：quarantine retained aggregate，tracker 进入 quarantine，reservation debit 不归还，permit 不走普通 Drop。
- FencedInFlight：在 NativeSubmission 成功接管 retained 前仍由 caller guard 持有。
- handoff 成功后显式 disarm。
- 状态不明一律 Uncertain，不允许猜测 NotSubmitted。

### Patch C：Drop panic-safety

- Drop 中所有 mutex lock 使用 poison recovery。
- 不在 Drop 中调用可能 panic 的 expect/unwrap。
- reservation census invariant 失败时 fail-closed 保留 debit并记录诊断，不擅自回收预算。
- guard 资源字段使用 Option/take，避免重复释放。
- quarantine sink 需要无 panic 的保留路径；不能让日志或诊断失败影响资源保留。

### Patch D：测试 seam

Harness 继续保持独立 CPU-only，但增加可测试的状态机组件：
- backend + caller 双 guard 共同 unwind；
- panic 注入到 launch / done record / end record / flush 每个边界；
- query false → true、query Err、sync Err；
- completion 成功后自动 retirement；
- poison mutex / reservation invariant failure；
- GraphPool pending_drop 与 EventPool deferred_destroy 的组合状态模型；
- Context Closing 状态禁止新 launch，teardown barrier 成功才 drain，否则 quarantine。

生产接入时只抽取窄接口，不虚拟化整个 CUDA Driver。Fake driver 不得跨 extern C callback panic。

## 5. 下一轮 CI Gate

Gate 0 — Harness：
- 当前 9 tests 保持通过。
- 新增上述状态边界测试，检查 exactly-once ownership transfer。

Gate 1 — GraphPool/EventPool model：
- pending_drop 与 in_flight/deferred_destroy 交错。
- query Err fail-closed。
- 释放顺序和 DropCounter 断言。

Gate 2 — Context teardown model：
- Closing 后拒绝新 submission。
- outstanding resources 全部可枚举。
- barrier success 才 drain；failure 保持 quarantine。
- destroy/release 错误可观测且 Drop 不 panic。

Gate 3 — Production compile/test：
- 最小补丁只在研究 fork 分支验证。
- 固定上游 Commit 作为 patch base；不得移动基线。
- 执行相关 crate tests 与 workspace check，保留完整日志。

Gate 4 — RTX 3090 Ti 实机：
- 单独记录 GPU、driver/CUDA 版本、OS、故障注入方式与日志。
- CPU Fake 结果不得替代实机结论。

## 6. 本轮未做事项

- 未修改 `magnitudedev/magnitude`。
- 未在上游应用补丁。
- 未合并 PR #1。
- 未宣称 GraphPool/EventPool/Context teardown 测试通过。
- 未宣称 RTX 3090 Ti 实机验证完成。

下一步：先补齐 Harness 的双 guard 联合 unwind 和 GraphPool/EventPool 交错模型，再按固定 Commit 实现最小生产补丁。
