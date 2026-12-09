# Phase A-2：双层 Guard Unwind 与资源池交错验证计划

> 研究仓库：`czp3200-code/MaxHermes-Magnitude-Research`
> 本报告基于归档提交：`6fa89b0aa9e61ad5e826b55f0f918e26ee1b8fa0`
> 固定上游：`magnitudedev/magnitude@d55e0b301857fac8f44dfac7db367a4d32c02b81`
> 本报告只记录固定 Commit 的源码复核、风险边界和测试设计；不修改上游，不宣称测试通过，不合并 PR。
> 证据等级：A = 固定 Commit 源码直接证实；B = 跨函数控制流推断；C = 待测试/待实机验证。

## 0. 本轮状态

- 已从固定 Commit 读取并复核 Backend launch、Caller permit、Reservation、GraphPool、EventPool、Context teardown 的相关源码。
- 既有 CPU-only ownership harness 的 GitHub Actions Run #9：job `cpu-ownership` 为 completed/success，步骤 `cargo test --all-targets` 成功。既有报告记录该 suite 为 9 passed / 0 failed。
- 该 CI 只证明隔离 CPU ownership model 的编译和测试，不证明生产 CUDA 路径、真实 Driver 错误码、GraphPool/EventPool/Context teardown 安全。
- Draft PR #1 仍为 open/draft；本轮未合并 PR。
- 本轮没有运行新的 cargo test、workspace check 或 CUDA 实机测试。

## 1. 双层 Guard：Unwind 缺口

### 1.1 Backend launch 的正常错误保护（A）

固定源码：`inference/seismic/backends/cuda/src/direct.rs`，`DirectBatch::launch_whole_step_no_sync`。

控制流顺序：

1. 进入 CUDA Context。
2. 预先 acquire end event。
3. 按需建立 host-gated flight guard 和 done event。
4. 调用 `graph.exec.raw().launch(&stream)`。
5. GraphLaunch 成功后，创建 replayed GraphExec Arc 集合。
6. 执行 done-event record、end-event record、stream flush。
7. post-launch Result Err 分支调用 `quarantine_execs(replayed)` 并 `mem::forget(host_gated)`。
8. 成功路径将 host-gated guard 转为基于 done event query 的 deferred release，并返回 DirectSubmission。

### 1.2 Unwind 与 Result Err 不等价（A/B）

第 7 步只会在 post-launch closure 正常返回 `Err` 时执行。

若 done-event record、end-event record 或 flush 在返回 Result 前发生 Rust panic，控制流会直接 unwind，不会执行后续的 `if let Err(e) = post_launch` 分支。

由此得到需要验证的风险：
- backend 的局部 GraphExec Arc clone 可能走普通 Drop；
- host-gated guard 可能走普通 Drop，而不是被 forget；
- end/done event 局部对象会进入各自 Drop 路径；
- Caller 的 Result match 不会执行。

这是跨函数控制流推断，不是已复现的生产故障。具体 panic 点及 Drop 顺序必须用窄 seam / fake driver 测试确认。

### 1.3 Caller permit 的 Drop 不具备阶段感知（A）

固定源码：`inference/seismic/runtime/src/driver.rs`，`WholeStepLaunchPermit`。

- `finish_ok` 写入 completion fences、递减 encoding 并 disarm。
- `quarantine_unfenced` 写入 tracker quarantine、递减 encoding、唤醒 waiter，并永久保留 tracker。
- 普通 `Drop` 在 armed 时只递减 encoding 并按条件通知 waiter；不检查 launch issuance phase，也不设置 quarantine。
- 普通 Drop 的 mutex lock 和 checked_sub 仍使用 `expect`。

固定源码：`inference/seismic/runtime/src/native/graph.rs`，WholeStep launch Result match 只处理 Ok / NotSubmitted / IssuedUnfenced。Rust unwind 不会进入这些 Result arms。

结论：需要 Caller-side RAII guard 与 Backend-side guard 共用一个 issuance token。token 不确定时必须 fail-closed；不能让普通 permit Drop 把未知状态解释为 NotSubmitted。

## 2. Reservation Drop 风险（A）

固定源码：`inference/seismic/runtime/src/native/mod.rs`，`WholeStepGraphReservation::drop`。

- poisoned mutex 使用 `expect`；
- census minus 失败使用 `expect`。

当这些条件在已有 unwind 期间发生，Drop 可能二次 panic。源码证明风险条件存在，不证明运行时已触发。

最小修复原则：
- Drop 不使用会 panic 的 expect/unwrap；
- poison 后恢复锁内状态并选择 fail-closed；
- census invariant 不成立时不归还预算，保留 debit 并记录可观测诊断；
- reservation 的资源转移使用 Option/take 或等价 exactly-once 状态，避免双重归还。

## 3. GraphPool pending_drop × EventPool deferred_destroy（A）

### 3.1 GraphPool

固定源码：`inference/seismic/runtime/src/native/graph_replays.rs`。

- `partition_ready_drops` 对不能证明 idle 的 Graph instance 放入 `pending_drop`。
- CUDA 的图更新不能在 launch 尚未完成时安全改写；CUDA 依赖 completion event 的 idle 证据。
- `take_idle_drops` 对 CUDA 路径仅在 `graph.idle() == Ok(true)` 时移除 pending entry；`Ok(false)` 和 Err 都保留（Err 经 `unwrap_or(false)` 按未完成处理）。
- `clear_unheld` 取走的是 `entries.graphs`，不是显式 drain `pending_drop`；需单独测试池清理与 pending entry 的关系。

### 3.2 EventPool

固定源码：`inference/seismic/backends/cuda/src/executor.rs`。

- `release_stream_sync` 中 query Err 经 `unwrap_or(false)` 处理，event 留在 `stream_sync.in_flight`，而不是 ready。
- overflow event 进入 `defer_or_drop`。
- active host-gated flight 存在时，overflow event 放入 `deferred_destroy`。
- `drain_deferred_if_safe` 只有在没有 active host-gated flight 时才 drain。
- `stream_sync.in_flight` 与 `deferred_destroy` 是不同状态集合，不能合并统计或相互代替。

### 3.3 交错测试矩阵（待实现）

必须同时观察 Graph owner、Event handle、host-gated flight 和 BindingLease 的生命周期：

| 场景 | GraphPool | EventPool | 必须断言 |
|---|---|---|---|
| A | idle=false | query=false | graph 与 event 均不释放 |
| B | idle=Err | query=Err | 两侧均 fail-closed 保留 |
| C | idle=true | query=false | graph 可按规则退休；event 仍 in_flight |
| D | idle=false | query=true + overflow | graph 保留；event 进入 deferred_destroy（若 flight active） |
| E | idle=true | flight 结束 | graph/event 各自满足条件后分别退休 |
| F | pending graph + deferred event | Context Closing | 不允许 teardown 抢先销毁仍被 flight 使用的资源 |

每个 case 使用独立 DropCounter / identity；检查 exactly-once destroy、无提前释放、无重复入队、无永久滞留（在完成条件满足后）。

## 4. Context Closing / Teardown 故障注入（A/C）

固定源码：`inference/seismic/backends/cuda/src/driver.rs`，`ContextInner::before_drop`。

已确认：
- blocking event handles 和 small transfer staging 在尝试 `enter()` 前被 take；
- 只有 `enter()` 成功时才显式执行 event destroy、transfer stream destroy、pinned staging free；
- 随后无论 enter 分支如何，都会调用 primary context release；
- destroy/release 返回值没有在该函数中传播。

尚待验证：
- `enter()` 失败后被 take 的各类对象实际如何 Drop，是否存在泄漏、错误上下文调用或静默丢失；
- outstanding GraphExec、Event、host-gated flight、pending_drop 和 deferred_destroy 对 Context 最终释放的约束；
- 是否已有独立 Closing/admission 状态阻止 teardown 竞态期间的新 launch。

故障注入至少覆盖：
1. Closing 与新 launch 并发：Closing 生效后新 permit 必须被拒绝。
2. outstanding host-gated flight：teardown 不得提前释放其 Event/Graph/Context。
3. context enter failure：资源必须保留或进入明确 quarantine，不能静默丢失所有权。
4. event_destroy / stream_destroy / free_host / primary_context_release 各自失败。
5. 多个 teardown 错误连续发生：不得在 Drop 中 panic；诊断需保留每项失败。
6. 重复 teardown / 部分 teardown：资源 destroy exactly once。

## 5. 最小生产修复方向（设计，尚未实现）

### Patch A — Backend guard

在 launch 前建立 guard，持有 GraphExec owner、end/done event 与 host-gated guard，并与 Caller 共享 issuance token。

建议状态：
`Prepared -> SubmittingUnknown -> IssuedUnfenced -> FencedInFlight -> Completed`

- 进入 Driver launch 调用前先置为 SubmittingUnknown。
- 只有 Driver API 明确证明未提交，才能回到 NotSubmitted/Prepared。
- GraphLaunch 成功后置 IssuedUnfenced。
- done/end record 与 flush 全部成功后才允许交接到 DirectSubmission。
- 任意 Unwind 且状态不确定时，保留完整 backend owner 与 host-gated flight。
- FencedInFlight 不等于 Completed；只有 completion query/synchronize 证据才能退休。

### Patch B — Caller guard

Caller guard 持有完整 retained aggregate、WholeStepLaunchPermit、Reservation 所在的 retained owner 与共享 issuance token。

- NotSubmitted 仅在有正面证据时正常释放。
- SubmittingUnknown / IssuedUnfenced / Uncertain：保留 retained aggregate，tracker quarantine，Reservation 不归还。
- NativeSubmission 完整接管后才 disarm。
- backend 和 caller guard 的 handoff 必须可审计、exactly once。

### Patch C — Drop panic safety

- Drop 路径不使用 expect/unwrap；
- poisoned mutex 有明确的恢复和 fail-closed 策略；
- invariant 失败不得释放可能仍在使用的资源；
- quarantine sink 的锁和诊断路径不得因 poison 再次 panic；
- 通过资源身份和 DropCounter 验证 exactly-once。

## 6. 新增 CPU Harness 测试建议

1. panic at GraphLaunch adapter before definite result：SubmittingUnknown 必须 quarantine。
2. panic immediately after GraphLaunch success：Backend + Caller 两层均保留。
3. panic in done-event record。
4. panic in end-event record。
5. panic in flush。
6. Backend guard Drop 与 Caller guard Drop 同时发生：无重复 quarantine、无早释、无 double release。
7. NativeSubmission 构造后、Caller handoff 前 panic。
8. Reservation mutex poison + unwind。
9. Reservation census mismatch + unwind。
10. GraphPool pending_drop × EventPool in_flight/deferred_destroy 交错矩阵。
11. Context Closing 与新 launch 并发。
12. Context teardown 每个 driver destroy/release 点分别故障注入。

每个测试必须断言：资源身份仍存活、drop 次数、quarantine 次数、reservation debit、tracker 状态、waiter 唤醒、event queue 状态。只断言“函数返回 Err”不够。

## 7. CI Gate 与研究边界

- Gate 0：当前 CPU-only harness 原有 9 项继续通过。
- Gate 1：新增双 Guard unwind / Reservation poison 测试。
- Gate 2：GraphPool/EventPool 联合状态模型与 DropCounter。
- Gate 3：Context Closing / teardown fault-injection model。
- Gate 4：研究 fork 上最小生产补丁的相关 crate tests 与 workspace check。
- Gate 5：RTX 3090 Ti 实机验证，记录驱动/CUDA/OS/故障注入日志。

当前唯一可报告的测试事实：既有 GitHub Actions Run #9 的 CPU-only job 成功。Gate 1–5 尚未执行。

参考：
- 上游固定 Commit：https://github.com/magnitudedev/magnitude/commit/d55e0b301857fac8f44dfac7db367a4d32c02b81
- 研究归档基线：https://github.com/czp3200-code/MaxHermes-Magnitude-Research/commit/6fa89b0aa9e61ad5e826b55f0f918e26ee1b8fa0
- 既有 Draft PR #1：https://github.com/czp3200-code/MaxHermes-Magnitude-Research/pull/1
- 既有 CI Run #9：https://github.com/czp3200-code/MaxHermes-Magnitude-Research/actions/runs/48430293219
