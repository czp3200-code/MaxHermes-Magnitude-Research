# Phase A-2：DG-02 独立 Panic 修复与 WholeStepLaunchPermit 生命周期模型

> 研究仓库：`czp3200-code/MaxHermes-Magnitude-Research`
> 研究分支：`phase-a2/dual-guard-unwind-interleaving`
> Harness 分支：`phase-a2/ownership-harness`
> Harness 验证 Commit：`2f350c135e384505e65f639eb1e9e66908f209ba`
> 固定上游：`magnitudedev/magnitude@d55e0b301857fac8f44dfac7db367a4d32c02b81`
> 前序归档：`4311d9f790c25edd96adef8a4e2fa9498fbb6182`
> 日期：2026-12-10
> 证据分级：A = GitHub Actions 日志或固定 Commit 源码直接证实；B = CPU Harness 状态机模型验证；C = 生产集成 / CUDA 实机待验证。

## 0. 本轮结论

1. DG-02 与 DG-03 的重复 Panic 注入已修复。DG-02 在 GraphLaunch 成功返回、phase 转为 IssuedUnfenced 后、进入 record_done 前通过独立 `after_graph_launch` seam 注入 Panic；DG-03 仍在 record_done 内部注入。
2. DG-02 额外断言驱动脚本仅消耗 graph_launch 一步，剩余三步未执行，直接证明 record_done 未被调用。
3. Harness 新增 WholeStepTracker、WholeStepLaunchPermit、WholeStepLaunchGuard、WholeStepSubmission、TrackerQuarantine 与 Condvar waiter 生命周期模型。
4. 模型纠正了关键时序：WholeStepLaunchPermit 在 completion fence 成功安装并交接给 submission owner 时调用 finish_ok、递减 encoding 并记录 completion；它不应一直持有到 Event 完成。FencedInFlight 期间仍须保留 retained aggregate，直到正面 completion evidence。
5. GitHub Actions Run #55（run id `48442168068`）在 Harness Commit `2f350c135e384505e65f639eb1e9e66908f209ba` 上执行 `cargo test --all-targets` 成功：31 passed / 0 failed。
6. 该结果只证明独立 CPU ownership model；没有修改 Magnitude 上游源码，也不构成 CUDA Driver、GraphPool/EventPool、Context teardown 或 GPU 实机验证。

## 1. DG-02 独立注入修复

文件：
- `phase-a2/ownership-harness/src/lib.rs`
- `phase-a2/ownership-harness/tests/dual_guard.rs`

变更：
- `CompletionDriver` 新增默认 no-op `after_graph_launch()` seam。
- `issue_whole_step` 在 graph_launch 返回 Ok 后，先将 phase 转为 IssuedUnfenced，再调用 `after_graph_launch()`，然后才进入 `record_done()`。
- 测试 Driver 提供独立 after-launch Panic 开关；DG-02 使用该开关，不再复用 Step::Panic 作为 record_done 故障。
- DG-02 断言 `driver.steps.len() == 3`，说明仅 graph_launch 消耗一个脚本步骤，record_done / record_end / flush 均未进入。
- DG-03 保持在 record_done 调用内部 Panic。

证据：
- Run #55 日志中 `dg_02_panic_immediately_after_successful_graph_launch_is_fail_closed` PASS。
- Run #55 日志中 `dg_03_done_event_record_panic_retains_both_layers` PASS。

## 2. WholeStepLaunchPermit 状态与所有权边界

### 2.1 Acquire

`WholeStepTracker::acquire`：
- tracker 已 quarantine 时拒绝新 permit；
- encoding 使用 checked_add；
- 返回 armed permit；
- encoding overflow 时 tracker 进入 terminal quarantine 并唤醒 waiter。

### 2.2 明确 NotSubmitted

只有适配器正面证明本次调用没有提交时，phase 才允许：
`SubmittingUnknown → Prepared`

随后 caller guard Drop 可以：
- 调用 `release_not_submitted`；
- 减少 encoding；
- 释放 retained aggregate；
- 不设置 tracker quarantine。

如果 encoding debit 不匹配，则不能正常释放 retained aggregate，必须 fail-closed。

### 2.3 未知提交与 IssuedUnfenced

当 phase 为 SubmittingUnknown / IssuedUnfenced 且 caller guard unwind：
- permit 进入 terminal quarantine；
- encoding debit 安全递减；underflow 不触发二次 Panic；
- tracker 被 process-lifetime TrackerQuarantine 保留；
- waiter 被 Condvar 唤醒；
- retained aggregate 进入 quarantine；
- aggregate 中的 reservation debit 不返还。

### 2.4 Fence 建立与 Permit 结束时点

这是本轮模型特别校正的时序：

1. graph launch 已成功；
2. done/end completion event 已记录；
3. flush 成功；
4. phase 转为 FencedInFlight；
5. caller guard 执行 handoff；
6. permit 调用 finish_ok(completion_id)，记录 last_completion 并递减 encoding；
7. retained aggregate 转交给 WholeStepSubmission。

因此：
- Permit 的 encoding reservation 在 fence 安装后结束；
- FencedInFlight 并不等于 Completed；
- WholeStepSubmission 必须继续持有 retained aggregate。

### 2.5 Completion owner

WholeStepSubmission：
- query=false：不释放 retained aggregate；
- query=true：记录正面完成证据；
- successful synchronize：同样可记录完成证据；
- 只有正面完成证据才允许 Completed 并释放 aggregate；
- query/synchronize error、没有完成证据就调用 complete、或 submission 被隐式 Drop：进入 Uncertain，quarantine tracker 与 retained aggregate。

## 3. 新增测试覆盖

`tests/whole_step_permit.rs` 新增 8 项：

1. `SubmittingUnknown → Prepared` 的明确 NotSubmitted 回滚与 permit 释放。
2. SubmittingUnknown unwind 后 tracker / aggregate / reservation debit 一起 quarantine。
3. IssuedUnfenced terminal quarantine，后续 acquire 被拒绝。
4. FencedInFlight 下 permit 已结束，但 aggregate 保留到正面 completion evidence。
5. Completion query error 转入 Uncertain。
6. Condvar waiter 在 tracker quarantine 时被唤醒，即使仍有另一个 encoding outstanding。
7. Fence 建立前 handoff 被拒绝，Drop fail-closed。
8. 没有 query=true 或 successful synchronize 证据时，不允许提前 Completed。

Library unit tests 新增 2 项：
- poisoned tracker mutex recovery；
- encoding underflow 时 permit Drop fail-closed。

Run #55 汇总：
- library unit tests：2 passed；
- dual_guard：12 passed；
- ownership：9 passed；
- whole_step_permit：8 passed；
- 合计：31 passed / 0 failed。

Run #55：
`https://github.com/czp3200-code/MaxHermes-Magnitude-Research/actions/runs/48442168068`

有一个既存 dead_code warning：`tests/dual_guard.rs` 的 `Mark.id` 未读取；不影响本轮测试结果。

## 4. 失败与修复记录

为保持研究证据完整，保留本轮中间失败：
- Run #40：两个 permit binding 缺少 mut，编译失败。
- Run #44：修复其中一个后，仍有一个 binding 缺少 mut，编译失败。
- Run #46：编译成功，但 IssuedUnfenced 测试未保留外部 quarantine sink，导致 sink 自身随测试作用域析构；测试失败。
- 后续修复：两个 quarantine permit binding 均使用可变绑定；IssuedUnfenced 测试持有独立的 retained quarantine Arc。
- Run #55：最终验证 commit 通过，31 / 31 tests passed。

## 5. 当前模型边界

本轮模型是 CPU-only 的 ownership contract，不是 CUDA runtime 的替代品。

仍未证明：
- 生产 WholeStepLaunchPermit Drop 的真实实现已修复；
- Magnitude 上游在所有 backend unwind 点都能共享相同 phase；
- Completion Event 的 CUDA 错误语义及实际 GPU work 是否停止；
- GraphPool pending_drop 与 EventPool deferred_destroy 的真实交错；
- Context Closing / Teardown 的真实资源退休；
- RTX 3090 Ti 实机行为。

## 6. 下一阶段

1. 对固定上游 Commit 逐行核对 ExecutionError、terminal quarantine 错误构造与真实 waiter 语义。
2. 将 Harness 的 resource census 从总数升级为按资源 ID 的 exactly-once ownership 断言，尤其补强 DG-06。
3. 将 WholeStepLaunchGuard 设计映射回 `CompiledWholeStep::launch`，审查 fence 安装后 permit finish 与 retained aggregate handoff 之间的 Panic 窗口。
4. 在研究 fork 的独立生产验证分支提出最小补丁；不修改固定上游基线。
5. 再进入 GraphPool pending_drop × EventPool deferred_destroy × Context Closing/Teardown 交错测试。
6. CPU Harness 与 CUDA 实机证据分开归档。

本报告只记录代码、模型和 CI 实证，不把 Harness PASS 写成生产修复完成。
