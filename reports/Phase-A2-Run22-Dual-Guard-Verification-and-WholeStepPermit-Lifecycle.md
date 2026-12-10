# Phase A-2：Run #22 双层 Guard 验证复核与 WholeStepLaunchPermit 生命周期审计

> 研究仓库：`czp3200-code/MaxHermes-Magnitude-Research`
> 研究分支：`phase-a2/dual-guard-unwind-interleaving`
> 归档基线：`326bfbe227a7edb2a67ac4dd2a709ce16a9b33ff`
> Harness 分支：`phase-a2/ownership-harness`
> Harness Commit：`7c6093606d4b4935ac900aedb8774fbc843f00b2`
> 固定上游：`magnitudedev/magnitude@d55e0b301857fac8f44dfac7db367a4d32c02b81`
> 日期：2026-12-10
> 证据等级：A = GitHub Actions 日志 / 固定 Commit 源码直接证实；B = 跨函数控制流推断；C = 待补测试或实机验证。

## 0. 本轮结论

1. GitHub Actions Run #22（run id `48440777673`）在 Harness Commit `7c6093606d4b4935ac900aedb8774fbc843f00b2` 上完成，workflow conclusion 为 success。
2. `cargo test --all-targets` 的日志显示 `dual_guard` 12 passed / 0 failed，`ownership` 9 passed / 0 failed；合计 21 passed / 0 failed。
3. Run #22 的测试报告数量是 12 项 DG + 9 项 ownership，但代码审计发现 DG-02 与 DG-03 使用相同脚本序列，均在 `record_done` 调用处 panic。故 DG-02 所要求的“GraphLaunch 成功返回后、进入 done Event Record 前”的独立窗口尚未被实际覆盖。不能把 CI 绿色等同于每个测试 ID 的语义都已被正确验证。
4. 固定上游 `WholeStepLaunchPermit::drop` 只递减 `encoding` 并通知 waiter，不将 tracker 置入 quarantine；且 Drop 内的 poisoned mutex / checked_sub 仍使用 `expect`。在 backend 调用发生 Rust unwind 时，正常 Result match 不执行，permit 普通 Drop 无法区分 NotSubmitted 与 Unknown/Issued。
5. `CompiledWholeStep::retained` 是包含 Graph、Tracker、WholeStepGraphReservation、runs 和 binding_leases 的 aggregate。panic-safe caller guard 必须在调用 backend 前持有该 aggregate 的额外强引用，并与 permit 共享 issuance phase；Uncertain / IssuedUnfenced 时永久保留 aggregate，并将 tracker 置入 terminal quarantine。
6. `WholeStepGraphReservation::drop` 同样存在 poisoned-lock / census mismatch 的二次 panic 条件。reservation 应随 retained aggregate 一起隔离；Drop 修复需 poison recovery、无 panic 的 invariant 处理和 fail-closed debit 保留。
7. 本轮没有修改 Magnitude 上游源码，没有声称真实 CUDA Driver、GraphPool/EventPool/Context teardown 或 RTX 3090 Ti 实机验证通过。

## 1. Run #22 实际 CI 证据

- Workflow：`.github/workflows/phase-a2-cpu.yml`
- Run：[#22](https://github.com/czp3200-code/MaxHermes-Magnitude-Research/actions/runs/48440777673)
- Run ID：`48440777673`
- Event：push
- Branch：`phase-a2/ownership-harness`
- Head SHA：`7c6093606d4b4935ac900aedb8774fbc843f00b2`
- Job：`cpu-ownership`
- Job ID：`148791558579`
- Runner：Ubuntu 26.04
- Rust：`rustc 1.100.1 (20ddd0171 2026-11-25)`
- 命令：`cargo test --all-targets`
- Conclusion：success

日志逐项显示：

- `tests/dual_guard.rs`：12 passed / 0 failed / 0 ignored。
- `tests/ownership.rs`：9 passed / 0 failed / 0 ignored。
- 总计：21 passed / 0 failed。
- 有一个 dead_code warning：`Mark.id` 字段未读取；不影响测试通过。
- Run #22 没有上传 workflow artifacts。

CI 结果只证明该独立 CPU ownership model 在指定 commit 上通过；不证明生产 CUDA FFI 或上游 Magnitude workspace 编译通过。

## 2. DG 测试语义复核

Run #22 日志显示 DG-01 至 DG-12 全部 PASS。但测试源文件 `phase-a2/ownership-harness/tests/dual_guard.rs` 存在以下问题：

### 2.1 DG-02 与 DG-03 重复注入

DG-02：
`assert_joint_unwind([Step::Ok, Step::Panic, Step::Ok, Step::Ok], Phase::IssuedUnfenced)`

DG-03：
`assert_joint_unwind([Step::Ok, Step::Panic, Step::Ok, Step::Ok], Phase::IssuedUnfenced)`

Harness 的脚本顺序是 graph_launch → record_done → record_end → flush。两项都在 record_done 中 panic。因此：

- DG-03 的 done Event Record panic 覆盖成立。
- DG-02 的 GraphLaunch 返回成功后、done Event Record 调用前的 panic 窗口没有独立注入点，覆盖不成立。

修复建议：给 CPU seam 增加明确的 `after_graph_launch` 阶段回调/故障点，并在 phase 已从 SubmittingUnknown 转为 IssuedUnfenced 后、调用 record_done 前触发 panic。DG-03 保留在 record_done 内部触发。

### 2.2 DG-06 断言边界

DG-06 先 catch backend unwind，再单独 drop caller guard 并 catch 第二次 unwind。它验证两个 guard 的资源最终进入 quarantine，且资源 DropCounter 为零；但当前 quarantine 只断言总长度为 2，没有按资源身份检查 backend/caller 的归属、重复插入或漏保留。

建议后续改成按 resource ID 断言：
- Backend GraphExec / Event / host permit 各自归属；
- Caller retained aggregate / BindingLease / Reservation / Tracker；
- 每个资源恰好一个最终 owner；
- 不得通过单一 quarantine 总数掩盖重复或错配。

### 2.3 当前 Harness 仍不是 WholeStepLaunchPermit 的完整模型

`CallerGuard` 当前只持有 `BindingLease` 和 `SharedPhase`。它没有建模：
- WholeStepTracker.encoding 计数；
- tracker.quarantined terminal error；
- GLOBAL_WHOLE_STEP_QUARANTINE_EPOCH；
- WholeStepLaunchPermit armed/disarm 状态；
- waiter wakeup；
- WholeStepGraphReservation debit 的实际生命周期。

因此 DG-01～DG-12 不能被描述为已经证明生产 `WholeStepLaunchPermit` 生命周期闭环。

## 3. 固定上游 WholeStepLaunchPermit 生命周期

文件：`inference/seismic/runtime/src/driver.rs`

### 3.1 Acquire

`WholeStepTracker::acquire_for_launch`：
- 锁 tracker state；
- 若 `quarantined` 已设置则拒绝；
- 等待 host reader/writer 冲突消失；
- `encoding.checked_add(1)`；
- 返回 `WholeStepLaunchPermit { tracker: Arc::clone(self), armed: true }`。

### 3.2 finish_ok

`WholeStepLaunchPermit::finish_ok`：
- 按 has_writes 写入 `last_write`；
- 写入 `last_use` completion；
- `encoding.checked_sub(1)`；
- encoding 归零时通知 waiter；
- `armed = false`。

这是正常成功路径；completion 被记录为后续 host/cross-queue hazard 的 fence。

### 3.3 quarantine_unfenced

`WholeStepLaunchPermit::quarantine_unfenced`：
- 首次设置 `state.quarantined`；
- bump `GLOBAL_WHOLE_STEP_QUARANTINE_EPOCH`；
- `encoding.checked_sub(1)`；
- 通知 waiter；
- `mem::forget(Arc::clone(&tracker))`，永久保留 tracker；
- `armed = false`。

这是正常 Result::IssuedUnfenced 路径的 terminal quarantine。

### 3.4 普通 Drop

固定源码 L522-L539：
- 若 armed，仅递减 encoding；
- encoding 归零时通知 waiter；
- 不检查 issuance phase；
- 不设置 tracker quarantine；
- 不永久保留 tracker；
- poisoned mutex 与 encoding underflow 使用 `expect`，可能在已有 panic 的 unwind 过程中再次 panic。

**结论（A）：普通 Drop 的语义是“撤销一个 encoding reservation”，不是“对未知提交状态做安全隔离”。**

## 4. CompiledWholeStep 调用者的跨函数闭环

文件：`inference/seismic/runtime/src/native/graph.rs`

`CompiledWholeStep::launch` 当前顺序：

1. `tracker.acquire_for_launch` 得到 permit。
2. 获取 native submission order lock。
3. 在 submission order 下重新检查 tracker quarantine 与共享 allocation quarantine。
4. 构建跨 queue `after_subs`。
5. 调用 `DirectBatch::launch_whole_step_no_sync`。
6. 正常返回时进入 Result match。

三个 Result arm：
- Ok：创建 `NativeSubmission::from_cuda_direct(committed, Arc::clone(&self.retained))`，取得 completion，调用 `permit.finish_ok`。
- NotSubmitted：普通 drop permit。
- IssuedUnfenced：`mem::forget(Arc::clone(&self.retained))`，调用 `permit.quarantine_unfenced`。

**关键缺口：Rust unwind 不会进入上述任何 Result arm。** 若 backend 调用或后续步骤 panic，permit 只会走普通 Drop。由于 retained aggregate 没有由独立 caller unwind guard 接管，CompiledWholeStep 后续析构可能释放其资源。

## 5. retained aggregate 与 Reservation

文件：`inference/seismic/runtime/src/native/graph.rs`，`finalize_compiled_whole_step`：

`retained` 是一个 Arc aggregate，包含：
- `Arc<DirectGraph>`；
- `Arc<WholeStepTracker>`；
- `WholeStepGraphReservation`；
- compiled runs；
- binding_leases。

文件：`inference/seismic/runtime/src/native/mod.rs`：

`WholeStepGraphReservation::drop`：
- 对 `hold.debited` 加锁；
- 使用 `expect` 处理 poisoned lock；
- 使用 `minus(self.census).expect(...)` 返还 debit。

如果 panic-safe caller guard 在 backend 调用前 clone retained：
- 正常 NotSubmitted：释放 guard clone，reservation 可正常归还；
- 成功 FencedInFlight：将 retained clone 转移给 NativeSubmission；
- IssuedUnfenced / unwind / Uncertain：永久保留 retained clone，使 reservation debit、graph、tracker、runs 和 binding leases 一起存活。

注意：不能只永久保留 GraphExec 或 tracker，而让 Reservation / BindingLease 先析构。

## 6. 最小生产修复设计（尚未实施）

### Patch A：Caller WholeStepLaunchGuard

在调用 backend 前创建 guard，持有：
- WholeStepLaunchPermit；
- `Arc::clone(&self.retained)`；
- shared issuance phase/token；
- 显式 handoff/disarm 状态。

规则：
- Prepared：仅可在 backend 明确证明 NotSubmitted 后释放。
- SubmittingUnknown：Drop 必须 fail-closed，quarantine tracker 并保留 retained。
- IssuedUnfenced：quarantine tracker 并保留 retained。
- FencedInFlight：在 NativeSubmission 成功接管 retained 前，caller guard 仍持有资源。
- handoff 完成：显式 disarm，唯一 owner 转移到 NativeSubmission。
- Completed：只由 completion owner 在正面 completion evidence 后退休。

不允许用普通 `WholeStepLaunchPermit::drop` 代表未知提交状态的安全处理。

### Patch B：Permit 的无 panic 终结路径

需要避免在 Drop 中执行可能 panic 的 expect：
- poisoned mutex 使用 `PoisonError::into_inner` 恢复锁；
- encoding underflow 不得在 Drop 中 panic；
- invariant 失败必须 fail-closed 并保留诊断；
- tracker quarantine 必须在不二次 panic 的路径中完成；
- waiter 必须得到可观察的终态变化；
- 不能因 encoding 归零就把 quarantined tracker 视为健康。

具体错误对象的构造和诊断通道仍需结合 ExecutionError 类型及现有错误传播设计核对，不能在未检查前臆造生产代码。

### Patch C：Backend 与 Caller 共享 phase

推荐状态：
`Prepared → SubmittingUnknown → IssuedUnfenced → FencedInFlight → Completed`

允许：
- SubmittingUnknown → Prepared：仅限明确证明本次 launch 未提交。
- IssuedUnfenced / FencedInFlight → Uncertain：fail-closed。
- FencedInFlight → TerminalFault：仅限经过验证的 terminal proof。

Backend guard 管 GraphExec / Event / host-gated permit；Caller guard 管 tracker / retained aggregate / BindingLease / Reservation。共享 phase，但资源不能互相假定拥有。

### Patch D：Harness 必须补充的 Permit 测试

- encoding acquire / finish_ok exactly-once；
- proven NotSubmitted 后 permit 释放，tracker 不 quarantine；
- launch adapter panic 后 permit Drop 进入 tracker quarantine；
- post-launch done/end/flush panic 后 tracker quarantine；
- Caller retained aggregate 与 reservation debit 同时保留；
- completion fence 建立但尚未完成时，不提前退休；
- completion query true 才允许 Completed；
- query false 保持 FencedInFlight；
- query/synchronize Err 转入 Uncertain；
- poisoned tracker mutex 下 Drop 不二次 panic；
- encoding mismatch 下不产生虚假释放；
- waiter 在 quarantine 时被唤醒，后续 acquire/host access 拒绝；
- 多个共享 allocation 的 tracker quarantine epoch 被正确观察；
- caller/backend guard 双重 unwind 时按资源身份 exactly-once 保留。

## 7. 下一步执行顺序

1. 修正 DG-02 独立 panic 注入点，重新运行 CI。
2. 扩展 Harness：加入 WholeStepTracker / Permit / Reservation 的真实生命周期模型，不再只用一个 SharedPhase 代替所有权状态。
3. 对固定 Commit 再核对 `ExecutionError` 可用的 terminal/quarantine 错误构造方式。
4. 设计并审阅最小 caller guard 生产补丁；先不修改上游。
5. 在研究 fork 的独立生产验证分支实现，跑相关 crate tests / workspace check。
6. 再进入 GraphPool pending_drop × EventPool deferred_destroy × Context teardown 的交错模型。
7. CUDA 实机测试独立记录；CPU Harness 不能代替 RTX 3090 Ti 实机验证。

## 8. 当前结论

- **A：** Run #22 的 CI 执行成功，21 项测试通过；DG-02 / DG-03 实际注入重复；固定上游 permit Drop 仅递减 encoding；正常 Result 分支与 panic unwind 的控制流不同；retained aggregate 包含 reservation 和 binding leases。
- **B：** panic unwind 可能绕过 IssuedUnfenced arm，普通 permit Drop 可能让 tracker encoding 清零但不 terminal-quarantine；若 retained aggregate 同时释放，可能丢失 backing/reservation 的保留保证。
- **C：** 真实 CUDA 错误语义、GPU 是否仍访问资源、真实死锁/UAF、生产补丁效果与 Context teardown 最终释放行为，均待进一步验证。

本报告记录的是源码审计、CI 日志与下一轮实现规格；不声称生产闭环已修复或真实 CUDA 故障已复现。
