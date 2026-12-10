# Phase A-2：DG-01～DG-08 Resource-ID Census、Retirement Ledger 与 Pool/Teardown 交错审计

> 固定上游：`magnitudedev/magnitude@d55e0b301857fac8f44dfac7db367a4d32c02b81`
> 研究分支：`phase-a2/dual-guard-unwind-interleaving`
> Harness 分支：`phase-a2/ownership-harness`
> 本报告前置研究归档：`43a20a1a73d5561b34b287b7ac9a20a07c987fe8`
> Harness 本轮提交：`ed4ffff728e3422a970a362e2bd782223ab3c1c4`、`5eee7f5a45742736e8f2634f115116129e616988`、`2500355fb3df1aed946915967f345a5fb25bbaf4`
> Harness CI：Run #62 与 Run #64 成功；Run #64 为 35/35。
> 范围：CPU-only Harness 的资源 ID 核验、GraphPool/Replays × EventPool × host-gated flight 交错模型、Context teardown 故障模型，以及生产修复边界。
> 证据分级：A = 固定上游源码直接事实；B = 跨文件所有权/控制流结论；C = Harness 模型或尚待生产实验。

## 1. 本轮结果摘要

1. DG-01～DG-08 均增加或保留逐 Resource-ID 断言，不再把 quarantine 总数等同于 ID 唯一性。
2. DG-08 增加 Retirement Ledger：`backend` 与 `caller` 两个 ID 各产生且只产生一个退休事件。
3. 新增 `tests/pool_interleaving.rs`，覆盖 GraphPool pending-drop、EventPool in-flight/deferred-destroy、DirectSubmission 独立 GraphExec owner、host-gated flight 与 Context Closing/Teardown 模型。
4. Run #64：2 library + 12 dual_guard + 9 ownership + 4 pool_interleaving + 8 whole_step_permit = 35 passed，0 failed。
5. 所有本轮改动只发生在独立 CPU-only Harness 与研究归档；没有修改 Magnitude 上游生产源码，固定上游 Commit 不变。

## 2. DG-01～DG-08 Resource-ID Ownership Census

### 2.1 逐用例断言

- DG-01～DG-05：联合 backend/caller unwind 后，quarantine 必须恰好包含 `graph-exec-and-event` 与 `binding-lease` 两个 ID。
- DG-06：保留原有两个独立资源 ID 检查，要求恰好为 `backend` 与 `caller`。
- DG-07：handoff 在 fence 前被拒绝后，quarantine 必须恰好包含 `caller`。
- DG-08：成功 fence/handoff 后，backend 与 caller 资源分别退休；Ledger 必须恰好记录 `backend`、`caller` 各一次，且 quarantine 为空。

Run #60 曾因 DG-01～DG-05 的期望 ID 错写为 `backend` 而失败。检查实际 Harness 资源标记后，将期望值修正为 `graph-exec-and-event`；没有删除断言或放宽条件。Run #62 随后成功。

### 2.2 Retirement Ledger 的证明边界

Ledger 记录的是 Harness 中资源 Drop 事件，并用排序后的完整 ID 列表验证每个预期 ID 恰好出现一次。它能发现：
- 同一 ID 重复退休；
- 不同 ID 遗漏；
- 额外 ID 被错误退休；
- backend/caller 资源错误替换。

它不等于生产 `BindingLease` 的全局账本，也没有证明真实 CUDA 资源在所有错误码下都可安全释放。DG-08 只对该成功 handoff 场景做逐 ID retirement exactly-once 断言。

## 3. GraphPool/Replays × EventPool × DirectSubmission

### 3.1 固定源码事实（A）

**Replays / pending_drop**

文件：`inference/seismic/runtime/src/native/graph_replays.rs`

- `clear_unheld` 在持有 entries 锁时检查 unheld，重置 `total_census`，并只 `take(&mut entries.graphs)`；它不清空 `entries.pending_drop`。
- `take_idle_drops` 只有 `G::updates_in_flight()` 或 `graph.idle() == Ok(true)` 才移除 pending 项。
- `partition_ready_drops` 对 idle 返回 false 或 Err 的实例追加到 `pending_drop`。
- 因而 idle Err 不会使 pending graph 立即析构；它继续被 Replays 持有，等待后续可证明的 idle 状态或 Replays 自身生命周期结束。

源码位置：
- [clear_unheld / pending-drop drain](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/runtime/src/native/graph_replays.rs#L1241-L1335)

**EventPool**

文件：`inference/seismic/backends/cuda/src/executor.rs`

- `release_stream_sync` 使用 `event.query().unwrap_or(false)`；query false 或 Err 都进入 `in_flight`，不进入 ready。
- `acquire_stream_sync` 只在 query 返回 Ok(true) 时从 in_flight 回收。
- overflow Event 在 active host-gated flight 期间进入 `deferred_destroy`。
- `drain_deferred_if_safe` 只有在 host-gated flight 不再 active 时才取出并销毁 deferred events。

源码位置：
- [EventPool 与 PooledEvent](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/executor.rs#L30-L90)
- [defer/drain/release paths](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/executor.rs#L112-L265)

**Host-gated flight**

文件：`inference/seismic/backends/cuda/src/driver.rs`

- `HostGatedFlightGuard::release_when` 将完成 predicate 放入 `MemoryGateState::deferred_flights`。
- `prune_deferred_locked` 只有 predicate 返回 true 才移除 flight 并减少 active count。
- WholeStep 的 predicate 是 `matches!(done.query(), Ok(true))`；query Err 不会被当成完成。
- `has_active_host_gated_flight` 使用 try_lock，尝试 prune 后读取 active count。

源码位置：
- [MemoryGate::prune_deferred_locked / HostGatedFlightGuard](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/driver.rs#L40-L155)

**GraphExec 与 submission 双 owner**

文件：`inference/seismic/backends/cuda/src/direct.rs`

- `DirectSubmission` 持有 replayed `Arc<GraphExecOwner>`。
- `DirectSubmission::drop` 尝试同步 end Event；同步未成功时将 replayed GraphExec owners 放入进程级 quarantine。
- `GraphExecOwner::drop` 先销毁 GraphExec，再归还 GraphPool census。

源码位置：
- [GraphExecOwner lifecycle](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/direct.rs#L1494-L1520)
- [DirectSubmission retirement](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/direct.rs#L2987-L3025)

### 3.2 交错模型结果（B：Harness 模型）

新增 `pool_interleaving.rs`：

- GraphPool eviction 的 idle Err 把 GraphExec owner 留在 pending_drop。
- `clear_unheld` 清除 cache，但 pending_drop 继续持有 owner。
- EventPool query Err 保留 in-flight Event；host gate active 时 overflow Event 不销毁。
- 后续正面 query 完成后，Event 可进入 ready，deferred destroy 可 drain，pending graph 可被 reap。
- 即使两个 pool 都释放自己的引用，DirectSubmission 仍可独立持有 GraphExec；只有 submission 正常退休后，GraphExec 才析构一次。
- 若 query/synchronize 都无法提供正面完成证据，GraphExec 进入 quarantine，Context 保持 Closing，拒绝新 launch。

Run #64 的两项 pool interleaving 测试通过。

**重要限定：** 这是对固定源码控制流的 CPU-only 状态模型，不是 CUDA Driver API 注入，也没有证明 GPU 实际执行已停止。不能把模型通过写成生产端到端验证。

## 4. Context Closing / Teardown

### 4.1 固定源码事实（A）

文件：`inference/seismic/backends/cuda/src/driver.rs`

- `Context` 是 `Arc<Context>`，内部包装 `ScopedDrop<ContextInner>`。
- 固定源码中没有独立的 `ContextPhase::Closing` 状态字段；最终 `ContextInner::before_drop` 由最后的 Context 所有权释放触发。
- `before_drop` 先从字段中 take blocking events 与 pinned staging。
- 若 transfer/events/staging 需要清理，则尝试 `enter()`；只有成功时才调用 event destroy、stream destroy、free_host。
- 无论 enter 是否成功，都会继续调用 `primary_context_release`。
- destroy/release 的底层返回码没有被检查或记录。
- 因此 enter 失败时，子资源清理分支会被跳过，但 primary context release 仍会执行；不能把该路径记作“子资源已成功销毁”。

源码位置：
- [ContextInner fields and before_drop](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/driver.rs#L496-L540)
- [ContextInner::before_drop](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/driver.rs#L987-L1040)

### 4.2 Host-gated completion 对 Context 生命周期的影响（B）

WholeStep 的 `release_when(move || matches!(done.query(), Ok(true)))` 将闭包放入 Context 所拥有的 StackGrowth/MemoryGate。闭包捕获 PooledEvent；PooledEvent 持有 Event 与 Arc<EventPool>；Event 持有 Arc<Context>。因此未完成 predicate 会继续保留 Context 和 host-gated permit。

这是一个有意 fail-closed 的强引用保留链：query Err 不被当作完成，Context teardown 会延后。若错误永久无法恢复，资源可能保留到进程退出。它不能被简单清空 deferred_flights 或 deferred_destroy 来“修复”，否则可能释放仍被 GPU 使用的资源。

### 4.3 Teardown 故障模型（Harness）

新增模型覆盖：
- Context 进入 Closing 后拒绝新 launch。
- 仍有 active host gate、pending graph、in-flight/deferred Event 或 quarantined GraphExec 时，不允许标记 Closed。
- `enter()` 失败时，子资源 destroy/free 不会被伪记为成功，仍记录 primary-context-release 尝试。
- 子资源 destroy/free 与 primary release 各自失败时，模型收集错误并继续执行剩余清理步骤。

Run #64 的 2 项 Context teardown 模型测试通过。

**限定：** 当前生产 `before_drop` 没有该 Fake Driver seam，也没有 TeardownReport；新增测试验证的是拟议的可观测 teardown 协议，而不是现有生产代码已经具备错误聚合能力。

## 5. 最小生产修复边界（尚未应用）

本轮没有把 Harness Guard 冒充成生产修复，也没有修改固定上游。按当前源码缺口，最小生产补丁应分两层：

### 5.1 Backend Issued Guard

目标文件：`inference/seismic/backends/cuda/src/direct.rs`

- 在 GraphLaunch 前创建 guard，预先持有 GraphExec owner 与可选 host-gated permit。
- GraphLaunch 返回成功后立即将状态切到 IssuedUnfenced。
- guard 在 IssuedUnfenced 状态 Drop 时 quarantine GraphExec，并保留 host-gated permit；覆盖 Result 错误分支未覆盖的 Rust panic/unwind。
- done/end Event record 与 flush 全部成功后，切到 FencedInFlight，显式将资源转交 DirectSubmission 并 disarm。
- 不允许在 fence 成功前将状态标记为 Completed。

### 5.2 Caller Retained Guard

目标文件：`inference/seismic/runtime/src/native/graph.rs` 与 `runtime/src/driver.rs`

- 在调用 backend 前建立 caller guard，持有 retained aggregate 的 Arc clone 与 WholeStepLaunchPermit。
- 与 backend guard 共享 issuance phase。
- Prepared 且获得明确 NotSubmitted 证据时正常释放。
- IssuedUnfenced、SubmittingUnknown 或 unwind 时，将 retained aggregate 与 tracker/permit 按 Uncertain 路径 fail-closed 保留。
- FencedInFlight 后，只有 NativeSubmission 构造成功才完成 handoff。
- handoff 失败或中途 panic 时不得让 retained aggregate 自然析构。

### 5.2.1 Production permit Drop gap (A)

文件：`inference/seismic/runtime/src/driver.rs`

- `WholeStepLaunchPermit::quarantine_unfenced` 会设置 tracker quarantine、增加 global quarantine epoch、递减 encoding，并永久保留 tracker。
- 但 `impl Drop for WholeStepLaunchPermit` 在 armed 时只递减 encoding 并唤醒 waiter；它不设置 quarantine，也不保留 tracker。
- `CompiledWholeStep::launch` 的显式 `IssuedUnfenced` Result 分支调用 `permit.quarantine_unfenced`；Rust panic/unwind 不会自动转换为该 Result 分支。

因此 caller guard 必须在 backend 调用前持有 permit 与 retained aggregate，并与 backend issuance phase 协同；仅依赖 permit 当前 Drop 不足以覆盖 post-launch unwind。

源码位置：
- [WholeStepLaunchPermit finish/quarantine/Drop](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/runtime/src/driver.rs#L459-L535)
- [CompiledWholeStep::launch result branches](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/runtime/src/native/graph.rs#L8689-L8778)

### 5.3 Context teardown observability

目标文件：`inference/seismic/backends/cuda/src/driver.rs`

- 抽取窄的 teardown driver seam：enter、event destroy、stream destroy、free pinned staging、primary-context release。
- 在 Drop 中不 panic，但逐项记录失败/跳过状态；不能把 enter failure 后跳过的子资源清理记成成功。
- 保留当前 fail-closed 原则：有 outstanding host gate、Event、GraphExec 或 uncertain lease 时，不做未经证明的 drain。
- 在独立生产测试中验证 destroy/release 的错误顺序和资源账本。

这些是补丁设计要求，不是已经写入 Magnitude 的代码。实际补丁必须另起可审查的生产修复提交，并运行生产 crate compile/test；CUDA 实机验证另行记录。

## 6. 验证矩阵与证据边界

| 验证层 | 当前结果 | 可以证明 | 不能证明 |
|---|---|---|---|
| DG-01～DG-08 ID Census | 通过 | 当前 Harness 场景中的 ID 成员关系 | 生产资源全局唯一性 |
| DG-08 Retirement Ledger | 通过 | backend/caller 两 ID 在该场景各退休一次 | 所有生产路径 exactly-once |
| GraphPool × EventPool | 通过模型测试 | 指定交错状态下的模型所有权规则 | 真实 CUDA driver 时序 |
| Context teardown | 通过模型测试 | fake teardown 的顺序/错误聚合模型 | 当前生产 before_drop 的错误处理正确性 |
| Harness CI Run #64 | 35/35 | CPU-only crate 编译与测试通过 | Magnitude 生产 crate / CUDA GPU 验证 |
| 生产修复 | 未应用 | 已形成最小补丁边界 | 尚无生产修复通过证据 |

## 7. 下一轮任务

1. 逐字段映射 Backend Issued Guard 与 Caller Retained Guard 到固定生产函数的真实所有权。
2. 为 GraphLaunch 成功后、done Event record、end Event record、flush、submission 构造/handoff 各边界建立生产测试 seam。
3. 明确 CUDA Event synchronize 的错误分类：哪些错误足以证明 work terminal，哪些必须保持 Uncertain；不得把任意 Err 自动视为可释放许可。
4. 在独立生产修复分支实现最小 RAII 补丁，固定上游 commit 不变。
5. 独立运行生产 crate compile/test、Harness CI 与 CUDA 实机验证，三者分开报告。
6. 对 Context before_drop 的 enter/destroy/release 错误建立可观测 ledger，验证跳过的资源不会被报告为已销毁。

---
本报告区分固定源码事实、跨文件控制流结论、Harness 模型与未完成生产实验；不声称发生过真实 CUDA UAF，也不声称生产修复已完成。
