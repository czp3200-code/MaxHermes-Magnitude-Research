# Phase A：WholeStep 专用路径资源所有权闭环审计

> 研究对象：`magnitudedev/magnitude`
> 固定上游 Commit：`d55e0b301857fac8f44dfac7db367a4d32c02b81`
> 前置研究归档：`ecae4282fefc2ff898a845c2365b2537217ee056`
> 本报告范围：`launch_whole_step_no_sync` 调用关系、GraphExec / BindingLease / backing ownership、异常返回与 panic、CUDA Event 销毁、GraphPool quarantine。
> 状态：固定 Commit 静态源码审计 + NVIDIA 官方 Driver API 文档核验；未声称执行了真实 CUDA 故障注入。

## 0. 结论摘要

本轮得到四个关键结论：

1. **专用入口与 Runtime 实际 WholeStep 路径不是同一条调用链。** 固定版本中定位到 `DirectBatch::launch_whole_step_no_sync` 的定义，但仓库代码搜索没有找到它的内部调用点。Runtime 的 `DispatchList::has_cuda_external_ops()` 路径实际进入 `issue_whole_sequence`，通过 `batch.replay(graph)` 发射 Graph，再由外层 `encode` 走 `commit_no_sync / abandon_no_sync`。
2. **专用入口的正常 post-launch 错误路径保护了 GraphExec 和 host-gated permit，但不拥有通用 backing lease。** `GraphExecOwner` 的 `_retained_owners` 保留外部 kernel module owner，不等价于 Allocation / pinned host backing / tensor / plan 的完整所有权。
3. **Runtime 正常错误返回路径形成了 GraphExec + BindingLease 双层保护。** `BindingLease` 在 issue 前取得 retained、access allocations、timelines、stamps；Unfenced 时进入 `QUARANTINED_LEASES`。WholeStep partial-prefix 分支还会 forget retained 和 fenced submission，避免把不完整工作误报为正常 committed。
4. **发现 panic/unwind 风险：BatchFence 的 Drop 会无条件尝试 stream.synchronize，并忽略同步错误。** 如果 panic 绕过 `abandon_no_sync`，host-gated stream 可能阻塞；如果 synchronize 返回错误，析构路径没有把 `replayed` 转入 GraphExec quarantine，也没有明确隔离 host-gated permit。是否导致真实提前释放，取决于具体 CUDA 错误是否保证执行已终止；源码没有为所有错误码建立这种保证。

因此，普通返回错误路径有较强的所有权闭环；panic 路径仍有条件性死锁和资源隔离缺口，不能宣布全部闭环。

## 1. 固定源码证据

所有源码链接固定到上游 Commit `d55e0b301857fac8f44dfac7db367a4d32c02b81`。

| 文件 | 关键范围 | 审计内容 |
|---|---:|---|
| [backends/cuda/src/direct.rs](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/direct.rs#L2655-L2755) | 2655–2755 | `launch_whole_step_no_sync` 完整实现 |
| [direct.rs](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/direct.rs#L2839-L2850) | 2839–2850 | `WholeStepLaunchError` 契约 |
| [direct.rs](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/direct.rs#L1440-L1510) | 1440–1510 | Graph instantiate、GraphExecOwner、Drop |
| [direct.rs](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/direct.rs#L2016-L2045) | 2016–2045 | BatchFence Drop |
| [direct.rs](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/direct.rs#L2540-L2617) | 2540–2617 | DirectBatch::replay、GraphExec 强引用登记、Event Record |
| [direct.rs](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/direct.rs#L2617-L2855) | 2617–2855 | commit_no_sync、abandon_no_sync、end 失败状态机 |
| [driver.rs](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/driver.rs#L1325-L1455) | 1325–1455 | Event record/query/synchronize/Drop |
| [executor.rs](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/executor.rs#L1-L240) | 1–240 | EventPool、PooledEvent、in_flight 回收 |
| [runtime/native/cuda.rs](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/runtime/src/native/cuda.rs#L130-L245) | 130–245 | WholeStep no_sync 编码和失败转换 |
| [runtime/native/cuda.rs](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/runtime/src/native/cuda.rs#L390-L475) | 390–475 | issue 分派与 WholeStep 实际入口 |
| [runtime/native/cuda.rs](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/runtime/src/native/cuda.rs#L495-L620) | 495–620 | issue_whole_sequence、Graph replay |
| [runtime/native/mod.rs](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/runtime/src/native/mod.rs#L4295-L4440) | 4295–4440 | BindingLease 建立、IssuedWork、NativeSubmission 交接 |
| [runtime/native/mod.rs](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/runtime/src/native/mod.rs#L4650-L4700) | 4650–4700 | resolve_encoded_lease、Unfenced quarantine |
| [runtime/native/graph_replays.rs](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/runtime/src/native/graph_replays.rs#L35-L75) | 35–75 | BindingLease、QUARANTINED_LEASES |

## 2. launch_whole_step_no_sync：调用关系核查

### 2.1 专用函数的定位结果

函数定义位于 CUDA backend 的 `direct.rs`，签名为：

```rust
pub fn launch_whole_step_no_sync(
    device: &Device,
    stream_kind: crate::NativeStream,
    graph: &DirectGraph,
    after: &[&DirectSubmission],
    inject_post_launch_event_fail: bool,
) -> Result<DirectSubmission, WholeStepLaunchError>
```

对仓库代码搜索：
- `launch_whole_step_no_sync`
- `WholeStepLaunchError::IssuedUnfenced`
- `WholeStepLaunchError`

搜索索引只返回 CUDA backend 中的函数定义和错误类型文档，没有找到仓库内的调用表达式。搜索索引是 GitHub 当前默认分支索引，不等于固定 Commit 的完整 AST/call graph，因此本报告不把“没有找到”夸大成形式化证明“绝对没有任何调用者”。

### 2.2 Runtime 实际 WholeStep 路径

固定版本实际调用链是：

```text
native::cuda::encode
  └─ issue(...)
       └─ list.has_cuda_external_ops()
            └─ issue_whole_sequence(...)
                 └─ replays.replay(...)
                      └─ batch.replay(graph)
  └─ batch.commit_no_sync() / batch.abandon_no_sync()
  └─ resolve_encoded_lease(...)
```

`issue()` 在 `list.has_cuda_external_ops()` 时进入 `issue_whole_sequence`。后者用 `batch.replay(graph)` 发射缓存 WholeStep Graph，而不是调用 `launch_whole_step_no_sync`。

所以必须区分：
- **专用 Direct API**：`launch_whole_step_no_sync`，返回 `WholeStepLaunchError`。
- **Runtime 生产路径**：`issue_whole_sequence` + `DirectBatch::replay` + `commit_no_sync/abandon_no_sync`。

两者不能互相代替证据。专用 API 的错误处理正确，不自动证明 Runtime panic 路径安全；Runtime BindingLease 的保护也不能自动套用到专用 API 的外部调用者。

## 3. 专用入口的所有权状态机

### 3.1 Graph Launch 前

函数先：
1. 取得 stream、event pool、context。
2. 取得 end Event。
3. 对 `after` 中的 DirectSubmission 发出跨 stream wait。
4. 若 graph host-gated，取得 host-gated flight permit。
5. 若 host-gated，取得 done Event。
6. 发起 `graph.exec.raw().launch(&stream)`。

在 Graph Launch 成功前，失败被映射为 `NotSubmitted`。此时没有本次 GraphExec 的 replay Arc 被放入局部 `replayed` 集合。

注意：跨 stream wait 可能已被排入 stream，但它只是等待先前 completion event，不等于本次 graph 的 kernel 已经提交。

### 3.2 Graph Launch 成功后

成功后立即执行：

```rust
let replayed = vec![Arc::clone(&graph.exec)];
```

随后执行 post-launch closure：
- 可选故障注入；
- host-gated done Event Record；
- end Event Record；
- stream Flush。

这一步确保了正常错误返回时 GraphExec 已有额外强引用可供 quarantine。

### 3.3 post-launch 返回错误

错误分支执行：
- `quarantine_execs(replayed)`；
- `mem::forget(host_gated)`；
- 返回 `WholeStepLaunchError::IssuedUnfenced`。

它没有构造 DirectSubmission，也不会尝试 stream synchronize。

这是正确的 no-sync 设计：当 Graph 可能停在 start_gate 时，不允许 worker thread 在错误处理中同步等待。

### 3.4 成功返回

成功时构造 DirectSubmission，持有：
- end Event；
- replayed GraphExec Arc；
- EventPool 引用及完成状态。

DirectSubmission 不直接持有调用者的通用 Allocation 集合。调用者必须继续持有构成 Graph 参数的 backing resources，直到 DirectSubmission 完成。

## 4. GraphExec、module owner 与 backing 的区别

固定版本的 `GraphExecOwner` 字段：

```rust
struct GraphExecOwner {
    exec: Option<driver::GraphExec>,
    census: GraphCensus,
    device: Device,
    _retained_owners: Vec<Arc<dyn Any + Send + Sync>>,
}
```

其 Drop 顺序：
1. `drop(self.exec.take())`；
2. `self.device.graphs().dropped(self.census)`；
3. 字段随后析构，包括 `_retained_owners`。

`_retained_owners` 是外部 kernel module owner，例如 `Arc<PeerModule>`，用于确保 kernel module 在 GraphExec 生命周期内存活。

但它不是：
- 全部输入/输出 Allocation 的集合；
- pinned host staging backing；
- host/device mirror 的完整租约；
- 上层 compiled plan / tensor 的通用 lease。

`DirectExternalOp` 的 unsafe 契约要求所有被参数指针引用的 device/mapped memory backing 活到 GPU completion。GraphExec quarantine 只保证 executable owner，不会自动把调用者的任意指针 backing 转成 Arc。

**结论：GraphExec ownership 与 backing ownership 是两个不同的所有权域。**

## 5. Runtime 正常错误返回：BindingLease 双重保护

Runtime 生产路径有更完整的租约机制。

### 5.1 Lease 建立时机

`submit_after_transfers_inner` 在 replay matching、graph update 和 issue 之前建立 Lease，至少纳入：
- `retained`；
- 每个 access Allocation；
- 每个 boundary timeline；
- 每个 stamp 的资源。

声明顺序使 unwind 时 `IssuedWork` 先 retire，Lease 后析构。

### 5.2 WholeStep 的 no_sync 选择

`encode` 通过：

```rust
let is_whole_step = work.list.has_cuda_external_ops();
let no_sync = is_whole_step || batch.is_host_gated();
```

保证 WholeStep / host-gated work 使用 `commit_no_sync` 与 `abandon_no_sync`。

### 5.3 commit_no_sync 失败

commit 错误时：
- forget retained Arc 的副本；
- 返回 `CallError::Unfenced`；
- 不把已发出 GPU 工作伪装成正常提交。

随后 `resolve_encoded_lease` 识别 Unfenced，把完整 BindingLease 移入 `QUARANTINED_LEASES`。

### 5.4 issue 中途失败、但已有 partial prefix

若 `abandon_no_sync` 成功返回 fenced submission，且这是 WholeStep：
- forget retained Arc 副本；
- forget fenced submission；
- 返回 Unfenced。

原因是 partial prefix 不能被包装为普通 committed completion，否则 coordinator 可能错误打开 start_gate。

若 abandon 本身无法 fence，则 no_sync 错误也转成 Unfenced。Lease 最终仍由 `resolve_encoded_lease` quarantine。

### 5.5 Runtime 正常返回路径结论

在错误被正确映射为 `CallError::Unfenced` 的前提下，Runtime 路径同时保留：
- GraphExec：CUDA backend 的 `QUARANTINED_EXECS`；
- backing/plan/timeline/stamp：Runtime 的 `QUARANTINED_LEASES`。

这是本轮确认的正常错误返回闭环。

## 6. panic / unwind：BatchFence 风险

### 6.1 析构顺序

`DirectBatch` 的第一个字段是 `fence: BatchFence`。源码注释明确要求它先析构，以便在其他资源析构前同步 stream。

`BatchFence::drop`：

```rust
impl Drop for BatchFence {
    fn drop(&mut self) {
        if let Some(stream) = &self.stream {
            let _ = stream.synchronize();
        }
    }
}
```

它没有检查同步结果，也没有访问或隔离 DirectBatch 的：
- `replayed`；
- `host_gated`；
- 外层 retained backing。

### 6.2 host-gated panic

如果 Graph Launch 已成功、host-gated graph 仍停在 start_gate，而 panic 绕过 `abandon_no_sync`：
- BatchFence Drop 会调用 stream.synchronize；
- 该同步可能一直等待 host gate；
- host_gated permit 尚未析构，因为 BatchFence 是先析构的字段；
- panic unwind 因此可能卡在 Drop 中，形成死锁。

### 6.3 synchronize 返回错误

若 synchronize 返回错误：
- BatchFence 忽略错误；
- 后续字段析构会释放 batch 内 replayed Arc；
- host-gated guard 也会按普通 Drop 路径释放；
- 没有进入 `quarantine_execs` 的明确动作。

若此时 CUDA 工作仍可能访问 graph 或 backing，就存在隔离不足风险。具体是否仍在执行必须按 CUDA error code 判定；不能将任意 synchronize error 自动视为 GPU 已停止。

### 6.4 Graph replay Event 未成功记录的特殊窗口

`DirectBatch::replay` 的顺序是：
1. `cuGraphLaunch` 成功；
2. 将 GraphExec Arc 放入 `self.replayed`；
3. arm BatchFence；
4. 记录 `graph.launched` Event。

若在第 1 步后、完成 Event Record 前发生 panic：
- batch 的 replayed Arc 在 unwind 后可能释放；
- graph 的 launched Event 仍可能是上一次 replay 的状态；
- 后续缓存逻辑若仅依据该 Event 判断 graph idle，不能据此证明这一次 launch 已完成。

这使 panic + event-record 未完成的组合值得单独做故障注入。它是控制流风险推断，不是已复现的 GPU UAF。

## 7. 专用 API 自身的 panic 边界

`launch_whole_step_no_sync` 在 Graph Launch 成功后建立局部 `replayed` Arc，但没有独立 RAII guard 在 panic 时执行 quarantine。

正常的 post-launch API 调用以 Result 返回错误，错误分支会 quarantine；然而如果 post-launch 内部调用发生 Rust unwind，局部 `replayed` 与 host-gated guard 会按普通 Drop 处理。

函数签名也没有接收 backing lease，因此即使 GraphExec Arc 被保留，调用者的 backing 仍依赖外层作用域。

当前仓库代码搜索没有发现内部调用者，所以不能把这个函数的 panic 风险描述为已经发生在生产 Runtime；它首先是专用 API 的调用契约与未来调用者风险。

## 8. CUDA Event 销毁与 EventPool

### 8.1 end Event

专用 WholeStep 入口通过 `pool.acquire_sync` 取得普通 Event，而不是自动回池的 PooledEvent。

post-launch 失败时，局部 end Event 析构，`Event::drop` 调用 `cuEventDestroy`。它不会被误放回 sync ready pool。

NVIDIA 官方 CUDA Driver API 明确规定：
- Event 可以在尚未完成时销毁；
- 销毁调用不等待 Event 完成；
- 相关资源在异步执行完成时释放。

因此，**销毁未完成 end Event 本身不构成提前释放其 driver event 内部资源的证据**。

官方文档：
- [CUDA Driver API 13.5 — Event Management / cuEventDestroy](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__EVENT.html)
- [CUDA Driver API 13.1.1 — Event Management](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-driver-api/group__CUDA__EVENT.html)

### 8.2 host-gated done Event

done Event 使用 PooledEvent：
- Drop 时调用 `release_stream_sync`；
- query 确认完成才进入 ready；
- 未完成或 query 出错进入 `in_flight`；
- 后续 acquire 再次 query，未完成或错误不会作为 ready 复用。

因此，done Event 已成功记录但仍在执行时，不会直接回到可复用队列。

### 8.3 Event Record 错误码的保留问题

NVIDIA 文档同时提示，Event API 可能返回之前异步 launch 的错误。因此，Event Record 返回错误不总能仅凭返回值确认错误一定来自本次 record 操作。

需要在故障注入/驱动测试中区分：
- 本次 record 未被排入；
- 前序异步错误被本次 API 暴露；
- 当前 stream/context 已 fault。

当前源码没有对所有这些来源建立细粒度区分。

## 9. GraphPool quarantine 的安全性

### 9.1 GraphExecOwner 正常析构

`GraphExecOwner::drop` 先销毁 GraphExec，再调用 `GraphPool::dropped(census)`。

### 9.2 quarantine

`QUARANTINED_EXECS` 是进程级静态 `Mutex<Vec<Arc<GraphExecOwner>>>`。隔离对象不会因提交栈局部变量析构而释放。

只要 quarantine 中保留 Arc：
- GraphExec 不会被 GraphExecOwner Drop 销毁；
- GraphPool census 不会被提前归还；
- module owners 也继续被 GraphExecOwner 保留。

这属于安全优先的永久隔离，会牺牲长期资源容量。

### 9.3 与 CUDA 异步销毁语义的关系

NVIDIA Driver API 对 `cuGraphExecDestroy` 的说明是：若 executable graph 仍在 flight，不会终止执行，而是在完成后异步释放。

这意味着驱动本身提供延迟释放，但源码的 GraphPool census 是在 `GraphExecOwner::drop` 返回后立即归还。若某条异常路径绕过 quarantine，且 GraphExec 仍在 flight，GraphPool 的软件账本可能早于驱动实际资源释放而下降。

因此，不能把 `cuGraphExecDestroy` 的异步释放保证当成 GraphPool accounting 也安全的证明。

官方文档：
- [CUDA Driver API 13.5 — Graph Management / cuGraphExecDestroy](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__GRAPH.html)

## 10. 失败矩阵

| 场景 | GraphExec | host-gated permit | backing / lease | 判断 |
|---|---|---|---|---|
| 专用 API：Graph Launch 前失败 | 未进入 replayed quarantine | 若已取得则正常析构 | 由调用者持有 | A：源码控制流 |
| 专用 API：Launch 成功、done/end Event Record 失败 | QUARANTINED_EXECS | forget | 没有函数内 BindingLease，调用者必须保留 | A：源码控制流 |
| 专用 API：Launch 成功、Flush 失败 | QUARANTINED_EXECS | forget | 调用者必须保留 | A：源码控制流 |
| 专用 API：成功返回 | DirectSubmission 持有 Arc | release_when(done query) | 调用者仍须持有 backing 至 completion | A：源码控制流 |
| Runtime WholeStep：commit_no_sync 失败 | backend quarantine | forget / 保留 | BindingLease quarantine | A：跨文件控制流 |
| Runtime WholeStep：partial prefix + abandon_no_sync 成功 | fenced submission 被 forget；GraphExec 保留策略由对应路径决定 | no_sync | retained 被 forget，BindingLease quarantine | A：跨文件控制流 |
| Runtime WholeStep：issue 后 panic | BatchFence Drop 尝试 synchronize | 普通 Drop；可能因 sync 卡住 | 取决于 unwind 及 Lease 栈顺序 | B：条件性风险 |
| BatchFence synchronize 失败 | 不主动 quarantine replayed | 不主动 forget | 不主动 quarantine | A：析构行为；安全影响待错误码验证 |
| end Event 未完成时销毁 | Driver 异步释放 Event 资源 | 不适用 | 不保护 backing | A：NVIDIA 文档 |
| GraphExecOwner 正常 Drop | cuGraphExecDestroy | 不适用 | 仅保留 module owner | A：源码 + Driver API |
| GraphExec 进入静态 quarantine | Arc 保留，Drop 不执行 | 单独处理 | 不自动包含 backing | A：源码 |

## 11. 结论分级

### A 级：固定 Commit 源码直接证实
- 专用 `launch_whole_step_no_sync` 在 Launch 成功后立即 clone GraphExec Arc。
- post-launch Result 错误会 quarantine GraphExec 并 forget host-gated permit。
- 专用 API 没有通用 BindingLease 参数。
- GraphExecOwner 保留 module owners，但不持有通用 Allocation backing。
- Runtime WholeStep 实际通过 `issue_whole_sequence` + `batch.replay` 进入，不是调用专用函数。
- Runtime 在 issue 前建立 BindingLease，Unfenced 时进入 QUARANTINED_LEASES。
- BatchFence Drop 调用 stream.synchronize 并忽略错误。
- GraphExecOwner Drop 先 destroy executable，再释放 GraphPool census。
- PooledEvent 未完成/查询错误时进入 in_flight，而不是 ready。

### B 级：跨文件控制流推断
- Runtime 正常 Unfenced 返回路径形成 GraphExec 与 BindingLease 双重保留。
- panic 绕过 no_sync abandon 时，BatchFence 可能对 parked host-gated stream 做同步，造成阻塞。
- BatchFence 忽略同步错误可能使 replayed Arc 和 host-gated guard 在没有显式 quarantine 的情况下析构。
- 如果 GraphExec 在仍 flight 时最终 Drop，GraphPool census 可能早于驱动异步资源释放而归还。

### C 级 / 待实验
- BatchFence synchronize 的哪些错误码代表 GPU 确定停止执行，哪些仍需保守隔离。
- panic + Event Record 未完成是否能在真实 CUDA 上触发 graph idle 状态误判。
- 专用 API 是否有仓库外调用者，以及这些调用者是否正确保留 backing。
- Event Record / Graph Launch API 报告前序异步错误时，本次操作是否已经排队的精确边界。

## 12. 修复建议

### P0：为 DirectBatch 增加 panic-safe issued-work guard

不能只依靠 `BatchFence::drop` 做兜底同步。需要一个知道以下状态的 RAII guard：
- Graph Launch 是否成功；
- completion Event 是否成功记录；
- 是否 host-gated；
- 当前 replayed GraphExec 集合；
- backing lease / retained owner。

若 unwind 时不能取得完成证明，Drop 应采取保守隔离，而不是忽略 synchronize 错误后释放资源。

### P0：BatchFence Drop 区分 host-gated

当 batch 已有 host-gated work 时，Drop 不应无条件同步可能停在 host gate 的 stream。必须保证 unwind 也能走 no-sync quarantine 语义。

### P1：专用 API 接受明确的 backing lease

建议将调用者 backing ownership 作为参数传入专用入口。成功时交给 DirectSubmission；IssuedUnfenced 时直接转入对应 quarantine。不要只通过错误枚举要求调用者在返回后自行补救。

### P1：GraphPool census 只能在可证明完成后归还

如果 GraphExec 在 flight 状态下 destroy，不能仅因 cuGraphExecDestroy 返回就认定软件 census 对应资源已释放。异常销毁路径应继续保持账本隔离，或通过明确完成证明再归还。

### P2：故障注入矩阵

需要新增测试点：
1. Graph Launch 成功后、graph.launched Event Record 前 panic。
2. graph.launched Event Record 成功后、done Event Record 前 panic。
3. done Event Record 成功后、end Event Record 前 panic。
4. end Event Record 成功后、Flush 失败。
5. host-gated graph parked 时 unwind。
6. BatchFence synchronize 返回不同 CUDA error code。
7. quarantine 后确认 GraphExec、module owner、backing lease、GraphPool census 均仍存活。
8. completion 确认后验证 EventPool / GraphPool 正常回收。

CPU panic 测试只能验证 Rust 栈展开与 Lease 顺序，不能替代 CUDA hardware fault injection。

## 13. 下一轮任务

1. 深入追踪 `issue_whole_sequence` 的 GraphHold / retained / Replay cache 生命周期，明确 reservation 在正常完成、panic、quarantine 时的归还时机。
2. 核查 `cuGraphLaunch`、`cuEventRecord`、`cuStreamQuery`、`cuStreamSynchronize` 的异步错误传播边界。
3. 设计并实现 panic-safe DirectBatch ownership guard 的最小补丁方案（先研究，不直接修改上游）。
4. 检查所有 GraphPool eviction / idle 判断是否可能观察到未记录本次 launch 的旧 Event。
5. 对照固定 Commit 建立可执行的 CUDA 故障注入测试计划。

---

研究基线：`d55e0b301857fac8f44dfac7db367a4d32c02b81`  
研究归档前一 Commit：`ecae4282fefc2ff898a845c2365b2537217ee056`  
本报告为静态源码审计；没有将推断或待实验风险写成已复现 Bug。
