# Phase A：Graph Launch 后 Completion Event Record / Flush / Submission 失败资源安全审计

> 研究对象：`magnitudedev/magnitude`  
> 固定上游 Commit：`d55e0b301857fac8f44dfac7db367a4d32c02b81`  
> 研究仓库：`czp3200-code/MaxHermes-Magnitude-Research`  
> 前置报告：`reports/Phase-A-BindingLease-GraphExec-Lifecycle.md`  
> 本报告范围：cuGraphLaunch 成功后，Event Record、Flush、Submission 交接/构造失败时的资源安全。  
> 状态：固定 Commit 静态源码审计；未声称执行了 GPU 故障注入。

## 0. 结论摘要

在常规 `DirectBatch::commit/commit_no_sync/abandon/abandon_no_sync` 路径中，源码构造了两层互补保护：

1. CUDA 执行对象由 `DirectSubmission.replayed: Vec<Arc<GraphExecOwner>>` 保留；无法取得完成证明时进入进程级 `QUARANTINED_EXECS`。
2. Runtime 资源由提交前建立的 `BindingLease` 保留；错误被归类为 `CallError::Unfenced` 时进入 `QUARANTINED_LEASES`。

因此，**已被正确归类为 Unfenced 的 Graph Launch 后失败，不会仅因本地 Submission 构造失败就立即释放 GraphExec 或 Lease 资源。**

但“所有失败分支严格闭环”仍不能无条件宣布完成：
- 非 host-gated 路径允许在 End Event Record / Flush 失败后退回 `stream.synchronize()`；只有同步也失败才 Unfenced。该策略依赖 CUDA 错误语义：同步成功证明队列已结束；同步报告设备/上下文故障时，源码将其视为执行已终止。
- `launch_whole_step_no_sync` 是独立特殊入口：其 GraphExec 会在 post-launch 失败时隔离，host-gated permit 被 forget；该入口的调用者侧 Lease/其他 backing 所有权交接必须继续单独核实，不能直接套用普通 `resolve_encoded_lease` 结论。
- CUDA Driver 对已记录但未完成 Event 调用 `cuEventDestroy` 的异步资源语义，本文只确认源码行为，不把它扩大成驱动规范结论。

## 1. 固定 Commit 源码证据

所有链接均固定到 `d55e0b301857fac8f44dfac7db367a4d32c02b81`。

| 文件 | 关键范围 | 审计对象 |
|---|---:|---|
| [backends/cuda/src/direct.rs](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/direct.rs#L2530-L2617) | 2530–2617 | replay：Graph Launch、replayed Arc、launch Event、host-gated Flush |
| [direct.rs](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/direct.rs#L2617-L2855) | 2617–2855 | commit / abandon / end / whole-step 特殊路径 |
| [direct.rs](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/direct.rs#L2885-L3015) | 2885–3015 | DirectSubmission 完成、Drop、GraphExec quarantine |
| [driver.rs](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/driver.rs#L1260-L1310) | 1260–1310 | Stream query / WDDM flush |
| [driver.rs](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/driver.rs#L1330-L1455) | 1330–1455 | Event record/query/synchronize/Drop |
| [executor.rs](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/executor.rs#L20-L270) | 20–270 | EventPool、PooledEvent、未完成 Event 的 in-flight 管理 |
| [runtime/native/cuda.rs](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/runtime/src/native/cuda.rs#L150-L245) | 150–245 | commit_no_sync / abandon_no_sync / Unfenced 转换 |
| [runtime/native/mod.rs](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/runtime/src/native/mod.rs#L4295-L4430) | 4295–4430 | Lease 建立、IssuedWork、route 接管、allocation fence 发布 |
| [runtime/native/mod.rs](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/runtime/src/native/mod.rs#L4613-L4698) | 4613–4698 | resolve_encoded_lease、Upload Mirror 独立路径 |
| [runtime/native/graph_replays.rs](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/runtime/src/native/graph_replays.rs#L35-L75) | 35–75 | BindingLease 与 QUARANTINED_LEASES |
| [runtime/completion.rs](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/runtime/src/completion.rs#L1-L160) | 1–160 | DeviceCompletion::retire、Committed / RouteSubmission 语义 |

## 2. Graph Launch 与 replayed 所有权的先后顺序

`DirectBatch::replay` 的关键顺序：

1. `ensure_started()`。
2. 对 host-gated graph 获取 flight permit。
3. `graph.exec.raw().launch(&self.stream)`。
4. Launch 成功后，把 `graph.exec.clone()` 放入 `self.replayed`（Arc identity 去重）。
5. `self.fence.arm(&self.stream)`。
6. 记录 `graph.launched` Event。
7. 对 host-gated 情况记录 done Event 并 Flush。

这意味着：**Graph Launch 成功后、后续 launch Event Record 失败之前，GraphExec 已经进入 batch.replayed 的强引用集合。** 该顺序是后续 quarantine 能覆盖已发出 Graph 的必要前提。

## 3. DirectBatch::end 的失败状态机

`commit()` 调用 `end(true)`；`commit_no_sync()` 调用 `end(false)`。`abandon` 两个版本在 `started == false` 时 disarm fence 并返回 None；已经发出工作则走 end。

`end` 取得 host_done / end Event，依次执行：
- 必要时记录 start Event；
- host_done Event Record（若有）；
- end Event Record；
- `stream.flush_submission()`。

### 3.1 Event Record 或 Flush 全部成功

返回 `DirectSubmission`，其中持有：
- `end: Some(end)`；
- `replayed: Vec<Arc<GraphExecOwner>>)。

之后由 `DirectSubmission.completed/finish` 查询或同步 end Event。Drop 时再次确认完成；完成才回收 Event，且提交对象释放 replayed GraphExec Arc。

### 3.2 Record / Flush 失败，sync_on_error = false

源码行为：
- `fence.disarm()`：阻止 BatchFence 析构时同步 stream。
- `mem::forget(host_gated)`：不释放可能仍有 parked work 的 host-gated permit。
- `quarantine_execs(replayed)`：GraphExec 强引用进入全局隔离。
- 返回错误，不构造 DirectSubmission。

Runtime 的 `cuda::encode` 在 host-gated / whole-step work 选择 no_sync 路径。commit_no_sync 失败会转成 `CallError::Unfenced`；随后 `resolve_encoded_lease` 将 BindingLease 移入 `QUARANTINED_LEASES`。因此普通 Runtime 路径形成 GraphExec + Lease 双隔离。

### 3.3 Record / Flush 失败，sync_on_error = true

源码会执行 `stream.synchronize()`：
- 同步成功：返回原始 Record/Flush 错误；因为队列已被同步，replayed Arc 可正常释放，Lease 不必隔离。
- 同步失败：forget host_gated、quarantine GraphExec，并返回 `ExecutionError::IssueAndCompletionFailed`。
- `cuda::commit_batch_error` 将 IssueAndCompletionFailed 映射为 `CallError::Unfenced`；Runtime 随后隔离 Lease。

这是有意区分：普通工作可尝试同步恢复；host-gated 工作不能在可能 parked 的情况下同步等待，否则会造成死锁。

## 4. Flush 的精确语义

固定版本 `Stream::flush_submission`：
- Windows：调用 `self.query()`。
- 非 Windows：直接 `Ok(())`。
- `classify_query_status` 把 CUDA_SUCCESS 分类为完成、CUDA_ERROR_NOT_READY 分类为未完成但成功；只有真实驱动/设备错误才返回 Err。

因此：
- WDDM 的 NOT_READY 不是 Flush 失败。
- Flush 返回 Err 不能推导“GPU 未执行”。
- Linux 等非 Windows 的这个 flush 函数本身不会制造失败分支；Event Record 仍可能失败。

## 5. Event 对象在失败时的命运

### 5.1 End Event

`end` 使用普通 `Event`，不是 `PooledEvent`。当闭包在 `end.record` 或 Flush 处返回 Err，局部 end Event 被析构；`Event::drop` 调用 `cuEventDestroy`。它不会进入 `release_sync`，因此不会被当作完成事件直接放回 sync EventPool。

本报告只确认这个源码事实。CUDA Driver 对已记录、尚未完成 Event 的 destroy 行为仍需以对应版本官方 API 规范核对；不能从 RAII 实现单独推导底层异步销毁保证。

### 5.2 Host-gated done Event

host_done 使用 `PooledEvent`。其 Drop 调用 `release_stream_sync`：
- 先 query；
- 未完成或 query 出错时放入 `stream_sync.in_flight`；
- 只有 query 确认完成才放入 ready；
- 后续 acquire 会再次 query in_flight，错误按未完成处理。

因此该 Event 不会因为提交失败就直接作为 ready Event 被重用。host-gated permit 在 no_sync 失败时被 forget，避免过早放开内存管理 gate。

## 6. BindingLease 与 Submission 构造交接

`submit_after_transfers_inner` 在 replay match/update/issue 前建立完整 Lease，保留 retained plan、所有 access Allocation、Timeline 和 Stamp。声明顺序刻意使 unwind 时先退休 IssuedWork，再释放 Lease。

成功编码后：
1. `resolve_encoded_lease` 返回 `(Arc<RouteSubmission>, lease)`；
2. 将 route 放入 `IssuedWork`；
3. 发布每个 allocation 的 device-use completion fence；
4. 释放 permits；
5. `issued.take()` 将 route 交给 NativeSubmission；
6. NativeSubmission 持有 Lease。

若在 route 已交给 IssuedWork、但 NativeSubmission 构造/后续步骤前发生 unwind，`IssuedWork::drop` 调用 `route.retire()`，然后局部 Lease 才析构。源码测试 `unwinding_after_issue_retires_the_work_and_releases_submission_locks` 验证了 issue 后注入 panic 会退休工作并释放 order lock / allocation permit（该测试使用 CPU backend，不是 CUDA 故障注入）。

`NativeSubmission::drop` 调用 `route.retire()`；`DeviceCompletion::retire` 等待 `ended()`，并把成功或错误都视为 work 已结束。这里的安全语义依赖 completion trait 的明确契约：fault 表示设备不再执行该 work。CUDA DirectSubmission 的 Drop 在 end Event synchronize 失败时仍会 quarantine GraphExec，采取比 Lease 更保守的执行对象策略。

## 7. 独立 Upload Mirror 路径

`submit_upload_mirror` 不走 `submit_after_transfers_inner` 的通用 BindingLease：
- 先取得 host/device Allocation permits；
- encode 成功后发布 device-use completion；
- 如果 EncodeFailure 带 committed prefix，先为 Allocation 发布 completion；
- 若错误为 Unfenced，则创建 BindingLease，加入 host/device 两个 Allocation 并 quarantine。

这条路径的两块 backing 因此也会在 Unfenced 时保留。它需要与 Graph 内 memcpy-node 的 BindingLease 路径区分。

## 8. 失败矩阵

| 失败位置 | GPU 是否可能仍执行 | GraphExec | BindingLease / backing | 判断 |
|---|---|---|---|---|
| completion Event acquire / cross-stream wait 失败，Graph Launch 前 | 否（本 batch 尚未 launch） | 正常释放 | 正常释放 | 已证实：NotSubmitted / 未 issue |
| cuGraphLaunch 本身返回失败 | 未证实成功提交；API 返回失败 | 不应把该次 launch 计为已提交 | 走未提交错误路径 | 需以驱动 API launch 失败语义为界 |
| cuGraphLaunch 成功，随后 graph.launched Event Record 失败 | 是 | replayed 已持有；随后由 abandon/end 路径接管 | 若无法建立 fence 则 Unfenced quarantine | 已证实控制流 |
| end Event Record 失败，no_sync | 是 | QUARANTINED_EXECS | encode 返回 Unfenced 后 QUARANTINED_LEASES | 已证实 |
| end Event Record 失败，sync_on_error | 同步前可能仍执行 | 同步成功则释放；同步失败则 quarantine | 同步成功则正常释放；失败则 Unfenced quarantine | 已证实控制流 |
| Event Record 成功、WDDM Flush 返回真实错误，no_sync | 是 / 状态不确定 | QUARANTINED_EXECS | QUARANTINED_LEASES | 已证实 |
| Event Record 成功、Flush 错误，sync_on_error | 同步前可能执行 | sync 成功释放；失败 quarantine | 同步成功释放；失败 quarantine | 已证实控制流 |
| end Event + Flush 成功，之后 Submission 交接前 unwind | 可能仍执行直到 end Event | IssuedWork::drop 调用 route.retire | Lease 在 retirement 后析构 | B级：跨文件控制流；有 CPU unwind 测试 |
| DirectSubmission Drop 时 end Event synchronize 失败 | 按 DeviceCompletion 契约，错误意味着工作 faulted/ended；但执行对象仍保守处理 | QUARANTINED_EXECS | NativeSubmission::drop 的 retire 之后 Lease 析构 | 依赖 fault == no-more-execution 契约 |
| whole-step 专用入口 post-launch Event/Flush 失败 | 是，且可能 parked | 立即 quarantine GraphExec | host_gated permit forget；调用者 backing/Lease 交接需专项确认 | 尚未证明调用者侧所有权闭环 |

## 9. 结论分级

### A 级：固定 Commit 直接源码证实
- Graph Launch 成功后，replayed GraphExec Arc 在后续 graph-launched Event Record 前进入 batch.replayed。
- no_sync 的 end Event Record / Flush 失败会 disarm BatchFence、forget host_gated、quarantine GraphExec。
- 普通 Runtime 将 no_sync 失败映射为 Unfenced，`resolve_encoded_lease` quarantine BindingLease。
- sync_on_error 路径在 Record/Flush 失败后尝试 stream.synchronize；同步失败会 GraphExec quarantine 并转成 Unfenced。
- WDDM flush 通过 stream query；NOT_READY 是成功的未完成状态。
- End Event 失败局部析构，不进入 sync EventPool；host_done PooledEvent 未完成时进入 in_flight 而非 ready。
- 独立 Upload Mirror 的 Unfenced 分支会隔离 host/device 两个 Allocation。
- IssuedWork 在 unwind 时先 retire route，再允许 Lease 释放。

### B 级：跨文件控制流推断
- 普通 NativeSubmission 路径在已确认 Unfenced 分支形成 GraphExec 与 BindingLease 双隔离。
- Event Record/Flush 后的 Submission 交接 panic，由 IssuedWork retirement 保护资源。
- EventPool 对未完成 host_done Event 的 in_flight 管理避免提前复用。

### 未完成 / 不应夸大
1. `launch_whole_step_no_sync` 的调用者侧所有 backing / Lease 生命周期。
2. CUDA Driver API 对已记录但未完成 Event 的 `cuEventDestroy` 精确保证。
3. 所有 `cuGraphLaunch` driver error 是否能严格判定“绝无部分提交”。
4. Windows WDDM 真实设备故障下，query / synchronize / context fault 的每一种错误码语义。
5. 尚无本轮真实 CUDA 注入实验；CPU panic 测试不能替代 CUDA 故障注入。

## 10. 下一轮建议的精准续查

1. 追踪 `launch_whole_step_no_sync` 的所有实际调用者，证明错误返回时 graph、retained backing、GraphHold、Lease 的所有者。
2. 固定 CUDA Driver API 文档版本，核验 `cuEventDestroy` 在未完成 Event 上的语义。
3. 追踪 `GraphExecOwner::drop` 与 GraphPool census 归还时机，确认隔离对象永不提前回池。
4. 逐个核对 CUDA 错误码分类，特别是 launch 返回错误、event record 返回错误、stream query 返回真实错误、event synchronize 返回 context fault。
5. 对 `FAIL_AFTER_PUBLICATION` 的 CUDA 对应路径做测试设计；当前固定 Commit 的 unwind 测试是 CPU backend。

---

研究基线：`d55e0b301857fac8f44dfac7db367a4d32c02b81`  
研究仓库归档：本报告独立文件；后续必须回读确认内容与 commit。
