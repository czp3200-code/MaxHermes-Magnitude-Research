# Phase A：BindingLease 所有权转移与 GraphExec 生命周期闭环

> 研究对象：`magnitudedev/magnitude`  
> 固定上游 Commit：`d55e0b301857fac8f44dfac7db367a4d32c02b81`  
> 本轮范围：BindingLease、CUDA Graph 参数绑定、GraphExec/DirectSubmission 生命周期、失败与隔离  
> 状态：源码复核进行中；本文只记录已取得固定 Commit 证据的结论，不把未完成的失败矩阵审计写成最终结论。

## 0. 证据纪律

所有上游源码链接均固定到上述 Commit。发布说明、默认分支及其他 Commit 只可作为线索，不能覆盖固定版本证据。

## 1. 核心结论（当前已证实）

Magnitude 至少有两套互补但不同层次的生命周期机制：

1. **资源所有权层**：`BindingLease` 保存 `Arc<dyn Any + Send + Sync>`；Graph replay 缓存的 `WeakDep` 只负责失效检测，不负责延长资源寿命。
2. **CUDA 执行对象层**：`GraphExecOwner` 被 `DirectGraph` 与已提交的 `DirectSubmission` 共同持有；提交对象用结束 Event 证明执行完成；无法证明完成时隔离 GraphExec。
3. 两者不能互相替代：资源 Lease 不等于 GraphExec 所有权；GraphExec 的 Arc 计数也不等于 GPU 已完成。

## 2. BindingLease：强引用与弱依赖分工

固定源码：[`runtime/src/native/graph_replays.rs`](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/runtime/src/native/graph_replays.rs)

关键定义：
- `OwnedDep = Arc<dyn Any + Send + Sync>`
- `WeakDep = Weak<dyn Any + Send + Sync>`
- `BindingLease { owned: Vec<OwnedDep> }`
- `Shaped { key, launch_bound, word_bound, deps: Vec<WeakDep> }`
- `QUARANTINED_LEASES: Mutex<Vec<OwnedDep>>`

含义：
- `BindingLease` 是本次提交的完成期资源租约。
- `Shaped.deps` 是缓存绑定的非拥有型依赖，资源销毁后可令绑定失效，但不 pin 住内存。
- `BindingLease::quarantine` 把租约内所有强引用转移到进程级隔离容器。

## 3. Lease 的建立时序

固定源码：[`runtime/src/native/mod.rs#L4295-L4422`](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/runtime/src/native/mod.rs#L4295-L4422)

`submit_after_transfers_inner` 在任何 Graph 匹配、更新或执行发出之前，向 Lease 加入：
- `retained.clone()`：形成的程序/计划等保留对象；
- `access` 中的每个 Allocation；
- 所有 timeline；
- 所有 stamps。

源码注释明确要求：Lease 必须在 replay 匹配、更新、issue 之前完整建立；并且变量声明顺序被刻意安排，使 unwind 时先退休已发出的工作，再释放 Lease。

这条时序非常关键：不能把 Lease 建立推迟到 `cuGraphLaunch` 之后。

## 4. Upload Mirror：绑定地址不等于拥有内存

固定源码：
- [`backends/cuda/src/direct.rs#L996-L1035`](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/direct.rs#L996-L1035)
- [`backends/cuda/src/direct.rs#L1730-L1825`](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/direct.rs#L1730-L1825)
- [`runtime/src/native/cuda.rs#L1480-L1605`](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/runtime/src/native/cuda.rs#L1480-L1605)

已确认：
- Upload Node 保存 placeholder 地址、当前 host/device 地址、资源身份、字节数和 enabled 状态。
- `bind_upload_at` 在绑定参数改变时调用 GraphExec 的 `set_upload`。
- `disable_upload_at` 在禁用动态绑定前恢复永久 4-byte placeholder，再关闭节点。
- `shaped` 将 Host/Device Mirror 身份、地址、长度写入 launch binding key。
- `collect_segment_deps` 对 host 与 device allocation 收集 WeakDep。
- `bind_launches` 完成 Graph 参数绑定；其后通过 `batch.replay(graph)` 发出执行。

关键推论：GraphExec 内保存 memcpy 节点的地址参数，不意味着 GraphExec 拥有这些地址对应的 Allocation。实际存活由提交 Lease / 其他强所有者保证。

注意：Graph 内嵌 memcpy node 与独立的 `submit_upload_mirror` 是两条不同执行路径，不能混为一谈。

## 5. GraphExecOwner 与 DirectSubmission

固定源码：
- [`backends/cuda/src/direct.rs#L1490-L1535`](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/direct.rs#L1490-L1535)
- [`backends/cuda/src/direct.rs#L2552-L2613`](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/direct.rs#L2552-L2613)
- [`backends/cuda/src/direct.rs#L2884-L3015`](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/direct.rs#L2884-L3015)

已证实的所有权关系：
- `DirectGraph` 持有 `Arc<GraphExecOwner>`。
- `DirectBatch::replay` 成功调用 Graph Launch 后，把 `graph.exec.clone()` 放入 batch 的 `replayed` 集合（按 Arc 身份去重）。
- `DirectSubmission` 接收这组 Arc，直到提交完成或进入隔离。
- `GraphExecOwner::drop` 先销毁 driver GraphExec，再把 census 归还 GraphPool。

Completion 证明：
- `DirectSubmission::completed` 使用 end Event 的 query；
- `finish` 使用 end Event synchronize；
- Drop 时若尚未标记完成，则尝试 synchronize end Event；
- 同步失败时，把仍持有的 GraphExec Arc 移入 `QUARANTINED_EXECS`；
- 完成时才回收 end/start/marks Event。

因此，正常 GraphExec 回收至少要求：GraphExec 的所有强持有者释放，并且提交侧已经证明 GPU 执行完成。仅仅从 Graph 缓存移除对象，不足以证明可安全销毁。

## 6. Graph 缓存驱逐与 pending_drop

固定源码：[`runtime/src/native/graph_replays.rs`](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/runtime/src/native/graph_replays.rs)

`ReplayEntries.pending_drop` 专门保存已从缓存驱逐、但仍可能处于执行中的 Graph 实例。源码注释指出：对销毁可能在 driver context mutex 下同步的后端（`!G::updates_in_flight()`），驱逐对象要等到 `graph.idle() == Ok(true)` 后再回收。

CUDA 的 `DirectGraph::idle` 通过其最近一次 launch 的 Event query 判断。绑定参数更新也要求图 idle，避免在 GPU 使用旧参数期间修改 GraphExec。

这意味着：
- `pending_drop` 解决缓存驱逐与设备执行重叠的问题；
- `DirectSubmission.replayed` 解决提交仍在执行时 GraphExec 所有者释放的问题；
- 两条保护路径处于不同层级。

## 7. 部分失败与资源隔离：已确认的主干

固定源码：[`runtime/src/native/mod.rs#L4295-L4422`](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/runtime/src/native/mod.rs#L4295-L4422) 与 [`#L4613-L4626`](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/runtime/src/native/mod.rs#L4613-L4626)

`resolve_encoded_lease`：
- 将成功提交或带有已提交前缀的编码结果转成 RouteSubmission，并把 Lease 一起返回；
- 若返回错误属于 `CallError::Unfenced`，则调用 `lease.quarantine()`；
- 其他未提交错误返回 Err，局部 Lease 随作用域释放。

`IssuedWork` 在提交对象接管之前负责退休：unwind 时调用 `route.retire()`。成功路径通过 `issued.take()` 将 route 移交给 NativeSubmission。

重要边界：以上确认了主干分支，但尚未完成所有 CUDA issue 子步骤的故障注入矩阵，也尚未逐项证明每一种 event-record、flush、graph-update 失败的状态转移。不能据此宣称所有异常路径已经完全闭环。

## 8. 当前阶段的状态机草图

```text
准备绑定资源
    |
    v
建立 BindingLease（强引用）
    |
    v
匹配 Graph / 校验 WeakDep
    |
    v
必要时更新 GraphExec 参数（仅 idle graph）
    |
    v
cuGraphLaunch
    |
    +---- issue 前失败 ----> 未提交错误，Lease 可释放
    |
    +---- issue 后有 completion fence
    |                         |
    |                         v
    |                   RouteSubmission
    |                         |
    |                   NativeSubmission 持有 Lease
    |                         |
    |                   end Event 完成证明
    |                         |
    |                   退休执行 / 释放 Lease
    |
    +---- issue 后无 fence
                              |
                         Lease quarantine
                         GraphExec quarantine
```

此图是当前证据支持的主干模型；具体失败点和对象析构顺序仍需通过后续审计补齐。

## 9. 下一轮必须完成的审计

1. **失败点矩阵**：逐项追踪 graph update、cuGraphLaunch、Event record、WDDM flush、commit_no_sync、abandon_no_sync 的成功/失败后状态。
2. **双隔离是否一致**：核对 `QUARANTINED_LEASES` 与 `QUARANTINED_EXECS` 的触发条件是否在每一种 Unfenced 路径上成对覆盖；识别故意永久保留与可能遗漏。
3. **GraphExec 所有者集合**：检查 DirectGraph 缓存持有者、DirectSubmission 持有者、whole-step launch 路径以及 pending_drop 之间的交互。
4. **WDDM 特殊路径**：核对 `flush_submission`、`synchronize_direct` 与 `cuGraphUpload` 的实际调用次序及其失败语义；不能用较新版本的修复替代本 Commit。
5. **独立 Upload Mirror**：单独完成 `submit_upload_mirror` 的部分提交和 fence 失败审计。
6. **测试证据**：读取并归纳对应单元测试/故障注入测试；没有测试覆盖的推论标记为静态源码推断。

## 10. 结论分级

- **A级（固定 Commit 直接源码证实）**：Lease 使用 Arc；Graph cache deps 使用 Weak；Lease 在匹配/更新/issue 前建立；GraphExecOwner 由 Arc 共享；DirectSubmission 持有 replayed exec；结束 Event 用于完成查询/同步；Unfenced 时存在 Lease 与 Exec 隔离容器。
- **B级（跨文件控制流推断）**：正常资源释放依赖 NativeSubmission/Completion retirement；GraphExec 的安全销毁要求缓存/提交持有者退出且 GPU 完成；pending_drop 处理缓存驱逐与 in-flight 图的交叠。
- **待证实**：全部部分失败分支的无遗漏闭环、隔离容器是否可回收、每种异常情况下 Lease 与 Exec 是否严格成对隔离、WDDM 特定失败的完整回滚/保留策略。

---
研究基线：`d55e0b301857fac8f44dfac7db367a4d32c02b81`  
研究仓库：`czp3200-code/MaxHermes-Magnitude-Research`
