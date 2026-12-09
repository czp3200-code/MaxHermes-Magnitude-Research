# Phase A：BindingLease 所有权转移与 GraphExec 生命周期闭环（阶段性研究）

- 项目：MaxHermes Local × Magnitude
- 研究阶段：Phase A
- 研究基线：`magnitudedev/magnitude`
- 固定 Commit：`d55e0b301857fac8f44dfac7db367a4d32c02b81`
- Commit 标题：`fix(cuda): retire stream state with cuStreamSynchronize in drain, graph upload, and graph cost calibration (#427)`
- 本文状态：源码核验阶段性结果；不代表 Phase A 全部关闭
- 证据原则：仅把固定 Commit 中可定位的源码作为事实；不把默认分支搜索结果或发布说明当作固定版本证据

## 1. 本轮目标与范围

不重复 Allocator、Blocks、HostMapped、NativeGraphPool、Completion 的基础研究，直接检查：

1. Upload Mirror → CUDA Graph memcpy node 的创建、参数绑定、Replay 与资源存活。
2. BindingLease 在匹配、更新、提交、完成之间的所有权转移。
3. `resolve_encoded_lease()` 对成功、可完成失败、Unfenced 失败的处理。
4. GraphExecOwner、DirectSubmission、quarantine 与 GraphPool census 的销毁顺序。

## 2. 核验后的核心结论

### 2.1 BindingLease 是 completion-owned 强引用集合

源码：`inference/seismic/runtime/src/native/graph_replays.rs`

- L32-L37：`OwnedDep = Arc<dyn Any + Send + Sync>`；`WeakDep = Weak<dyn Any + Send + Sync>`。
- L39-L69：全局 `QUARANTINED_LEASES` 保存无法确认完成的 Lease；`BindingLease` 内部以 `Vec<OwnedDep>` 持有资源；`quarantine(self)` 将强引用转入全局 quarantine。
- L44-L46 的类型注释明确说明 Lease 在 replay 前取得，之后移动到 committed submission，或在 unfenced partial issue 时隔离。

源码：`inference/seismic/runtime/src/native/mod.rs`

- L4295-L4324：`submit_after_transfers_inner` 在匹配、更新或发出 replay 之前，将 `retained`、全部 access allocations、timeline 对象和 stamp 对象放入 Lease。
- L4409：编码结果进入 `resolve_encoded_lease`。
- L4421：完成对象发布到各 allocation 的 `record_device_use` fence。
- L4453-L4458：构造 `NativeSubmission` 并把 Lease 移入其 `_lease` 字段。
- L4094-L4103：`NativeSubmission` 的字段包含 route、gates、barriers、`_lease`。
- L4128-L4134：`NativeSubmission::drop` 首先调用 `self.route.retire()`；随后 Rust 自动释放字段，Lease 因而晚于 route retirement 释放。

结论：Lease 不只是“帮忙延长 Arc 生命周期”，它将资源的释放边界绑定到 Submission 的 retirement 过程。

### 2.2 Upload Mirror 的 memcpy node 不拥有 Host/Device Allocation

源码：`inference/seismic/backends/cuda/src/direct.rs`

- L996-L1013：`UploadNode` 记录 placeholder 地址、动态源/目标 identity、地址、长度及 enabled 状态。
- L1029：`DirectGraphBuilder` 的 `retained_owners` 用于持有外部 kernel node 所需的 owner（例如 PeerModule）；注释明确指向 GraphExecOwner。
- L1096-L1098：`retain_owner` 以 Arc 去重持有外部 owner。
- L1104-L1130 附近：`upload` 把 HtoD memcpy node 放进 graph，并记录初始 placeholder 参数。
- L1442-L1480：`instantiate` 将 graph 实例化、上传并同步后，创建 GraphExecOwner；`retained_owners` 从 builder 转移到 owner。
- L1494-L1515：GraphExecOwner 持有 driver executable、census、Device 和外部 owner；Drop 先销毁 exec，再归还 graph census。
- L1733-L1785：`bind_upload` 比较 identity/address/bytes；变化时调用 `set_upload` 更新 memcpy node 参数。
- L1789-L1820：禁用 upload 时恢复永久 placeholder 并关闭节点。

关键区分：`UploadNode` 保存的是地址参数和身份标签；它不是 Host/Device Allocation 的强所有权容器。动态镜像内存的强引用由 submission 的 Lease / access 路径保障。

### 2.3 Upload Mirror 如何进入 Graph binding 与 replay

源码：`inference/seismic/runtime/src/native/cuda.rs`

- L885 附近：Graph DAG 构建遇到 `run.mirrors_upload` 时，从 `list.upload_mirror` 取得 Host/Device Allocation，构造 memcpy node。
- L1000-L1030：`launch_bound` 纳入 Host identity/address、Device identity/address 和 bytes；同时把 Host/Device weak refs 放入 deps。
- L1360-L1395：`bind_launches` 在 Launches 更新时调用 `graph.bind_upload`；无镜像数据时调用 `disable_upload`。
- L1540-L1608：`shaped` 和 `collect_segment_deps` 将镜像的身份/地址/长度纳入绑定描述，并收集弱依赖。

源码：`inference/seismic/runtime/src/native/graph_replays.rs`

- L399-L417 附近：GraphBinding 的 Bound 状态保存 launch、word 与 weak deps；`is_live` 通过 weak strong_count 检查依赖是否仍存活。
- L1176-L1229：`replay_with_deps` 在绑定不匹配时先标记 Unbound，执行 update；全部更新成功后才发布 Bound 元数据；更新失败则丢弃被部分修改的 graph instance。
- L1258-L1274：`unbind` 将相关绑定标记为 Unbound，并执行 backend-specific forget。
- L1295-L1330：被驱逐且仍在飞行中的 Graph instance 延迟进入 pending_drop，直到 idle。

结论：WeakDep 负责判断缓存绑定是否仍有效；BindingLease 负责确保当前 submission 使用的资源在 GPU 完成前不被释放。二者职责互补，不能互相替代。

### 2.4 GraphExec 所有权从 DirectGraph 转交到 DirectSubmission

源码：`inference/seismic/backends/cuda/src/direct.rs`

- L1494-L1515：`GraphExecOwner` 是实例化 CUDA GraphExec 的共享 owner；Drop 先执行 `drop(self.exec.take())`，再调用 `self.device.graphs().dropped(self.census)`。
- L1520-L1527：`DirectGraph` 持有 `Arc<GraphExecOwner>` 及 launch completion event。
- L1621-L1625：`DirectGraph::idle` 通过 `self.launched.query()` 判断此前 launch 是否完成。
- L2556-L2605：`DirectBatch::replay` 发起 graph launch；随后将 `graph.exec.clone()` 放入 batch 的 `replayed` 列表（同一 GraphExec 去重），并记录 launched event。
- L2870-L2898 附近：`DirectSubmission` 持有 replayed GraphExecOwner 列表，直到 end event 完成或进入 quarantine。
- L2987-L3008：Drop 检查 complete 标志；否则尝试 end event synchronize。若不能确认完成，调用 `quarantine_execs`；若完成，回收 end/start/marks events。
- L293-L303：`QUARANTINED_EXECS` 是进程级 GraphExec quarantine，防止仍可能执行的 GPU 工作遇到提前 `cuGraphExecDestroy`。

结论：调用方提前 drop DirectGraph 不会直接销毁正在执行的 GraphExec，因为 DirectSubmission 已经取得独立 Arc。只有 submission 完成并释放最后一个 owner 后，GraphExecOwner 才能 Drop。

### 2.5 resolve_encoded_lease 与部分失败

源码：`inference/seismic/runtime/src/native/mod.rs`

- L4613-L4628：`resolve_encoded_lease` 将成功编码或带 committed completion 的 EncodeFailure 归一化为 RouteSubmission，并把 Lease 一并返回。
- 若错误为 `CallError::Unfenced`，调用 `lease.quarantine()`。
- 其他错误返回 Err，局部 Lease 随作用域释放；这要求错误路径已经证明没有未受 fence 保护的 GPU 访问，或 committed 部分已经由 completion 管理。

源码：`inference/seismic/runtime/src/native/cuda.rs`

- L90-L103：`commit_batch_error` 将 `IssueAndCompletionFailed` 映射为 `CallError::Unfenced`，明确要求上层 quarantine BindingLease。
- `encode_upload_mirror` L348-L370：单独的 mirror copy 使用 DirectBatch；issue 失败后尝试 abandon 建立 fence，若 fence 也失败则返回 Unfenced。

重要区分：这里有两层 quarantine：
1. `BindingLease::quarantine` 保留 allocation、timeline、stamp 等 backing resources。
2. `quarantine_execs` 保留 GraphExecOwner，防止 executable 在不确定的 GPU work 仍在执行时被销毁。

二者不能混为同一个容器。

## 3. 已证实的生命周期链

正常 Graph replay：

`资源强引用进入 BindingLease`
→ `Graph binding 检查 WeakDep`
→ `必要时更新 memcpy/kernel 参数`
→ `cuGraphLaunch`
→ `DirectSubmission 持有 Arc<GraphExecOwner>`
→ `End Event`
→ `completion/retire`
→ `BindingLease 释放`
→ `最后一个 GraphExecOwner drop`
→ `GraphExec destroy`
→ `GraphPool census 归还`

异常链：

- 更新中途失败：GraphBinding 先 Unbound；失败后 discard instance，不发布半更新绑定。
- Launch 之前失败：若没有任何 GPU work issue，普通错误返回，Lease 可释放。
- GPU work 已 issue，但无法建立 completion fence：Lease quarantine；GraphExec 也必须 quarantine；不得按普通 Drop 销毁。
- 有 committed 部分且可证明完成：completion route 接管退休责任，Lease 随 submission 生命周期保存。

## 4. 固定 Commit 的额外 Graph 生命周期边界

固定 Commit 的提交说明和 diff 证实：

- `Device::drain` 对 compute 和 fill streams 分别先做 blocking synchronize，再做 direct synchronize。
- `DirectGraphBuilder::instantiate` 在 `cuGraphUpload` 后先 synchronize，再调用 `synchronize_direct`。
- Graph cost calibration 的 `prepared` 同样在 upload 后 direct synchronize。
- `idle_streams` 使用 stream query；图录制前显式检查 compute/fill 两条 stream 都 idle。

证据文件：
- `inference/seismic/backends/cuda/src/executor.rs`
- `inference/seismic/backends/cuda/src/direct.rs`
- `inference/seismic/backends/cuda/src/graph_cost.rs`
- `inference/seismic/runtime/src/native/cuda.rs`

此处是 Graph 生命周期闭环的前置条件：Graph 实例化和上传并非纯 CPU 元数据操作，上传会向 device stream 排入异步工作，因而必须先将 stream 状态退休，后续 graph recording 才能依赖 idle invariant。

## 5. 结论分级

### A. 源码直接证实

1. BindingLease 在 replay 匹配、更新、发出之前构建。
2. Lease 包含 retained owner、access allocation、timeline 与 stamp。
3. Upload Mirror 的 Host/Device identity、address、bytes 参与 CUDA graph binding。
4. WeakDep 只观察资源存活，不延长资源生命周期。
5. DirectSubmission 持有 GraphExecOwner 的 Arc，直到 completion。
6. 无法建立 completion fence 时，Lease 与 GraphExec 分别进入不同 quarantine。
7. GraphExecOwner Drop 先销毁 executable，再归还 graph census。
8. 固定 Commit 在 Graph upload 后显式退休 stream-level 状态。

### B. 源码支持的推论

1. BindingLease 与 GraphExecOwner 是两条并行的生命周期保护链：前者保护 Graph 引用的 backing resources，后者保护执行对象本身。
2. Graph cache 的 WeakDep 失效检查与 Submission Lease 强引用结合，避免缓存复用已释放地址，同时避免当前运行资源被提前回收。
3. Upload Mirror 的动态地址更新安全性依赖“先完成旧 graph launch，再更新参数”和“新 submission 在更新前已取得资源强引用”两项约束。

### C. 尚待进一步验证

1. `EncodeFailure::completion` 对每种 committed/uncommitted 失败形态的完整分支语义。
2. `submit_upload_mirror` 的独立 mirror-copy 失败路径中，所有 access permit、completion publication 和 Lease quarantine 的先后关系。
3. GraphExec 的底层 driver wrapper 最终如何调用 `cuGraphExecDestroy`，以及销毁期间 context mutex 的锁行为。
4. process-global quarantine 是否存在明确的回收/进程终止策略；目前观察到的是静态强引用容器，不应推断它会自动回收。
5. Graph replay 更新与多 submission 并发之间，`TakenGraphs`、checked_out、event query 和 driver context lock 的完整互斥证明。

## 6. 下一轮精确任务

不重复本报告已证实部分，继续：

1. 完整展开 `EncodeFailure::completion`、`Committed`、`IssuedWork` 的状态机。
2. 逐分支审计 `submit_upload_mirror`：Host/Device access、queue ordering、encode、partial completion、record_device_use、permit release。
3. 从 `DirectSubmission::drop` 继续追到底层 driver Event/GraphExec Drop，验证真实 CUDA API 销毁点。
4. 检查 GraphExec update 的 idle/query、`TakenGraphs` checkout 和 pending_drop 之间的竞争窗口。
5. 对每个异常出口列出：是否已 issue、是否有 fence、谁持有 allocation、谁持有 GraphExec、何时允许 Drop。


## 8. 深入补证：EncodeFailure、IssuedWork 与真实 GraphExec destroy

### 8.1 EncodeFailure 的 committed-prefix 语义

源码：`inference/seismic/runtime/src/native/mod.rs` L5028-L5048

`EncodeFailure` 有两个字段：
- `error`：编码/提交过程中发生的错误。
- `committed: Option<Committed>`：失败前是否已有一段设备工作真正提交。

`completion(self)` 的行为：
- `Some(submitted)`：返回 `Ok(RouteSubmission::Failed(IssuedFailure { submitted, issue }))`。这不是把错误吞掉，而是将已提交前缀包装成一个可等待的 completion；后续 completion outcome 才报告 issue。
- `None`：返回原始错误，表示完全没有提交任何设备工作。

因此，`resolve_encoded_lease` 的关键语义是：只要 committed-prefix 有 completion，Lease 就跟着 RouteSubmission 返回；完全未提交则可直接返回错误；Unfenced 不能进入普通释放路径，必须 quarantine。

### 8.2 IssuedWork 是 panic/unwind 的临时所有权桥

源码：`inference/seismic/runtime/src/native/mod.rs` L4295-L4324、L4409-L4458、L4762-L4778

`IssuedWork(Option<Arc<RouteSubmission>>)` 在 Lease 建立后声明，编码成功并创建 route 后立刻接管 route。它有两个出口：
- 正常路径：`take()` 把 route 转交给 NativeSubmission。
- unwind 路径：Drop 调用 `route.retire()`，等待 work 结束后，函数局部变量才继续析构，Lease 才可能释放。

这补上了普通成功/错误返回之外的异常路径：即使在 fence publication 或 trace 等后续步骤发生 panic，也不能让已经 issue 的工作在 backing resource 释放后继续访问内存。

### 8.3 Committed 与 RouteSubmission 的完成语义

源码：`inference/seismic/runtime/src/completion.rs` L1-L160

- `DeviceCompletion::retire` 等待 `ended()`，不论工作成功或 faulted，工作结束本身即可作为释放 backing resource 的边界；fault 会通过 submitter/outcome 传播。
- `IssuedFailure::outcome` 等待 committed prefix：若 prefix 正常结束，返回原始 issue；若等待/完成失败，则升级为 `CallError::Unfenced`。
- `RouteSubmission::finish` 对 Committed 等待其结束；对 Failed 等待 prefix 并返回失败 outcome。
- `RouteSubmission::committed` 使 allocation queue-order 依然能对 committed prefix 建立依赖。

重要结论：**“执行结果失败”与“执行是否已经结束”是两件事。** 只要能证明已提交的前缀已结束，即使最终结果是错误，也可以安全释放该前缀使用的 backing resources。

### 8.4 GraphExec 最底层确实调用 cuGraphExecDestroy

源码：`inference/seismic/backends/cuda/src/driver.rs`

- L3015-L3020：`GraphExec` 持有 raw driver handle 与 Context。
- L3148-L3158：Drop 通过 `context.driver.graph_exec_destroy` 调用 CUDA Driver API 的 `cuGraphExecDestroy`；调用前先 `context.enter()`，并取得 `context.changing_memory()` guard。
- L3023-L3034：GraphExec upload 会调用 graph upload driver entry point；注释指出 upload 应在无 device work queued 时完成，因为 driver setup 可能等待 host-spinning kernel。
- `direct.rs` L1509-L1515：GraphExecOwner 明确先 drop driver GraphExec，再归还 GraphPool census。

### 8.5 pending_drop 与 driver context mutex 的关系

源码：`inference/seismic/runtime/src/native/graph_replays.rs` L226-L233、L1295-L1330。

`pending_drop` 注释明确指出：在 CUDA 这类 `updates_in_flight() == false` 的 backend，`cuGraphExecDestroy` 可能在持有 driver context mutex 时同步等待。因此，若 Graph 仍在 GPU 飞行中就立即销毁，可能形成锁等待风险。被驱逐的 Graph 会先放进 `pending_drop`，直到 `graph.idle() == Ok(true)` 才允许 Drop。

CUDA 的 `RecordedGraph::idle` 在 `native/cuda.rs` L75-L92 委托给 `DirectGraph::idle`；`DirectGraph::idle` 在 `direct.rs` L1621-L1625 使用 `launched.query()`，不主动等待。

### 8.6 更新后的结论分级

**A. 新增源码直接证实**
1. EncodeFailure committed=None 表示没有已提交工作；Some 表示已有 committed prefix，包装为 RouteSubmission::Failed。
2. IssuedWork 的 Drop 在 unwind 时主动 retire route，保证 Lease 不早于已 issue 工作释放。
3. Committed work faulted 但已 ended，仍可作为 backing resource release boundary；错误仍由 outcome 传播。
4. 最底层 GraphExec Drop 通过 driver function pointer 调用 `cuGraphExecDestroy`，并持有 context-current 与 changing-memory guard。
5. CUDA pending_drop 延迟仍在飞行中的 Graph 销毁，规避 destroy 同步等待与 context mutex 的交互风险。

**B. 当前推论**
- 系统在两个层面分别保护资源与执行对象：IssuedWork/BindingLease/RouteSubmission 负责 backing resources；DirectSubmission/GraphExecOwner/quarantine/pending_drop 负责 executable 的寿命。
- GraphExec 销毁不应只看 Arc strong_count；还必须满足 submission completion 或显式 quarantine。Arc 是持有关系，Event/Completion 才是 GPU 完成证明。

**C. 仍未关闭**
1. `submit_upload_mirror` 的每个错误分支与 `IssuedWork` 是否有相同级别的 unwind 保护，需要逐行继续核对。
2. `DirectBatch::replay` 在 graph launch 成功、后续 launched event record 失败时，`replayed` 与 fence 的所有权接管点需要逐分支审计。
3. `TakenGraphs` checkout 释放与 Graph cache eviction / update 的完整并发交错仍需建立状态表。
4. `GraphExec::drop` 忽略 destroy 返回码的后果与 device-loss 情况仍需核对，不应推断 destroy 总能成功。

## 9. 源码入口

- [固定 Commit](https://github.com/magnitudedev/magnitude/commit/d55e0b301857fac8f44dfac7db367a4d32c02b81)
- [graph_replays.rs](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/runtime/src/native/graph_replays.rs)
- [native/mod.rs](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/runtime/src/native/mod.rs)
- [native/cuda.rs](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/runtime/src/native/cuda.rs)
- [backends/cuda/src/direct.rs](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/direct.rs)


## 10. 深入补证：DirectBatch 提交失败与独立 Upload Mirror 路径

### 10.1 DirectBatch replay 的 launch / fence 接管顺序

源码：`inference/seismic/backends/cuda/src/direct.rs` L2556-L2605、L2617-L2655、L2745-L2840、L2987-L3008。

`DirectBatch::replay` 的关键顺序是：
1. 确保 batch 已开始。
2. 对 host-gated graph 先取得 flight permit。
3. 调用 GraphExec launch。
4. 将 `Arc<GraphExecOwner>` 放入 `self.replayed`（按 Arc identity 去重）。
5. arm `BatchFence`。
6. 记录 graph 的 launched event。

随后 `commit` / `commit_no_sync` 进入 `end`：
- End event 成功记录并 flush：解除 BatchFence，把 replayed owners 转入 DirectSubmission。
- End event 失败且允许同步：尝试 stream synchronize；同步成功则可以释放 graph owners 并返回 issue error；同步失败则 quarantine graph owners。
- End event 失败且不允许同步（host-gated）：立即 quarantine graph owners，并 forget host-gated permit，避免同步等待一个仍停在 host gate 上的 stream。

`BatchFence` 在 DirectBatch unwind 时先于其余字段析构并尝试 stream synchronize，确保普通 unwind 尽量先退休 work。但其 Drop 忽略 synchronize 返回值；这不是成功 fence 的证明。是否存在可触发且会跨越这个 RAII fallback 的 panic/unwind 情形，需要继续检查调用方和 panic safety contract，不能仅凭这个 guard 就宣称所有 unwind 都已被完全保护。

### 10.2 CUDA encode 如何将部分失败映射为 completion 或 Unfenced

源码：`inference/seismic/runtime/src/native/cuda.rs` L95-L215、L215-L245。

- `commit_batch` 把 DirectBatch commit 成功包装成 `Committed::Cuda`；失败包装为 uncommitted EncodeFailure。
- 普通非 host-gated work：issue 失败后调用 `batch.abandon()`。若拿到 `Some(fenced)`，以 `committed: Some(Committed::Cuda(fenced))` 返回；后续 `EncodeFailure::completion` 会生成 `RouteSubmission::Failed`，保留 Lease 直到已提交前缀结束。
- abandon 无法建立 fence：返回 `Unfenced`，由上层 quarantine Lease；DirectBatch 的 end 路径也 quarantine 已 replay 的 GraphExec。
- host-gated work 必须走 `commit_no_sync` / `abandon_no_sync`。End event 失败时不进行可能死锁的 stream synchronize，而是 quarantine executable/backing resources。
- host-gated whole-step partial prefix 是特殊情况：即使 abandon 得到一个 fenced submission，也不会把它伪装成普通 committed prefix；源码显式 forget fence 和 retained owner，返回 Unfenced，避免 coordinator 把错误理解成可正常完成并提前打开 gate。

这说明 EncodeFailure 的 committed-prefix 机制有边界：普通有 fence 的部分工作可以作为 Failed completion；host-gated whole-step 的部分前缀不能按同样方式暴露给 coordinator。

### 10.3 独立 submit_upload_mirror 路径

源码：`inference/seismic/runtime/src/native/mod.rs` L4633-L4700；`native/cuda.rs` L348-L370。

这个路径与“把 memcpy node 嵌入 CUDA Graph 并随 Graph Replay 执行”不同。它是单独的 HtoD copy submission：
1. 对 Host allocation 取得 read access，对 Device allocation 取得 write access。
2. 按 NativeQueue::Compute 建立 queue ordering，并收集前置 completion fences。
3. 通过 `cuda::encode_upload_mirror` 编码一个 DirectBatch upload。
4. 成功后将同一个 completion route 发布到 Host 和 Device allocation 的 `record_device_use`。
5. 只有在 completion 已发布后才释放 access permits。

失败分支：
- 若 EncodeFailure 带 committed prefix，先把 completion route 发布到两侧 allocation，再返回原始 issue error；两侧 allocation fence 因而仍能等待已提交的 copy。
- 若失败为 Unfenced，创建一个新的 BindingLease，把 Host/Device allocations 放进去并 quarantine。
- 其他错误返回前没有已 issue 的未 fenced copy，permits 随作用域退出。

这一路径不使用 graph replay 的 BindingLease 来管理正常成功 copy，而依靠 allocation-level completion publication；只有 Unfenced 分支才创建 quarantine Lease。

### 10.4 更新后的异常出口矩阵

| 情况 | 是否可能已 issue | 完成证明 | 资源保护 / 处置 |
|---|---|---|---|
| Graph binding/update 在 launch 前失败 | 否（本次 replay 未 launch） | 不需要 GPU fence | Graph instance discard；当前 Lease 按未提交错误路径释放 |
| 普通 DirectBatch issue 失败，abandon 成功 | 是，可能有 prefix | DirectSubmission end event | EncodeFailure committed-prefix；Lease 交给 RouteSubmission::Failed |
| 普通 DirectBatch issue 失败，abandon/sync 失败 | 是或不确定 | 无 | BindingLease quarantine + GraphExec quarantine |
| host-gated commit/abandon event 失败 | 是或不确定 | 不做可能死锁的 stream sync | GraphExec quarantine；Lease quarantine；保留 host-gated permit |
| whole-step host-gated partial prefix | 是 | 即使有局部 fence，也不向 coordinator 暴露为普通 committed | forget 局部 fence/retained；返回 Unfenced；上层 quarantine |
| 独立 Upload Mirror copy 成功 | 是 | completion route | 发布 Host/Device allocation fences，再释放 permits |
| 独立 Upload Mirror copy Unfenced | 是或不确定 | 无 | Host/Device allocation 放入 Lease quarantine |

## 11. 目前的闭环判断

Phase A 的主干闭环已由固定 Commit 源码串通：

`BindingLease acquisition`
→ `WeakDep validation / graph update`
→ `DirectBatch::replay`
→ `GraphExecOwner retained by DirectSubmission`
→ `End Event or Unfenced quarantine`
→ `RouteSubmission::retire / NativeSubmission::drop`
→ `BindingLease release`
→ `GraphExecOwner final Drop`
→ `cuGraphExecDestroy`
→ `GraphPool census release`

但 Phase A 仍不应标记为完全关闭：`TakenGraphs` checkout 与 cache eviction/update 的竞争窗口、panic unwind 下 BatchFence synchronize 失败的处置，以及 driver destroy 与 changing-memory gate 的并发关系，仍需继续审计。
