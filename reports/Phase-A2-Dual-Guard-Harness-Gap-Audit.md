# Phase A-2：双层 Guard Harness 缺口审计与下一轮测试规格

> 研究仓库：`czp3200-code/MaxHermes-Magnitude-Research`
> 目标分支：`phase-a2/dual-guard-unwind-interleaving`
> 本报告基于归档提交：`81fdae4f323fd5246e9e3064d48d488b76b7d961`
> 固定上游：`magnitudedev/magnitude@d55e0b301857fac8f44dfac7db367a4d32c02b81`
> 证据等级：A = 固定源码/仓库状态直接证实；B = 跨函数控制流推断；C = 待测试/实机验证。
> 本轮只归档审计与测试规格；未修改上游源码，未运行新测试，未合并 PR。

## 0. 本轮仓库状态核对（A）

1. `phase-a2/dual-guard-unwind-interleaving` 当前 HEAD 仍为 `81fdae4f323fd5246e9e3064d48d488b76b7d961`。
2. 该分支的树包含 Phase A / Phase A-2 报告，但不包含 `phase-a2/ownership-harness/`。
3. CPU ownership harness 位于独立分支 `phase-a2/ownership-harness`，HEAD 为 `f3fe3210e642eaad63c7e5cefeba647a3e716df0`。
4. PR #1 `[Draft] Phase A-2 CPU-only ownership harness` 仍为 open + draft，base 为 `main`，head 为 `phase-a2/ownership-harness`，尚未合并。
5. PR 描述明确声明：作者环境没有 `rustc` / `cargo`，没有本地测试通过声明；由 GitHub Actions 触发 CI。既有 Run #9 的 9 passed / 0 failed 只适用于独立 CPU 模型。

因此，不能把 Harness 说成已经进入当前研究分支，也不能把其 CI 成功说成生产 CUDA 路径通过。当前报告分支与 Harness PR 分支应继续独立维护，除非后续明确决定更新 PR base 或采用其他集成策略。

## 1. 固定上游关键控制流复核（A）

### 1.1 Backend launch

文件：`inference/seismic/backends/cuda/src/direct.rs`，固定 Commit。

`DirectBatch::launch_whole_step_no_sync` 的关键顺序（约 L2665–2742）：

- L2675–2704：进入 Context、获取 end Event、建立 host-gated flight guard / done Event。
- L2705–2709：调用 GraphExec launch；任意返回 Err 被映射为 `NotSubmitted`。
- L2710–2712：注释确认 GPU graph 已 in flight；随后才创建局部 `replayed` Arc vector。
- L2713–2725：执行 done Event record、end Event record、flush。
- L2726–2729：只有 closure 正常返回 Result::Err 时，才 quarantine GraphExec 并 forget host-gated guard。
- L2731–2742：成功路径将 host-gated guard 转成 query 驱动的 deferred release，并构造 DirectSubmission。

源码直接事实：Result Err 分支不是 unwind guard。若 panic 发生在 L2710 之后、正常 Result 分支之前，L2726 的处理不会执行。

另一个细节：host-gated guard 在 GraphLaunch 前已建立，而 replayed Arc vector 在 GraphLaunch 成功后才创建。未来 Backend guard 必须在提交前接管 host-gated guard；不能只在 GraphLaunch 成功后创建一个晚到的 guard。

### 1.2 Caller permit

文件：`inference/seismic/runtime/src/driver.rs`。

`WholeStepLaunchPermit::drop`（约 L522–538）在 armed 时：

- 锁 tracker state；
- 对 encoding 执行 checked_sub；
- encoding 归零时通知 waiter。

它不检查 launch phase，不设置 tracker quarantine，也不保留 tracker。锁 poison 和 underflow 仍使用 `expect`，存在 Drop 二次 panic 条件。

文件：`inference/seismic/runtime/src/native/graph.rs`，`CompiledWholeStep::launch`（约 L8689–8769）：

- backend 正常 Ok / NotSubmitted / IssuedUnfenced 分支各有处理；
- IssuedUnfenced arm 才会 forget retained clone 并调用 `permit.quarantine_unfenced`；
- Rust unwind 不会进入 Result match 的任何 arm。

因此 Caller guard 必须在调用 backend 前持有完整 retained aggregate 和 permit，并与 Backend guard 读取同一个 issuance state。Caller guard 的普通 Drop 不能把未知提交状态解释为 NotSubmitted。

### 1.3 Reservation

文件：`inference/seismic/runtime/src/native/mod.rs`，`WholeStepGraphReservation::drop`（约 L417–427）。

poisoned mutex 和 census minus 错误都使用 `expect`。这是源码直接证明的 Drop panic 条件；没有证据表明生产运行中已触发。

最小修复原则：Drop 不 panic；poison 后恢复状态；census 不一致时保留 debit（fail-closed），不能擅自返还预算；保留诊断信息。

## 2. 现有 CPU Harness 的代码审计（A）

审计对象：PR #1 head `f3fe3210e642eaad63c7e5cefeba647a3e716df0`。

### 2.1 已实现的能力

- `SharedPhase` 具有 Prepared / SubmittingUnknown / IssuedUnfenced / FencedInFlight / Completed / TerminalFault / Uncertain。
- BackendGuard 在 Prepared Drop 时释放资源，在其他 phase 下送入 quarantine。
- CallerGuard 对未知或 issued phase 的 Drop 会 quarantine BindingLease。
- Fake CompletionDriver 支持 graph_launch、done/end record、flush、query、synchronize 的脚本化 Result / panic。
- 现有测试覆盖 launch adapter panic、post-launch record Result error、caller 单独 unwind、query/synchronize Err 后 quarantine。
- Quarantine mutex 使用 PoisonError::into_inner，避免 poisoned lock 导致测试模型自身 Drop panic。

### 2.2 已确认的模型缺口

1. **双层 guard 没有联合测试。** 当前 caller unwind 测试单独构造 CallerGuard；backend panic 测试单独构造 BackendGuard。没有一个测试让两个 guard 同时持有同一 shared phase 下的两组资源，并在 Backend unwind 后继续触发 Caller unwind。
2. **post-launch panic 三个边界没有测试。** Fake driver 支持 panic，但现有测试没有分别注入 `record_done`、`record_end`、`flush` panic。
3. **handoff 没有阶段校验。** `CallerGuard::handoff` 无条件 take lease；没有检查 Backend 已进入 FencedInFlight，也没有证明 BackendSubmission 已成功构造。
4. **共享 phase 可任意回退。** `SharedPhase::set` 是无校验的 atomic store；并发或错误调用可以把 IssuedUnfenced/FencedInFlight 回退为 Prepared。测试模型没有验证合法单调转换。
5. **CallerGuard 的 Prepared 语义命名不准确。** 它通过 `Retirement::Completed` 释放 Prepared lease。资源上可解释为“证明未提交后安全释放”，但 Completed 这个名称混淆了 GPU 完成与未提交。建议引入 `NotSubmitted` retirement outcome，或明确注释其证据语义。
6. **Backend 的 NotSubmitted 过于宽泛。** Harness 将 GraphLaunch 返回任意 Err 都视为 NotSubmitted。生产接入前必须确认 CUDA Driver launch 错误分类：若错误可能来自先前异步 work，不能把任意 Err 自动升级为“本次肯定未提交”的证明。
7. **TerminalFault 可由调用方直接指定。** Harness 没有验证 CUDA 错误码或 Context teardown 证据是否足以证明 GPU 不再访问资源。
8. **query / synchronize 不驱动状态迁移。** 当前 API 只返回 Result；测试调用方仍可手工调用 `retire(Completed)`。没有实现 query=true → Completed、query=false → InFlight、Err → Uncertain 的受控状态机。
9. **GraphPool / EventPool / Context 不在 Harness 模型中。** 当前 9 项测试不能证明 pending_drop、in_flight、deferred_destroy 或 Context teardown。
10. **资源集合没有身份分层。** 目前主要用 DropMark 计数；未分别验证 GraphExec、Event、host-gated permit、BindingLease、Reservation、Tracker 的 exactly-once 转移和跨层引用关系。

## 3. 下一轮测试规格：先补双 Guard 联合 Unwind

新增测试必须采用唯一 shared phase 与独立资源身份计数。至少分别追踪：

- Backend GraphExec owner；
- Backend Event owner；
- host-gated flight permit；
- Caller retained aggregate；
- BindingLease backing dependencies；
- WholeStepGraphReservation debit；
- WholeStepTracker quarantine / encoding；
- quarantine sink 中每种资源的身份与次数。

### 3.1 必须新增的测试矩阵

| ID | 注入点/交错 | 必须断言 |
|---|---|---|
| DG-01 | Backend graph_launch adapter panic | phase=SubmittingUnknown；Backend 资源 quarantine；Caller retained 不释放 |
| DG-02 | GraphLaunch 成功后、done record 前 panic | phase=IssuedUnfenced；两层资源均保留 |
| DG-03 | done Event record panic | Event / GraphExec / host permit / backing 全保留 |
| DG-04 | end Event record panic | 不因 done marker 已记录而释放 GraphExec 或 backing |
| DG-05 | flush panic | 不把已记录 Event 误判为 GPU Completed |
| DG-06 | Backend guard unwind 后 Caller guard unwind | 两组资源均恰好进入 quarantine；无重复 Drop、无漏保留 |
| DG-07 | Backend 成功 FencedInFlight，Caller handoff 前 panic | Caller aggregate 与 Backend submission 都有明确唯一 owner |
| DG-08 | handoff 正常完成后两层 guard Drop | 所有权只转移一次；无双重 quarantine / 早释 |
| DG-09 | 明确 NotSubmitted | 只有正面证据允许 Backend 与 Caller 两层正常释放 |
| DG-10 | phase 非法回退尝试 | 状态转换拒绝；不能从 Issued/Fenced 回到 Prepared |
| DG-11 | poison + guard Drop | 不二次 panic；不返还未知资源 |
| DG-12 | reservation census mismatch | debit 保留；无预算虚假返还；诊断可观察 |

每项都必须断言 DropCounter、资源 ID 集合、quarantine ID 集合、lease weak reference、reservation debit、tracker quarantine 和 waiter 状态。只检查 quarantine 总数不足以证明没有错保留/漏保留。

### 3.2 状态转换要求

建议状态迁移由受控方法实现，而不是公开任意 `set`：

- Prepared → SubmittingUnknown：进入 Driver launch 调用前。
- SubmittingUnknown → Prepared：仅当接口契约能正面证明本次调用未提交。
- SubmittingUnknown → IssuedUnfenced：Driver 明确报告 GraphLaunch 已成功。
- IssuedUnfenced → FencedInFlight：done/end record 与 flush 全部成功。
- FencedInFlight → Completed：只有 completion query/synchronize 的明确成功证据。
- 任意未知状态 → Uncertain：fail-closed。
- TerminalFault 只能由经过独立验证的 terminal proof 转入。

禁止 IssuedUnfenced / FencedInFlight → Prepared 的静默回退。

## 4. GraphPool × EventPool × Context 下一层模型

下一轮双 Guard 测试稳定后，再扩展独立状态模型。不得把三个资源池合并成一个“完成”布尔值。

### 4.1 GraphPool 状态

`Live → PendingDrop → IdleProven → Destroyed`

- idle=false / idle Err：留在 PendingDrop。
- 只有 idle=true 才可移出 pending_drop。
- Replays/Pool teardown 时要单独验证 pending_drop 的最终 owner，不可只观察 entries.graphs。

### 4.2 EventPool 状态

至少区分：

- ready；
- in_flight；
- deferred_destroy。

query Err 不能自动进入 ready。active host-gated flight 时，overflow Event 不能直接 destroy。flight 结束后还需重新验证 deferred event 的安全销毁条件。

### 4.3 Context 状态

`Open → Closing → Quiesced → Destroyed`，并允许 `Closing/QuiescenceUnknown → Quarantined`。

- Closing 生效后拒绝新 launch/Graph replay。
- Quiesced 必须有可验证 barrier，不是调用了 teardown 就算完成。
- enter/destroy/release 任一失败都必须保留失败诊断。
- outstanding GraphExec/Event/host-gated flight 存在时，不得提前释放 Context。
- 重复 teardown 必须 exactly-once。

## 5. 执行与 CI 纪律

当前已知事实：

- PR #1 Run #9：CPU-only harness 的 `cargo test --all-targets` 成功，9 passed / 0 failed。
- 这不是本轮新测试结果。
- 当前目标分支 `phase-a2/dual-guard-unwind-interleaving` 不含 Harness 代码。
- PR #1 仍 open/draft，未合并。
- 本轮没有运行本地 Rust 测试、生产 crate 测试、workspace check 或 CUDA 实机测试。

下一轮执行顺序：

1. 在 Harness 独立分支补 DG-01 至 DG-12；先审阅代码，再触发 GitHub Actions。
2. 检查 CI 实际 commit SHA、workflow run、job 和测试数量；不得只凭 PR 页面绿色状态报告通过。
3. 将测试结果和模型局限归档回当前研究分支。
4. 再设计 GraphPool/EventPool/Context 联合模型。
5. 只有 CPU 模型通过且生产接口设计可映射时，才进入固定 Commit 的最小生产补丁。
6. 生产补丁仅在研究 fork 分支验证；不修改上游仓库，不擅自合并 PR。

## 6. 证据边界与最终判断

### A — 已由源码/仓库状态直接证实
- 固定 Commit 的 Backend post-launch quarantine 只覆盖正常 Result::Err，不覆盖 Rust unwind。
- WholeStepLaunchPermit 普通 Drop 不设置 quarantine，且 Drop 内仍存在 expect。
- WholeStepGraphReservation Drop 存在 poisoned-lock / census mismatch 二次 panic 条件。
- Harness 位于独立 PR 分支；当前研究分支不包含它。
- Harness 已有测试未覆盖联合双 Guard、三个 post-launch panic 边界、GraphPool/EventPool/Context。

### B — 控制流推断
- GraphLaunch 后 panic 可能绕过显式 IssuedUnfenced 分支，造成 Backend host-gated permit 与 Caller tracker/retained aggregate 的责任断裂。
- 当前 Harness 的无条件 handoff 与可回退 phase 无法证明并发交接 exactly-once。

### C — 待验证
- 实际 CUDA Driver 错误码下“launch 返回 Err”是否足以证明本次未提交。
- TerminalFault 的错误码白名单是否能证明 GPU 不再访问 backing。
- Fake model 扩展后的联合状态能否准确映射到生产资源 Drop / Context teardown。
- RTX 3090 Ti 实机是否复现实际资源提前释放、driver lock 风险或 deadlock。

结论：现有 Harness 是有价值的 CPU ownership 原型，但尚不是双层生产 Guard 的完整验证。下一步优先补联合 Unwind 与阶段单调性测试，不应先写生产补丁或宣称资源闭环已证明。
