# Phase A-2：DG-06 Resource-ID Census 增强与 CI 验证

> 固定上游：`magnitudedev/magnitude@d55e0b301857fac8f44dfac7db367a4d32c02b81`
> 研究分支：`phase-a2/dual-guard-unwind-interleaving`
> Harness 分支：`phase-a2/ownership-harness`
> Harness 基线（本轮开始时）：`2f350c135e384505e65f639eb1e9e66908f209ba`
> 本轮 Harness 修改：`4d4a16c87b97963df18857787b0e05a468dd1aae`、`85ad3dc13673a2ba5d590d832c880fb947a24c45`
> CI：Run #59（`48445841313`），结果 success。

## 1. 变更范围

本轮只修改独立 CPU-only ownership harness，没有修改 Magnitude 上游生产源码，也没有修改固定上游 Commit。

### Commit 4d4a16c

文件：`phase-a2/ownership-harness/src/lib.rs`

为 `Quarantine<T>` 增加只读 `inspect` 方法。该方法在持有 quarantine Mutex 锁期间向调用者提供切片视图，用于测试中核对被保留资源的 ID；锁 poison 时沿用已有的 `PoisonError::into_inner` 恢复策略。

### Commit 85ad3dc

文件：`phase-a2/ownership-harness/tests/dual_guard.rs`

增强 `dg_06_backend_unwind_then_caller_unwind_quarantines_exactly_once`：
- 保留原有 quarantine 总数断言；
- 读取 quarantine 中每个资源的稳定 ID；
- 排序后断言恰为 `["backend", "caller"]`；
- 因而能发现同一 ID 重复进入 quarantine、不同 ID 遗漏或错误替换；
- 保留 backend/caller 两个 drop counter 均为 0 的断言。

## 2. CI 验证

GitHub Actions：
- Workflow：Phase A-2 CPU ownership harness
- Run：[#59](https://github.com/czp3200-code/MaxHermes-Magnitude-Research/actions/runs/48445841313)
- Job：`cpu-ownership`
- 命令：`cargo test --all-targets`
- 结果：31 passed，0 failed。

日志中的测试目标结果：
- library unit tests：2 passed
- dual_guard integration tests：12 passed
- ownership integration tests：9 passed
- whole_step_tracker integration tests：8 passed

DG-06 测试本身在 Run #59 中明确显示通过。

## 3. 证据边界

本轮证明：
- 新增的 quarantine inspection API 可以编译；
- DG-06 对 backend/caller 两个不同 ID 的 quarantine 成员关系断言通过；
- 当前 Harness 全部 31 项测试通过。

本轮没有证明：
- 生产 `CompiledWholeStep::launch` 已获得同等 Panic-Safe Guard；
- 真实 CUDA Graph/Event 生命周期不存在 UAF；
- GraphPool `pending_drop`、EventPool `deferred_destroy`、Context Closing/Teardown 已通过交错故障注入；
- CUDA 实机验证完成。

DG-06 的 ID 检查只覆盖该测试中的两个独立资源 ID。DG-01 至 DG-05、DG-07、DG-08 等测试仍需逐步采用同一资源 ID census 或逐资源 drop ledger，避免把单一用例的增强误称为整个 Harness 已完成 ID 粒度证明。

## 4. 下一步

1. 将逐 ID quarantine 检查扩展到 DG-01 至 DG-05 和 DG-07。
2. 为 DG-08 增加按 ID 记录的 drop/retirement ledger，验证每个资源恰好由一个 completion owner 退休。
3. 建立 GraphPool `pending_drop` × EventPool `deferred_destroy` × host-gated flight 的交错状态模型。
4. 建立 Context Closing/Teardown 故障注入模型。
5. 将 Harness 状态与固定上游生产代码逐字段映射，再设计最小生产 RAII 修复。
6. 生产 crate compile/test 与 CUDA 实机结果必须单独报告，不得用 CPU Harness CI 代替。
