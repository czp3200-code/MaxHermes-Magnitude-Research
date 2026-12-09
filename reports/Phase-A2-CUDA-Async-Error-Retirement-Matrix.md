# Phase A-2：CUDA 异步错误与资源退休语义核验（补充）

> 上游 Commit：`d55e0b301857fac8f44dfac7db367a4d32c02b81`
> 关联报告：`Phase-A2-BindingLease-Retirement-Error-Closure.md`
> 核验依据：NVIDIA CUDA Driver API Reference Manual 13.5，Event / Stream / Context Management。
> 范围：只核验 API 对错误传播的公开契约；不把错误码直接等同于资源可释放。

## 1. NVIDIA 文档确认的事实

### 1.1 cuEventQuery

NVIDIA 文档说明：
- CUDA_SUCCESS 表示 event 捕获的 work 已完成；
- CUDA_ERROR_NOT_READY 表示仍有 work 未完成；
- 该函数也可能返回先前 asynchronous launches 的错误码。

来源：
https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__EVENT.html

### 1.2 cuEventSynchronize

NVIDIA 文档说明它等待 event 捕获的 work 完成；同时明确提示该函数也可能返回先前 asynchronous launches 的错误码。文档列出的返回码包括 DEINITIALIZED、NOT_INITIALIZED、INVALID_CONTEXT、INVALID_HANDLE 等。

同一 API 的返回 Err 不能不经分类就被解释成：
- “工作仍在执行”；
- “工作已经终止”；
- “event 已经完成”。

它只说明同步调用没有返回 CUDA_SUCCESS；对资源退休而言，错误来源和执行终止语义仍须进一步判定。

来源：
https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__EVENT.html

### 1.3 cuStreamSynchronize

NVIDIA 文档说明它等待 stream 中所有操作完成，并同样注明可能返回先前 asynchronous launches 的错误码。列出的错误码包括 DEINITIALIZED、NOT_INITIALIZED、INVALID_CONTEXT、INVALID_HANDLE。

来源：
https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__STREAM.html

### 1.4 cuCtxSynchronize

NVIDIA 文档明确说：等待 context 之前提交的任务完成；若之前的任务失败，API 会返回错误。此契约进一步说明“同步返回错误”和“GPU 仍在执行”并非同义，但它也没有授权调用方把任意错误都视为资源安全的 terminal proof。

来源：
https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__CTX.html

## 2. 与固定 Commit 的映射对照

固定 Commit：
- `inference/seismic/backends/cuda/src/driver.rs`：`classify_query_status` 将 SUCCESS / NOT_READY / 其他错误分别映射为 true / false / Err。
- `inference/seismic/backends/cuda/src/direct.rs`：`submission(DriverError)` 仅对 `is_device_loss()` 返回 DeviceLost，其余返回 SubmissionFailed。
- `DriverError::is_device_loss()` 的错误码集合是显式有限集合；`is_busy()` 与其在 DEVICE_UNAVAILABLE（46）上重叠。

因此当前映射存在一个需要谨慎处理的区间：
- INVALID_CONTEXT / INVALID_HANDLE / DEINITIALIZED 等可能无法由现有 `is_device_loss()` 归类为 DeviceLost；
- 它们可能进入 SubmissionFailed；
- `DeviceCompletion::retire()` 又统一忽略 ended() 的 Err；
- NativeSubmission 随后会自然析构 BindingLease。

## 3. 资源退休许可矩阵（当前审计策略）

下表是 MaxHermes 研究侧的保守策略，不是 NVIDIA 对每个错误码给出的额外保证。

| 观测结果 | 当前建议分类 | 资源策略 |
|---|---|---|
| Event/Stream Query = SUCCESS | Completed | 可在对应 completion boundary 之后退休 |
| Event/Stream Query = NOT_READY | InFlight | 不释放 backing，不复用该 Event |
| 明确的异步执行 terminal fault，且该 context/work 已终止 | TerminalFault | 可在有文档/实测证据的前提下退休 backing；fault 必须传播 |
| INVALID_HANDLE / INVALID_VALUE | Uncertain，除非证明是纯句柄局部错误且 work 另有 completion proof | 不可仅凭该 Err 释放 backing |
| INVALID_CONTEXT / DEINITIALIZED / NOT_INITIALIZED | Uncertain，需结合 context teardown 状态 | 不可仅凭该 Err 释放 backing |
| DEVICE_UNAVAILABLE（46） | Uncertain，直到明确区分“设备暂不可用”与执行终止 | 不可用 busy/device-loss 单一 bool 决定释放 |
| 未知 driver error | Uncertain | 完整 quarantine |
| Event/Stream synchronize = SUCCESS | Completed | 可按完成路径退休 |
| Event/Stream synchronize = 异步 kernel fault Err | 需逐码判定 TerminalFault 或 Uncertain | 不得统一吞错 |

## 4. 本轮关键修正

NVIDIA 文档支持“异步执行错误可能从 Event/Stream API 传播”这一事实，但没有支持“任意同步错误均证明执行终止”。

所以此前的 P0 候选风险进一步收敛为：

**当同步失败被映射为非 DeviceLost 的 SubmissionFailed，且该错误没有独立终止证明时，当前 retire() 仍会吞掉错误并允许 BindingLease 析构。**

这是需要 fake-driver 故障注入优先验证的路径。不能因为某些非法地址等异步 fault 最终会使 kernel 终止，就推及所有 Event/Stream synchronize Err。

## 5. 最小验证用例

Fake-driver 必须分别注入：
1. Event synchronize 成功；
2. Event synchronize 返回 NOT_READY（如 API 实际契约不允许，则记录为非法注入，不把它当真实行为）；
3. 异步 kernel fault code；
4. INVALID_HANDLE；
5. INVALID_CONTEXT；
6. DEINITIALIZED；
7. DEVICE_UNAVAILABLE；
8. 未知错误码。

每个用例断言：
- completion 状态；
- DriverError → ExecutionError 分类；
- DirectSubmission 是否 quarantine GraphExec；
- NativeSubmission 是否 quarantine BindingLease；
- backing Arc/Weak 是否仍存活；
- tracker 是否进入 terminal/uncertain quarantine；
- Event 是否被回池；
- GraphPool pending_drop 是否保留。

不得将 fake-driver 对某个错误码的模拟结果误写成真实 GPU 驱动的行为证明。实机验证只针对能安全复现的 terminal fault 和 context teardown 场景。

---

本报告只记录 NVIDIA 公开 API 契约与固定 Commit 错误映射之间的差异，不声称任何特定非 terminal 错误已在 RTX 3090 Ti 上复现。
