# 310P 性能攻坚路线（WIP）

分支：`feat/310p-ascendc-opt`（基于 `fix/rwkv7-api-compat` @ 410f74f8a）

## 现状基线（已实测）

| 项 | 数值 |
|---|---|
| decode（图，prefill eager） | 19.8 tok/s（无图 2.3，8.6x） |
| prefill（eager 逐 token） | 55–60 tok/s；TTFT 323 字符 6.3 s、3417 字符 59 s |
| 聚合（quanheng） | C1 12.5 / C8 28.5 / C32 35.4 tok/s |

三个已知限制：prefill 图重放发散、图与 prefix caching 不能共存、310P 无 Triton 导致 decode 仍靠大量小算子。

## 关键调研结论（本次）

1. **AscendC recurrent 算子存在，但只给 910 注册**：
   `npu_rwkv7_alt_recurrent` 仅在 `csrc/torch_binding.cpp` 的非 310P 分支注册（`ops.def` / `ops.impl`），
   310P 的 `#ifdef ASCEND_PLATFORM_310P` 注册块里**没有任何 rwkv 算子**。
   源码本体在 `csrc/attention/rwkv7_alt_recurrent/`（op_host + op_kernel + op_api adapter），kernel 仅 32 行壳，
   实现位于 `op_kernel/rwkv7_alt_recurrent.h`。
2. **构建体系支持 310P**：`csrc/CMakeLists.txt` 的 `SOC_VERSION_LIST` 含 `ascend310p`，
   `CMakeLists.txt` 会定义 `-DASCEND_PLATFORM_310P`；因此 kernel 能被编译进 310P 产物。
3. **adapter 被 310P 排除**：`rwkv7_alt_recurrent_torch_adpt.h` 的 include 位于
   `#ifdef VLLM_ENABLE_ATB_AND_DIRECT_KERNELS` 内，而该宏只在非 310P 构建时定义（`CMakeLists.txt:189`）。
   所以要让 310P 用上该算子，需要：把 include 与 adapter 源码纳入 310P 构建，并把 `ops.def/impl` 加进 310P 注册块。
4. **构建阻塞**：`python setup.py build_ext --inplace`（`SOC_VERSION=ascend310p3`）能跑，
   108 个目标里到 `[93/108] ChunkGatedDeltaRuleFwdHVllm` 时卡在
   `ascend_protobuf_build_transformer-pref…`（protobuf 子构建，CPU 近 0%，20+ 分钟无进展）。
   需要先解决这条构建链（或改用增量/单独目标构建），否则无法验证任何 kernel 改动。
5. **已有 py3.12 扩展可复用**：9.124 有 `vllm_ascend_C.cpython-312-aarch64-linux-gnu.so`（11 月 11 构建），
   复制到本机后可 import，但 `_C_ascend` 只暴露 `name`——印证第 1 条（310P 注册块为空）。

## 工作计划（按依赖顺序）

1. **打通 310P 构建**：解决 protobuf 子构建卡死；目标产物 `vllm_ascend_C` 含 `ASCEND_PLATFORM_310P` 定义。
2. **开放 recurrent 算子到 310P**：adapter 纳入 310P 编译 + 310P 注册块加 `npu_rwkv7_alt_recurrent`；
   用 `RWKV7_RECURRENT_BACKEND=ascendc` 路由（`rwkv7_config.py` 已有该后端选项）。
3. **数值验证**：与 `fused_recurrent_rwkv7_ref` 逐 token 参考实现对比（状态与输出，目标 <1e-5 相对误差），
   再验整模型输出正确性。
4. **性能验证**：decode 单请求与 quanheng 聚合对比基线；确认是否真正减少算子数/启动开销。
5. **mix6 / epilogue 等算子**：按同一模式（op_host 定义 + op_kernel 实现 + adapter + 注册）逐步补齐。
6. **chunked 扫描（matmul 化）**：优先走 AscendC kernel 而非 torch matmul，
   以绕开 310P fp32 matmul 相对误差 3.7e-4 的精度瓶颈（当前 chunked torch 版会破坏贪心解码）。
7. **prefill ACL 图**：解决重放发散（图内张量地址稳定 + 检查点恢复），并用桶特化捕获对齐 serving 形状。
8. **图 + prefix caching 共存**：在 7 的基础上，让 checkpoint 恢复走稳定 buffer。

## 验收标准

- 每个算子都有与参考实现对比的数值测试；
- 性能提升以 quanheng 数据为准（同一 MAX_TOKENS / 并发档位）；
- 正确性以真实模型输出抽检 + 现有 e2e 测试为准。

## 进展更新：构建已打通（2026-12-03）

- **构建卡死已解除**：之前停在 `[93/108] ChunkGatedDeltaRuleFwdHVllm`，实测 protobuf 子构建其实已完成；
  用 `ninja -C csrc/build -j 8` 续跑，**25/25 通过（exit 0）**，随后 `python setup.py build_ext --inplace`
  也成功（`BUILD2_EXIT=0`）并安装新的 `vllm_ascend_C.cpython-312-…so`。
  建议以后构建固定用 `-j 8`（之前 `-j 192` 在符号生成阶段互相抢锁，看起来像卡死）。
- **仍未开放到 310P**：`torch.ops._C_ascend` 依然只有 `name`；且 `csrc/build/binary/ascend310p/gen`
  只生成了 **20 个** 算子，其中**没有 rwkv7**。下一步要查 `add_op_to_compiled_list` 的实际输出，
  确认 `rwkv7_alt_recurrent` 为何未进入 310P 的编译清单，再补 310P 注册（`csrc/torch_binding.cpp` 的
  `#ifdef ASCEND_PLATFORM_310P` 块）与 adapter include。
- **环境变化**：重启后 NPU 单卡显存显示 **21.5 GB**（重启前 44 GB），服务已按新容量用 `UTIL=0.75` 起在 chip1。
- **NFS**：`/hikscale` 需要用 `vers=4.1` 挂载（默认版本被服务端拒绝），已放 `/root/mount-hikscale.sh`。
