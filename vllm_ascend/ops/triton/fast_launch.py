# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Call already-compiled RWKV7 prefill Triton kernels without JIT dispatch.

``kernel[grid](...)`` runs ``JITFunction.run`` on every call: it re-binds the
arguments, recomputes the specialization key, looks the kernel up in the device
cache, re-checks the kernel's global values and rebuilds the launch metadata.
On the Ascend stack that bookkeeping costs several times the low-level launch,
and the RWKV7 prefill step is host-dispatch-bound, so the wrapper pays it for
~160 launches per step.

:func:`fast_launch` resolves the ``CompiledKernel`` once per
(specialization, launch options) pair and then calls the same low-level runner
``JITFunction.run`` would call, with the positional argument tuple the wrapper
already has.  It never guesses: a specialization change (dtype, pointer
alignment, an integer that became ``1``), an active Triton hook, an in-progress
ACL graph capture, a Triton build without the runner attribute, or an exception
from the runner all fall back to the normal dispatch path.  Plans are kept per
current stream, so a kernel first bound while a capture or side stream was
current still gets the fast path once the default stream is back.
"""

from __future__ import annotations

import logging

import torch
from vllm.triton_utils import HAS_TRITON

from vllm_ascend import envs

logger = logging.getLogger("vllm_ascend")

if HAS_TRITON:
    from triton import knobs as _knobs
    from triton.runtime import driver as _driver

__all__ = ["fast_launch"]

# Escape hatch for A/B runs and for triaging a Triton upgrade without a code
# change: 0 restores the plain ``kernel[grid](...)`` dispatch everywhere.
_ENABLED = HAS_TRITON and bool(envs.VLLM_ASCEND_RWKV7_FAST_LAUNCH)
# Set once the direct runner proved unusable (Triton version skew, a backend
# without the attribute, a launch-time error). Sticky for the process lifetime.
_DISABLED = False

_PLANS: dict = {}
_CAPTURING = None
_SPEC_FNS: dict = {}

# Argument-specialization kinds mirrored from Triton's ``specialize_impl``:
# tensors are keyed by dtype + 16-byte pointer alignment, integers by
# ``== 1`` (Triton turns those into constexprs) and 16-divisibility, floats and
# bools carry no specialization at all.
_K_CONSTEXPR = 0
_K_TENSOR = 1
_K_INT = 2
_K_OTHER = 3
_K_ANY = 4
_K_TENSOR_TYPE_ONLY = 5


class _Plan:
    __slots__ = ("kernel", "run", "function", "metadata", "stream", "device")

    def __init__(self, kernel, run, function, metadata, stream, device):
        self.kernel = kernel
        self.run = run
        self.function = function
        self.metadata = metadata
        self.stream = stream
        self.device = device


def _spec_value(value):
    if isinstance(value, torch.Tensor):
        return (value.dtype, value.data_ptr() % 16 == 0)
    if isinstance(value, bool):
        return True
    if isinstance(value, int):
        return (value == 1, value % 16 == 0)
    if value is None:
        return None
    # floats are never specialized by value on this Triton version
    return True


def _any_value(value):
    if isinstance(value, torch.Tensor):
        return value.dtype
    if isinstance(value, bool):
        return bool
    if isinstance(value, int):
        return int
    if value is None:
        return None
    return float


def _tensor_type_value(value):
    if isinstance(value, torch.Tensor):
        return value.dtype
    return _any_value(value)


def _compile_spec_fn(jit_fn):
    """Build the per-kernel specialization-key function (signature order)."""
    params = jit_fn.params
    names = [param.name for param in params]
    calls = []
    for name, param in zip(names, params):
        if param.is_constexpr:
            calls.append(name)
        elif getattr(param, "do_not_specialize", False):
            calls.append(f"_any({name})")
        elif getattr(param, "do_not_specialize_on_alignment", False):
            calls.append(f"_type_only({name})")
        else:
            calls.append(f"_spec({name})")
    namespace = {"_spec": _spec_value, "_any": _any_value, "_type_only": _tensor_type_value}
    source = "def _spec_key({}):\n    return ({})\n".format(", ".join(names), ", ".join(calls))
    exec(source, namespace)  # noqa: S102 - generated from the kernel's own signature
    return namespace["_spec_key"]


def _jit_of(kernel):
    """Return the underlying ``JITFunction`` for a jit or heuristics kernel."""
    if hasattr(kernel, "params"):
        return kernel
    inner = getattr(kernel, "fn", None)
    if inner is not None and hasattr(inner, "params"):
        return inner
    return kernel


def _spec_fn(kernel):
    jit_fn = _jit_of(kernel)
    spec = _SPEC_FNS.get(jit_fn)
    if spec is None:
        spec = _compile_spec_fn(jit_fn)
        _SPEC_FNS[jit_fn] = spec
    return spec


def _capture_in_progress() -> bool:
    """Whether an ACL graph capture is running on the current stream.

    Capturing goes through the generic dispatch: the direct runner is the same
    call ``JITFunction.run`` makes, but capture is a one-off per shape bucket and
    not worth special-casing beyond this cheap check.
    """
    global _CAPTURING
    if _CAPTURING is None:
        _CAPTURING = getattr(torch.npu, "is_current_stream_capturing", None)
        if _CAPTURING is None:
            _CAPTURING = False
    if _CAPTURING is False:
        return False
    try:
        return bool(_CAPTURING())
    except Exception:  # pragma: no cover - torch_npu without the API
        _CAPTURING = False
        return False


def _hooks_active() -> bool:
    enter = _knobs.runtime.launch_enter_hook
    if enter is not None and getattr(enter, "calls", True):
        return True
    exit_ = _knobs.runtime.launch_exit_hook
    return exit_ is not None and bool(getattr(exit_, "calls", True))


def _plain(kernel, grid, args, num_warps, num_stages):
    kwargs = {}
    if num_warps is not None:
        kwargs["num_warps"] = num_warps
    if num_stages is not None:
        kwargs["num_stages"] = num_stages
    return kernel[grid](*args, **kwargs)


def _normalize_grid(grid):
    if isinstance(grid, int):
        return (grid, 1, 1)
    if len(grid) == 1:
        return (grid[0], 1, 1)
    if len(grid) == 2:
        return (grid[0], grid[1], 1)
    return (grid[0], grid[1], grid[2])


def _bind(ck, stream=None):
    """Resolve the compiled kernel's low-level runner, or ``None``."""
    if hasattr(ck, "result"):
        ck = ck.result()
    init = getattr(ck, "_init_handles", None)
    if init is None:
        return None
    try:
        init()
    except Exception:  # pragma: no cover - backend refused to load the binary
        logger.warning("RWKV7 fast launch disabled: kernel handles failed to load", exc_info=True)
        return None
    run = getattr(ck, "_run", None)
    function = getattr(ck, "function", None)
    metadata = getattr(ck, "packed_metadata", None)
    if not callable(run) or function is None or metadata is None:
        return None
    device = _driver.active.get_current_device()
    if stream is None:
        stream = _driver.active.get_current_stream(device)
    return _Plan(ck, run, function, metadata, stream, device)


def fast_launch(kernel, grid, *args, num_warps=None, num_stages=None):
    """Launch ``kernel`` on ``grid`` with the positional arguments.

    The arguments must list every kernel parameter in signature order,
    constexpr parameters included, exactly as they would be passed
    positionally to ``kernel[grid](...)``.  They may be given either as one
    tuple (what the RWKV7 wrappers do, so the tuple can be built once) or as
    plain positional arguments.  Returns the resolved ``CompiledKernel``.
    """
    if len(args) == 1 and isinstance(args[0], tuple):
        args = args[0]
    if not _ENABLED or _DISABLED:
        return _plain(kernel, grid, args, num_warps, num_stages)

    try:
        jit_fn = _jit_of(kernel)
        spec_key = _spec_fn(kernel)(*args)
        if _hooks_active() or _capture_in_progress():
            # A profiler hook or an ACL graph capture is active: go through the
            # generic dispatch so the hook metadata / capture bookkeeping is
            # built exactly as Triton expects.
            return _plain(kernel, grid, args, num_warps, num_stages)
        device = _driver.active.get_current_device()
        stream = _driver.active.get_current_stream(device)
        plan_key = (jit_fn, spec_key, num_warps, num_stages, stream)
        plan = _PLANS.get(plan_key)
        if plan is None:
            ck = _plain(kernel, grid, args, num_warps, num_stages)
            plan = _bind(ck, stream)
            if plan is None:
                _disable("compiled kernel exposes no low-level runner")
                return ck
            _PLANS[plan_key] = plan
            return ck
        grid_0, grid_1, grid_2 = _normalize_grid(grid)
        plan.run(
            grid_0,
            grid_1,
            grid_2,
            stream,
            plan.function,
            plan.metadata,
            None,
            None,
            None,
            *args,
        )
        return plan.kernel
    except Exception:  # pragma: no cover - defensive: never break a working path
        _disable("direct launch failed; falling back to kernel[grid](...)")
        return _plain(kernel, grid, args, num_warps, num_stages)


def _disable(reason):
    global _DISABLED
    if not _DISABLED:
        _DISABLED = True
        logger.warning("RWKV7 fast launch disabled: %s", reason)
