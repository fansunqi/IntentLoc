"""Memoize DeepSpeed ZeRO's backward hook accounting, which is O(P^2) per step.

DeepSpeed >= 0.18 registers ``reduce_partition_and_remove_grads`` on every
parameter that requires grad, and each firing calls
``count_used_parameters_in_backward(all_params_requiring_grad)``, which walks
*every* parameter again. So one backward costs P^2 calls. For a ZeRO-3 leaf
parameter ``grad_fn`` is None, so torch's ``_get_grad_fn_or_grad_acc`` takes its
slow path and allocates a view tensor plus an autograd node under an
``enable_grad`` context on every single call.

Measured on IntentLoc-GUI-7B (P=791): ~5ms per call, ~4s per backward, ~16s per
optimizer step of pure single-threaded Python with the GPU completely idle.
Because the ranks reach their collectives at slightly different times, whichever
rank is slowest that step shows 0% GPU while the other seven burn 100% spinning
in NCCL, which is what made step time ~27s instead of ~7s.

The result is invariant within one autograd graph task: a graph task's
``exec_info`` is fixed when the engine computes dependencies, and
``_get_grad_fn_or_grad_acc`` returns a parameter's canonical (cached)
AccumulateGrad node, so every hook in a backward observes the same count.
Memoizing per graph task therefore returns bit-identical values while turning
P^2 calls into P.

Set ``DS_HOOK_COUNT_VERIFY=<n>`` to recompute and cross-check the first n cache
hits against the unmemoized function, raising on any mismatch.
"""

import os

import torch
import torch.distributed as dist


def rank0_print(*args):
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(*args, flush=True)


_original = None
_cached_task_id = None
# id(parameters) -> (parameters, count). The list is kept alive so that its id
# cannot be recycled onto a different object while the entry is live.
_cache = {}
_verify_budget = 0
_verified = 0


def _memoized_count_used_parameters_in_backward(parameters):
    global _cached_task_id, _verified

    task_id = torch._C._current_graph_task_id()
    if task_id == -1:
        # Outside a backward the original raises; preserve that.
        return _original(parameters)

    if task_id != _cached_task_id:
        _cached_task_id = task_id
        _cache.clear()

    key = id(parameters)
    entry = _cache.get(key)
    if entry is None or entry[0] is not parameters:
        count = _original(parameters)
        _cache[key] = (parameters, count)
        return count

    if _verified < _verify_budget:
        _verified += 1
        fresh = _original(parameters)
        if fresh != entry[1]:
            raise RuntimeError(
                "deepspeed_patch: memoized hook count diverged inside graph task "
                f"{task_id}: cached={entry[1]} recomputed={fresh}. The per-graph-task "
                "invariance assumption is violated; unset the patch.")
        if _verified == _verify_budget:
            rank0_print(f"[deepspeed_patch] verified {_verified} cache hits, all exact")

    return entry[1]


def apply_zero_hook_count_patch():
    """Replace the counter in the ZeRO stage modules that import it by name."""
    global _original, _verify_budget

    if _original is not None:
        return

    try:
        from deepspeed.runtime import utils as ds_utils
    except ImportError:
        rank0_print("[deepspeed_patch] deepspeed not available, skipping")
        return

    original = getattr(ds_utils, "count_used_parameters_in_backward", None)
    if original is None:
        rank0_print("[deepspeed_patch] no count_used_parameters_in_backward, "
                    "nothing to patch (deepspeed predates the O(P^2) hook accounting)")
        return

    _original = original
    _verify_budget = int(os.environ.get("DS_HOOK_COUNT_VERIFY", "0"))

    # The stage modules do `from ... import count_used_parameters_in_backward`,
    # so the name must be rebound in each of their namespaces.
    patched = []
    for mod_name in ("deepspeed.runtime.zero.stage3", "deepspeed.runtime.zero.stage_1_and_2"):
        try:
            module = __import__(mod_name, fromlist=["count_used_parameters_in_backward"])
        except ImportError:
            continue
        if getattr(module, "count_used_parameters_in_backward", None) is original:
            module.count_used_parameters_in_backward = _memoized_count_used_parameters_in_backward
            patched.append(mod_name.rsplit(".", 1)[-1])
    ds_utils.count_used_parameters_in_backward = _memoized_count_used_parameters_in_backward

    rank0_print(f"[deepspeed_patch] memoized count_used_parameters_in_backward per graph task "
                f"in {patched} (verify budget={_verify_budget})")
