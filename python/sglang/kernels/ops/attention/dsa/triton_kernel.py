import torch
import triton
import triton.language as tl


@triton.jit
def _get_valid_kv_indices_kernel(
    page_table_ptr,  # [bs, topk]
    kv_indptr_ptr,  # [bs + 1]
    kv_indices_ptr,  # [bs * topk] output buffer
    topk: tl.constexpr,
):
    """
    Extract valid indices (non -1) from page_table into kv_indices.
    Each program handles one batch.
    """
    batch_id = tl.program_id(0)

    # Get the start position for this batch in kv_indices
    dst_start = tl.load(kv_indptr_ptr + batch_id)

    # Load all topk indices for this batch
    src_offset = batch_id * topk
    offsets = tl.arange(0, topk)
    indices = tl.load(page_table_ptr + src_offset + offsets)

    # Count valid indices and compact them
    mask = indices != -1

    # Use prefix sum to compute destination positions for valid elements
    # For each position, count how many valid elements are before it
    prefix_sum = tl.cumsum(mask.to(tl.int32), axis=0) - 1

    # Store valid indices to their compacted positions
    dst_positions = dst_start + prefix_sum
    tl.store(kv_indices_ptr + dst_positions, indices, mask=mask)


# The fused builder materializes the whole `kv_indptr` prefix sum inside every
# program, so the batch-wide tile has to stay small enough to keep in registers.
_FUSED_VALID_KV_MAX_BS = 256


@triton.jit
def _count_valid_kv_kernel(
    page_table_ptr,  # [bs, topk]
    valid_counts_ptr,  # [bs] output buffer
    page_table_stride0,
    topk: tl.constexpr,
):
    batch_id = tl.program_id(0)
    offsets = tl.arange(0, topk)
    indices = tl.load(page_table_ptr + batch_id * page_table_stride0 + offsets)
    tl.store(valid_counts_ptr + batch_id, tl.sum((indices != -1).to(tl.int32), axis=0))


@triton.jit
def _build_valid_kv_indptr_indices_kernel(
    page_table_ptr,  # [bs, topk]
    valid_counts_ptr,  # [bs]
    kv_indptr_ptr,  # [bs + 1] output
    kv_indices_ptr,  # [bs * topk] output buffer
    page_table_stride0,
    bs,
    topk: tl.constexpr,
    MAX_BS: tl.constexpr,
):
    batch_id = tl.program_id(0)

    batch_offsets = tl.arange(0, MAX_BS)
    counts = tl.load(valid_counts_ptr + batch_offsets, mask=batch_offsets < bs, other=0)
    inclusive_counts = tl.cumsum(counts, axis=0)
    this_batch = batch_offsets == batch_id
    batch_end = tl.sum(tl.where(this_batch, inclusive_counts, 0), axis=0)
    dst_start = batch_end - tl.sum(tl.where(this_batch, counts, 0), axis=0)

    if batch_id == 0:
        tl.store(kv_indptr_ptr, 0)
    tl.store(kv_indptr_ptr + batch_id + 1, batch_end)

    offsets = tl.arange(0, topk)
    indices = tl.load(page_table_ptr + batch_id * page_table_stride0 + offsets)
    mask = indices != -1
    prefix_sum = tl.cumsum(mask.to(tl.int32), axis=0) - 1
    tl.store(kv_indices_ptr + dst_start + prefix_sum, indices, mask=mask)


def get_valid_kv_indices(
    page_table_1: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    bs: int,
):
    """
    Extract valid indices from page_table_1 into kv_indices buffer.

    Args:
        page_table_1: [bs, topk] page table with -1 as invalid
        kv_indptr: [bs + 1] cumulative count of valid indices per batch
        kv_indices: [bs * topk] pre-allocated output buffer
        bs: batch size
    """
    topk = page_table_1.shape[1]
    grid = (bs,)
    _get_valid_kv_indices_kernel[grid](
        page_table_1,
        kv_indptr,
        kv_indices,
        topk,
    )


def build_valid_kv_indptr_and_indices(
    page_table: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    bs: int,
    valid_counts: torch.Tensor,
):
    """Build CSR for a nonempty batch of at most 256 row-contiguous tables.

    The caller owns all output and scratch buffers, including during graph replay.
    Like get_valid_kv_indices, the table width must be a power of two.
    """
    topk = page_table.shape[1]
    _count_valid_kv_kernel[(bs,)](page_table, valid_counts, page_table.stride(0), topk)
    _build_valid_kv_indptr_indices_kernel[(bs,)](
        page_table,
        valid_counts,
        kv_indptr,
        kv_indices,
        page_table.stride(0),
        bs,
        topk,
        _FUSED_VALID_KV_MAX_BS,
    )
