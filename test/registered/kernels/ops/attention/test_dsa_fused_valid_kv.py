import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsa.triton_kernel import (
    build_valid_kv_indptr_and_indices,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.kits.attention_unittest.attention_methods.dsa_attention import (
    DSA_PAGE_SIZE,
    DSAAttentionCase,
    run_dsa_sparse_decode_impl_variant_case,
)

register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd-mi35x")


class TestDSAFusedValidKv(unittest.TestCase):
    def _table(self, bs, topk, seed):
        generator = torch.Generator().manual_seed(seed)
        table = torch.randint(
            0, 4096, (bs, topk), generator=generator, dtype=torch.int32
        )
        table[torch.rand((bs, topk), generator=generator) < 0.4] = -1
        table[0] = -1
        if bs > 1:
            table[1] = torch.arange(topk, dtype=torch.int32)
        return table

    def _buffers(self, table):
        bs, topk = table.shape
        return (
            torch.empty(bs + 1, device="cuda", dtype=torch.int32),
            torch.empty(bs * topk, device="cuda", dtype=torch.int32),
            torch.empty(bs, device="cuda", dtype=torch.int32),
        )

    def _check(self, table, indptr, indices):
        counts = (table != -1).sum(dim=1)
        expected = torch.cat([torch.zeros(1, dtype=torch.int64), counts.cumsum(0)])
        torch.testing.assert_close(indptr.cpu().long(), expected, atol=0, rtol=0)
        torch.testing.assert_close(
            indices[: expected[-1]].cpu(), table[table != -1], atol=0, rtol=0
        )

    def test_csr(self):
        for bs in (1, 17, 256):
            for topk in (128, 2048):
                with self.subTest(bs=bs, topk=topk):
                    table = self._table(bs, topk, seed=bs)
                    # Padding between rows must not require a dense input copy.
                    wide = torch.empty(bs, topk * 2, device="cuda", dtype=torch.int32)
                    device_table = wide[:, :topk]
                    device_table.copy_(table)
                    indptr, indices, scratch = self._buffers(table)
                    build_valid_kv_indptr_and_indices(
                        device_table, indptr, indices, bs, scratch
                    )
                    self._check(table, indptr, indices)

    def test_graph_replay_refreshes_csr(self):
        bs, topk = 17, 2048
        table = self._table(bs, topk, seed=0)
        device_table = table.cuda()
        indptr, indices, scratch = self._buffers(table)

        def build():
            build_valid_kv_indptr_and_indices(
                device_table, indptr, indices, bs, scratch
            )

        build()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            build()
        for seed in (1, 2, 3):
            table = self._table(bs, topk, seed)
            device_table.copy_(table)
            graph.replay()
            self._check(table, indptr, indices)

    def test_aiter_decode_consumer(self):
        from sglang.srt.layers.attention import dsa_backend

        case = DSAAttentionCase(
            name="dsa_aiter_fused_csr",
            backend="dsa",
            forward_mode=ForwardMode.DECODE,
            num_heads=4,
            num_kv_heads=1,
            page_size=DSA_PAGE_SIZE,
            prefix_lens=(128,),
        )
        with patch.object(
            dsa_backend,
            "build_valid_kv_indptr_and_indices",
            wraps=build_valid_kv_indptr_and_indices,
        ) as builder:
            run_dsa_sparse_decode_impl_variant_case(self, case, "aiter")
        builder.assert_called()


if __name__ == "__main__":
    unittest.main()
