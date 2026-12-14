# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ascend artifact compatibility, staging and HIXL host-buffer tests."""

import ctypes
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from modelexpress import p2p_pb2 as pb
from modelexpress.engines.vllm import artifacts, ascend_artifacts
from modelexpress.metadata.artifact_transfer import HixlArtifactChunkManager
from modelexpress.metadata.hixl_host import HixlHostPool
from modelexpress.metadata.k8s_service_client import MxK8sServiceClient
from modelexpress.metadata.source_id import compute_mx_source_id


@pytest.fixture
def ctx(monkeypatch, tmp_path):
    monkeypatch.setenv("MX_ARTIFACT_TRANSFER", "1")
    monkeypatch.setenv("MX_ARTIFACT_BACKEND", "hixl")
    monkeypatch.setenv("MX_NPU_TRANSFER_BACKEND", "hixl")
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    monkeypatch.setattr(ascend_artifacts, "version", lambda name: "1.0")
    config = NS(
        compute_hash=lambda: "config-key",
        model_config=NS(enforce_eager=False, max_model_len=512),
        scheduler_config=NS(max_num_seqs=2, max_num_batched_tokens=512),
    )
    return NS(
        identity=pb.SourceIdentity(
            backend_framework_version="0.34",
            model_name="test",
            extra_parameters=dict(
                ascend_soc="950DT", cann_version="9", vllm_ascend_version="0.30"
            ),
        ),
        adapter=NS(vllm_config=config),
        accelerator_backend=NS(name="npu"),
        worker_id="test",
        worker_rank=0,
        local_rank=0,
        device_id=0,
        serve_p2p_source=True,
    )


def _ids(ctx):
    return [compute_mx_source_id(i) for _, i in artifacts._vllm_artifact_transfers(ctx)]


def test_only_portable_ascend_caches(ctx, monkeypatch):
    original = ctx.identity.SerializeToString()
    transfers = artifacts._vllm_artifact_transfers(ctx)
    assert [t.name for t, _ in transfers] == ["torch_compile_cache", "triton_cache"]
    assert ctx.identity.SerializeToString() == original
    before = _ids(ctx)
    ctx.device_id = 3
    assert _ids(ctx) == before
    ctx.adapter.vllm_config.scheduler_config.max_num_seqs += 1
    assert set(before).isdisjoint(_ids(ctx))
    ctx.adapter.vllm_config.model_config.enforce_eager = True
    assert not _ids(ctx)


@pytest.mark.parametrize("key", ["ascend_soc", "cann_version", "vllm_ascend_version"])
def test_compatibility_fails_closed(ctx, key):
    before = _ids(ctx)
    ctx.identity.extra_parameters[key] += ".1"
    assert set(before).isdisjoint(_ids(ctx))
    del ctx.identity.extra_parameters[key]
    assert _ids(ctx) == []


def test_rank_zero_service_does_not_change_weight_routing():
    client = MxK8sServiceClient(worker_rank=1, service_pattern="worker-{rank}:1234")
    assert client.artifact_endpoint() == "worker-0:1234"
    assert client._resolve_endpoint() == "worker-1:1234"


@pytest.fixture
def runtime(monkeypatch):
    buffers = {}

    def alloc(size):
        raw = ctypes.create_string_buffer(size)
        buffers[ctypes.addressof(raw)] = raw
        return ctypes.addressof(raw), 0

    def read(peer, op, ops, timeout):
        for dst, src, size in ops:
            ctypes.memmove(dst, src, size)
        return 0

    def engine():
        obj = Mock()
        obj.initialize.return_value = obj.connect.return_value = (
            obj.disconnect.return_value
        ) = 0
        obj.register_mem.return_value = (0, "handle")
        obj.deregister_mem.return_value = 0
        obj.transfer_sync.side_effect = read
        return obj

    rt = NS(
        set_device=lambda dev: 0,
        malloc_host=alloc,
        free_host=lambda ptr: int(buffers.pop(ptr) is None),
    )
    monkeypatch.setitem(sys.modules, "acl", NS(rt=rt))
    monkeypatch.setitem(
        sys.modules,
        "hixl",
        NS(
            Hixl=engine,
            MEM_HOST=1,
            READ=0,
            MemDesc=lambda *args: args,
            TransferOpDesc=lambda *args: args,
        ),
    )
    return buffers


def test_hixl_host_chunks(ctx, runtime, tmp_path):
    transfer, _ = artifacts._vllm_artifact_transfers(ctx)[0]
    source = transfer.roots[0].source_root
    source.mkdir(parents=True)
    (source / "compiled").write_bytes(b"abc")
    bundle = transfer.prepare_source()
    pool = HixlHostPool(0, "127.0.0.1")
    receiver = HixlHostPool(1, "127.0.0.1")
    manager = HixlArtifactChunkManager(pool)
    manager.allocate_host_buffers(bundle.manifest)
    try:
        chunk = bundle.manifest.chunks[0]
        lease, desc, endpoint = manager.prepare(
            bundle.manifest, bundle.artifact_id, chunk
        )
        (buf,) = receiver.allocate(chunk.length, 1)
        response = pb.PrepareArtifactChunkResponse(
            source=desc, chunk=chunk, source_metadata=endpoint
        )
        receiver.read([response], [NS(buffer=buf)], 5)
        assert buf.numpy().tobytes() == transfer.target_file_paths()[0].read_bytes()
        response.source.length += 1
        with pytest.raises(ValueError, match="descriptor"):
            receiver.read([response], [NS(buffer=buf)], 5)
        manager.release(lease)
    finally:
        receiver.close()
        manager.close()
    assert not runtime


def test_registration_failure_releases_host_memory(runtime, monkeypatch):
    fake = sys.modules["hixl"].Hixl()
    fake.register_mem.return_value = (1, None)
    monkeypatch.setattr(sys.modules["hixl"], "Hixl", lambda: fake)
    with pytest.raises(RuntimeError, match="register_mem"):
        HixlHostPool(0, "127.0.0.1").allocate(1024, 2)
    assert not runtime
    fake.finalize.assert_called_once()


def test_publish_uses_preload_fingerprint(ctx, monkeypatch):
    lifecycle = artifacts._artifact_lifecycle
    seen = []

    def capture(_ctx, factory, **kwargs):
        seen.append([compute_mx_source_id(identity) for _, identity in factory()])

    monkeypatch.setattr(lifecycle, "install_artifacts", capture)
    monkeypatch.setattr(lifecycle, "schedule_artifact_publish", capture)
    artifacts.install_vllm_cache_artifacts(ctx)
    ctx.adapter.vllm_config.compute_hash = lambda: "changed-during-moe-init"
    artifacts.schedule_vllm_cache_artifact_publish(ctx)
    assert seen[0] == seen[1]
    assert seen[0] != _ids(ctx)


def test_install_preserves_local_cache_and_rejects_unsafe_archives(ctx, tmp_path):
    import io
    import tarfile

    transfer, _ = artifacts._vllm_artifact_transfers(ctx)[0]
    target = transfer.roots[0].target_root
    target.mkdir(parents=True)
    (target / "existing").write_bytes(b"local")
    archive = transfer.target_file_paths()[0]
    archive.parent.mkdir(parents=True, exist_ok=True)
    header = pb.GetArtifactManifestHeaderResponse(
        files=[pb.ArtifactManifestFile(path=str(archive))]
    )

    def write_archive(names):
        with tarfile.open(archive, "w") as output:
            for name in names:
                entry = tarfile.TarInfo(name)
                entry.size = 6
                output.addfile(entry, io.BytesIO(b"remote"))

    write_archive(["compiled", "../unexpected"])
    with pytest.raises(ValueError, match="unsafe"):
        transfer.install(header)
    assert not (target / "compiled").exists()
    write_archive(["compiled", "existing"])
    transfer.install(header)
    assert (target / "existing").read_bytes() == b"local"
    assert (target / "compiled").read_bytes() == b"remote"


def test_no_cache_publication_from_nonleader(ctx, monkeypatch):
    publish = Mock()
    monkeypatch.setattr(
        artifacts._artifact_lifecycle, "schedule_artifact_publish", publish
    )
    ctx.local_rank = 1
    artifacts.schedule_vllm_cache_artifact_publish(ctx)
    publish.assert_not_called()


def test_config_and_path_partition_cache(ctx, monkeypatch, tmp_path):
    before = _ids(ctx)
    monkeypatch.setenv("MX_ARTIFACT_COMPILE_CONFIG_DIGEST", "custom-fusion")
    after = _ids(ctx)
    assert set(before).isdisjoint(after)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "new-triton"))
    assert set(after).isdisjoint(_ids(ctx))
