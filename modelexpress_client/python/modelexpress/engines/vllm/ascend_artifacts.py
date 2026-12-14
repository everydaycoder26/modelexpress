# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Portable, file-backed Ascend compiler artifacts shared by local TP ranks."""

from __future__ import annotations

import hashlib
import json
import logging
import sys
import tempfile
from dataclasses import replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch

from ... import envs, p2p_pb2
from ...load_strategy.context import LoadContext
from ...metadata.artifact_transfer import ArtifactCacheRoot, TarredArtifactTransfer

logger = logging.getLogger(__name__)


class AscendCacheTransfer(TarredArtifactTransfer):
    """Install complete cache entries without overwriting a local compilation."""

    def install(self, header: p2p_pb2.GetArtifactManifestHeaderResponse) -> None:
        root = self.roots[0]
        target = root.target_root
        target.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            stage = Path(tmp)
            staged = replace(self, roots=(replace(root, target_root=stage),))
            TarredArtifactTransfer.install(staged, header)
            for entry in stage.iterdir():
                dest = target / entry.name
                if not dest.exists() and not dest.is_symlink():
                    entry.rename(dest)


def _fingerprint(ctx: LoadContext) -> dict[str, str]:
    config = ctx.adapter.vllm_config
    params = ctx.identity.extra_parameters
    fields = {
        "accelerator": "npu",
        "artifact_backend": "hixl",
        "artifact_schema": "1",
        "ascend_soc": params.get("ascend_soc", ""),
        "cann_version": params.get("cann_version", ""),
        "vllm_ascend_version": params.get("vllm_ascend_version", ""),
        "torch_npu_version": version("torch-npu"),
        "python_abi": sys.implementation.cache_tag,
    }
    for package in ("triton-ascend", "torchair", "npugraph-ex"):
        try:
            fields[package] = version(package)
        except PackageNotFoundError:
            continue
    if not all(fields.values()) or not ctx.identity.backend_framework_version:
        raise ValueError("incomplete Ascend compiler fingerprint")
    if hasattr(config, "compile_factors"):
        from vllm.compilation.caching import compute_env_and_config_hashes

        hashes = compute_env_and_config_hashes(config)[:2]
    else:
        hashes = (config.compute_hash(),)
    if not all(hashes):
        raise ValueError("missing vLLM compile hash")
    settings = (
        hashes,
        config.model_config.max_model_len,
        config.scheduler_config.max_num_seqs,
        config.scheduler_config.max_num_batched_tokens,
        envs.MX_ARTIFACT_COMPILE_CONFIG_DIGEST,
    )
    fields["config_digest"] = hashlib.sha256(json.dumps(settings).encode()).hexdigest()
    return fields


def ascend_artifact_transfers(
    ctx: LoadContext,
    bundle: Path,
    compile_root: Path,
    triton_root: Path,
) -> list[tuple[AscendCacheTransfer, p2p_pb2.SourceIdentity]]:
    try:
        if ctx.adapter.vllm_config.model_config.enforce_eager:
            return []
        params = _fingerprint(ctx)
        params["compile_root"] = str(compile_root.resolve())
        params["triton_root"] = str(triton_root.resolve())
    except Exception as exc:
        logger.warning("Skipping Ascend cache transfer: %s", exc)
        return []

    specs = [
        (
            "torch_compile_cache",
            compile_root,
            p2p_pb2.MX_SOURCE_TYPE_TORCH_COMPILE_CACHE,
        )
    ]
    if "triton-ascend" in params:
        specs.append(("triton_cache", triton_root, p2p_pb2.MX_SOURCE_TYPE_TRITON_CACHE))
    result = []
    for name, root, kind in specs:
        identity = p2p_pb2.SourceIdentity()
        identity.CopyFrom(ctx.identity)
        identity.mx_source_type = kind
        identity.torch_version = torch.__version__
        identity.compile_config_digest = params["config_digest"]
        identity.extra_parameters.update(params)
        transfer = AscendCacheTransfer(
            name=name,
            mx_source_type=kind,
            roots=(ArtifactCacheRoot("primary", root, root),),
            bundle_root=bundle / name,
        )
        result.append((transfer, identity))
    return result
