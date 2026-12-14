# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CANN host buffers for one artifact publication or fetch."""

from __future__ import annotations

import atexit
import ctypes
import ipaddress
import logging
import socket
import threading
from uuid import uuid4

import torch

from ..hixl_transfer import _check

logger = logging.getLogger(__name__)


class HixlHostPool:
    """Keep artifact registrations and connections separate from weight HBM."""

    def __init__(self, device_id: int, host: str):
        self.lock = threading.RLock()
        self.device_id = device_id
        self.host = host
        self.agent_name = f"hixl-artifact-{uuid4().hex}"
        self.endpoint = ""
        self._engine = None
        self._handle = None
        self._ptr = None
        self._peer = ""

    def allocate(self, size: int, count: int) -> list[torch.Tensor]:
        import acl
        import hixl

        if (
            self._engine is not None
            or not 0 < size <= 64 * 1024**2
            or not 0 < count <= 4
        ):
            raise ValueError("Invalid HIXL artifact pool size or active registration")
        _check("set_device", acl.rt.set_device(self.device_id))
        with socket.socket() as sock:
            sock.bind((self.host, 0))
            host, port = sock.getsockname()
        self.endpoint = f"{host}:{port}"
        engine = hixl.Hixl()
        _check("initialize", engine.initialize(self.endpoint, {}))
        self._engine = engine
        try:
            total = size * count
            ptr, status = acl.rt.malloc_host(total)
            _check("malloc_host", status)
            self._ptr = ptr
            ctypes.memset(ptr, 0, total)
            status, handle = engine.register_mem(
                hixl.MemDesc(ptr, total), hixl.MEM_HOST
            )
            _check("register_mem", status)
            self._handle = handle
            raw = (ctypes.c_uint8 * total).from_address(ptr)
            buffers = list(torch.frombuffer(raw, dtype=torch.uint8).split(size))
        except Exception:
            self.close()
            raise
        atexit.register(self.close)
        return buffers

    def read(self, prepared, slots, timeout: float) -> None:
        import hixl

        engine = self._engine
        if engine is None:
            raise RuntimeError("HIXL host pool is not initialized")
        endpoint = prepared[0].source_metadata.decode("ascii")
        host, port = endpoint.rsplit(":", 1)
        if ipaddress.ip_address(host).version != 4 or not 0 < int(port) <= 65535:
            raise ValueError("Invalid HIXL artifact endpoint")
        if endpoint == self.endpoint or (self._peer and endpoint != self._peer):
            raise ValueError("Unexpected HIXL artifact peer")
        ops = []
        for i, response in enumerate(prepared):
            buf = slots[i].buffer
            addr, length = response.source.addr, response.source.length
            if (
                response.source_metadata != endpoint.encode("ascii")
                or length != response.chunk.length
                or not 0 < length <= buf.numel()
                or not addr
                or addr + length > 1 << 64
            ):
                raise ValueError("Invalid HIXL artifact descriptor")
            ops.append(hixl.TransferOpDesc(buf.data_ptr(), addr, length))
        timeout_ms = int(timeout * 1000)
        if not self._peer:
            _check("connect", engine.connect(endpoint, timeout_ms))
            self._peer = endpoint
        _check(
            "artifact READ", engine.transfer_sync(endpoint, hixl.READ, ops, timeout_ms)
        )
        logger.info(
            "HIXL artifact READ complete: %d chunks, %d bytes",
            len(ops),
            sum(r.source.length for r in prepared),
        )

    def close(self) -> None:
        with self.lock:
            self._close()

    def _close(self) -> None:
        engine = self._engine
        if engine is None:
            return
        import acl

        _check("set_device", acl.rt.set_device(self.device_id))
        if self._peer:
            try:
                _check("disconnect", engine.disconnect(self._peer, 5000))
            except Exception:
                logger.warning("HIXL artifact disconnect failed", exc_info=True)
            self._peer = ""
        if self._handle is not None:
            _check("deregister_mem", engine.deregister_mem(self._handle))
            self._handle = None
        engine.finalize()
        self._engine = None
        if self._ptr is not None:
            _check("free_host", acl.rt.free_host(self._ptr))
            self._ptr = None
        atexit.unregister(self.close)
