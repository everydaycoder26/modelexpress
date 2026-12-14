# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker-to-worker artifact transports using registered host memory."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .. import p2p_pb2
from ..topology import blocks_selection, resolve_policy
from .artifact_transfer import (
    ArtifactBundle,
    ArtifactTransfer,
    PublishedArtifactSource,
    discover_artifact_source,
    publish_artifact_source,
    transfer_artifact_from_worker,
)
from .artifact_transport import (
    ArtifactCacheMiss,
    ArtifactInstallDisposition,
    ArtifactInstallState,
    ArtifactInstallStatus,
    ArtifactTransport,
    ArtifactTransportContext,
    ArtifactTransportUnavailable,
    PublicationHandle,
    StagedArtifact,
)
from .hixl_host import HixlHostPool
from .k8s_service_client import MxK8sServiceClient
from .source_id import compute_mx_source_id
from .publish import _get_worker_server

if TYPE_CHECKING:
    from ..nixl_transfer import NixlTransferManager
    from .worker_server import WorkerGrpcServer


@dataclass
class WorkerPublicationHandle(PublicationHandle):
    """Handle for live P2P artifact publication resources."""

    source: PublishedArtifactSource
    transport: str = "nixl"

    @property
    def identifier(self) -> str:
        return self.source.endpoint.mx_source_id

    def stop(self) -> None:
        self.source.stop()


NixlPublicationHandle = WorkerPublicationHandle


class WorkerArtifactTransport(ArtifactTransport):
    """Share discovery, manifest and lease handling between P2P transports."""

    name: str
    # A P2P source exposes the local artifact after startup, independently of
    # whether this worker fetched a remote copy or rebuilt it locally.
    publish_requires_install_state = False
    # Retry transient registration and source-publication failures while the
    # serving worker remains available.
    retry_publish_on_failure = True

    def state_after_cache_miss(self) -> ArtifactInstallState:
        """Suppress duplicate remote discovery after a cache miss."""
        return ArtifactInstallState(ArtifactInstallStatus.ATTEMPTED)

    def resolve_install_state(
        self, state: ArtifactInstallState
    ) -> ArtifactInstallDisposition:
        """Any existing install marker suppresses another fetch in this pod."""
        return ArtifactInstallDisposition.SKIP

    def should_publish(self, state: ArtifactInstallState | None) -> bool:
        """A live source is published after either a hit or a miss."""
        return True

    def check_publishable(self) -> None:
        """Reject an unknown required domain before cache preparation."""
        if blocks_selection(resolve_policy(timeout=0)):
            raise LookupError("required artifact publish topology is unknown")

    def __init__(
        self,
        *,
        mx_client: Any | None = None,
        nixl_manager: NixlTransferManager | HixlHostPool | None = None,
        worker_id: str = "",
        worker_rank: int = 0,
        device_id: int = 0,
        worker_grpc_server: WorkerGrpcServer | None = None,
    ) -> None:
        """Bind worker resources to this adapter."""
        self._mx_client = mx_client
        self._nixl_manager = nixl_manager
        self._worker_id = worker_id
        self._worker_rank = worker_rank
        self._device_id = device_id
        self._worker_grpc_server = worker_grpc_server

    def _source(self, identity, context):
        source = discover_artifact_source(
            self._mx_client,
            identity,
            worker_rank=None,
            node_rank=context.node_rank,
            accelerator=context.accelerator,
        )
        return source.worker_grpc_endpoint, source.mx_source_id, source.artifact_id

    def fetch(
        self,
        artifact: ArtifactTransfer,
        identity: p2p_pb2.SourceIdentity,
        context: ArtifactTransportContext,
    ) -> StagedArtifact:
        if self._mx_client is None or self._nixl_manager is None:
            raise ArtifactTransportUnavailable(
                f"{self.name.upper()} artifact fetch requires a client and transfer manager"
            )
        try:
            endpoint, source_id, artifact_id = self._source(identity, context)
            header = transfer_artifact_from_worker(
                endpoint,
                source_id,
                artifact_id,
                self._nixl_manager,
                target_file_paths=artifact.target_file_paths(),
            )
        except LookupError as exc:
            raise ArtifactCacheMiss(str(exc)) from exc
        except Exception as exc:
            raise ArtifactTransportUnavailable(
                f"{self.name.upper()} artifact fetch failed for {artifact.name}: {exc}"
            ) from exc
        return StagedArtifact(header=header, transport=self.name)

    def publish(
        self,
        artifact: ArtifactTransfer,
        identity: p2p_pb2.SourceIdentity,
        bundle: ArtifactBundle,
        context: ArtifactTransportContext,
    ) -> PublicationHandle:
        if self._mx_client is None or self._nixl_manager is None:
            raise ArtifactTransportUnavailable(
                f"{self.name.upper()} artifact publish requires a client and transfer manager"
            )
        worker_grpc_server = self._worker_grpc_server or _get_worker_server(
            self._device_id
        )
        if worker_grpc_server is None:
            raise ArtifactTransportUnavailable(
                f"{self.name.upper()} artifact publish requires a worker gRPC server"
            )
        try:
            source = publish_artifact_source(
                mx_client=self._mx_client,
                transfer=artifact,
                bundle=bundle,
                identity=identity,
                nixl_manager=self._nixl_manager,
                worker_id=self._worker_id,
                worker_grpc_server=worker_grpc_server,
                worker_rank=self._worker_rank,
                node_rank=context.node_rank,
                accelerator=context.accelerator,
            )
        except Exception as exc:
            raise ArtifactTransportUnavailable(
                f"{self.name.upper()} artifact publish failed for {artifact.name}: {exc}"
            ) from exc
        return WorkerPublicationHandle(source, transport=self.name)


class NixlArtifactTransport(WorkerArtifactTransport):
    name = "nixl"


class HixlArtifactTransport(WorkerArtifactTransport):
    name = "hixl"

    def _source(self, identity, context):
        if isinstance(self._mx_client, MxK8sServiceClient):
            # Pin all manifest and chunk RPCs to one channel. The worker
            # selects its sole sealed manifest for the compatibility ID.
            self.check_publishable()
            policy = resolve_policy(timeout=0)
            if policy and policy.required:
                raise ArtifactCacheMiss(
                    "Cannot verify a Service peer's transfer domain"
                )
            return (
                self._mx_client.artifact_endpoint(),
                compute_mx_source_id(identity),
                "",
            )
        return super()._source(identity, context)
