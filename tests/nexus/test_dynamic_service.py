import uuid
from dataclasses import dataclass
from typing import Any

import nexusrpc
import nexusrpc.handler
import pytest

import temporalio.common
import temporalio.exceptions
import temporalio.nexus
from temporalio import workflow
from temporalio.client import (
    Client,
    NexusClient,
    NexusOperationHandle,
    WorkflowFailureError,
)
from temporalio.nexus.notifications import OnCompleteRequest, OnCompleteResponse
from temporalio.service import RPCError, RPCStatusCode
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import (
    ExecuteNexusOperationCancelInput,
    ExecuteNexusOperationStartInput,
    Interceptor,
    NexusOperationInboundInterceptor,
    Worker,
)
from tests.helpers import assert_eventually
from tests.helpers.nexus import make_nexus_endpoint_name


@workflow.defn
class DynamicServiceEchoWorkflow:
    @workflow.run
    async def run(self, value: str) -> str:
        return value


@workflow.defn
class DynamicServiceWaitingWorkflow:
    @workflow.run
    async def run(self) -> None:
        await workflow.wait_condition(lambda: False)


@dataclass
class DynamicServiceCallerInput:
    endpoint: str
    service: str
    operation: str
    value: str


@workflow.defn
class DynamicServiceCallerWorkflow:
    @workflow.run
    async def run(self, input: DynamicServiceCallerInput) -> Any:
        client = workflow.create_nexus_client(
            service=input.service, endpoint=input.endpoint
        )
        return await client.execute_operation(input.operation, input.value)


class RecordingInterceptor(Interceptor):
    def __init__(self) -> None:
        self.starts: list[tuple[str, str, type]] = []
        self.cancels: list[tuple[str, str]] = []

    def intercept_nexus_operation(
        self, next: NexusOperationInboundInterceptor
    ) -> NexusOperationInboundInterceptor:
        return _RecordingInbound(next, self)


class _RecordingInbound(NexusOperationInboundInterceptor):
    def __init__(
        self, next: NexusOperationInboundInterceptor, root: RecordingInterceptor
    ) -> None:
        super().__init__(next)
        self._root = root

    async def execute_nexus_operation_start(
        self, input: ExecuteNexusOperationStartInput
    ) -> (
        nexusrpc.handler.StartOperationResultSync[Any]
        | nexusrpc.handler.StartOperationResultAsync
    ):
        self._root.starts.append(
            (input.ctx.service, input.ctx.operation, type(input.input))
        )
        return await self.next.execute_nexus_operation_start(input)

    async def execute_nexus_operation_cancel(
        self, input: ExecuteNexusOperationCancelInput
    ) -> None:
        self._root.cancels.append((input.ctx.service, input.ctx.operation))
        return await self.next.execute_nexus_operation_cancel(input)


@nexusrpc.handler.service_handler(name="tools")
class Tools:
    @nexusrpc.handler.sync_operation
    async def list_tools(
        self, _ctx: nexusrpc.handler.StartOperationContext, _input: str
    ) -> str:
        return "manifest"


@nexusrpc.handler.service_handler(dynamic=True)
class DynamicServices:
    @temporalio.nexus.temporal_operation
    async def describe(
        self, _client: temporalio.nexus.TemporalNexusClient, input: str
    ) -> str:
        return f"{temporalio.nexus.info().service}:{input}"

    @temporalio.nexus.temporal_operation(dynamic=True)
    async def forward(
        self,
        client: temporalio.nexus.TemporalNexusClient,
        input: temporalio.common.RawValue,
    ) -> temporalio.nexus.TemporalOperationResult[Any]:
        info = temporalio.nexus.info()
        if info.service == "missing":
            raise nexusrpc.HandlerError(
                "Unknown service", type=nexusrpc.HandlerErrorType.NOT_FOUND
            )
        value = temporalio.nexus.client().data_converter.payload_converter.from_payload(
            input.payload, str
        )
        if info.operation == "wait":
            return await client.start_workflow(
                DynamicServiceWaitingWorkflow.run, id=value
            )
        return await client.start_workflow(
            DynamicServiceEchoWorkflow.run,
            f"{info.service}/{info.operation}:{value}",
            id=str(uuid.uuid4()),
        )


# 1. Register a named "tools" service and a dynamic service.
# 2. Call each operation from a caller Workflow under the requested service name.
# 3. Check that named services take precedence, that an unknown operation in a named
#    service returns NOT_FOUND, and that the dynamic service sees the requested names.
# 4. Check that interceptors receive decoded input for named operations and RawValue
#    for the dynamic operation.
@pytest.mark.requires_local_server
@pytest.mark.parametrize(
    ["service", "operation", "expected", "input_type"],
    [
        ("tools", "list_tools", "manifest", str),
        ("tools", "create", None, None),
        ("orders", "describe", "orders:hello", str),
        ("orders", "create", "orders/create:hello", temporalio.common.RawValue),
        ("missing", "create", None, temporalio.common.RawValue),
    ],
)
async def test_workflow_caller_routes_to_dynamic_service(
    client: Client,
    env: WorkflowEnvironment,
    service: str,
    operation: str,
    expected: str | None,
    input_type: type | None,
):
    if env.supports_time_skipping_v1:
        pytest.skip("Nexus requires a local server")
    task_queue = str(uuid.uuid4())
    endpoint = make_nexus_endpoint_name(task_queue)
    await env.create_nexus_endpoint(endpoint, task_queue)

    interceptor = RecordingInterceptor()
    async with Worker(
        client,
        task_queue=task_queue,
        nexus_service_handlers=[Tools(), DynamicServices()],
        workflows=[DynamicServiceCallerWorkflow, DynamicServiceEchoWorkflow],
        interceptors=[interceptor],
    ):
        caller = await client.start_workflow(
            DynamicServiceCallerWorkflow.run,
            DynamicServiceCallerInput(endpoint, service, operation, "hello"),
            id=str(uuid.uuid4()),
            task_queue=task_queue,
        )
        if expected is None:
            with pytest.raises(WorkflowFailureError) as err:
                await caller.result()
            assert isinstance(
                err.value.__cause__, temporalio.exceptions.NexusOperationError
            )
            handler_error = err.value.__cause__.__cause__
            assert isinstance(handler_error, nexusrpc.HandlerError)
            assert handler_error.type == nexusrpc.HandlerErrorType.NOT_FOUND
        else:
            assert await caller.result() == expected
    assert interceptor.starts == (
        [(service, operation, input_type)] if input_type else []
    )


# A dynamic service has no name, so callers must pass the requested service name.
async def test_callers_reject_dynamic_service_class(client: Client):
    with pytest.raises(ValueError, match="has no service name"):
        _ = workflow.create_nexus_client(service=DynamicServices, endpoint="endpoint")
    with pytest.raises(ValueError, match="has no service name"):
        _ = client.create_nexus_client(DynamicServices, "endpoint")


@nexusrpc.handler.service_handler(dynamic=True)
class DynamicCallbackService:
    @nexusrpc.handler.sync_operation
    async def done(
        self,
        _ctx: nexusrpc.handler.StartOperationContext,
        _input: OnCompleteRequest[str, str],
    ) -> OnCompleteResponse:
        return OnCompleteResponse()


def test_completion_callback_rejects_dynamic_service_operation():
    with pytest.raises(ValueError, match="give the service and operation names"):
        _ = temporalio.nexus.create_completion_callback(
            operation=DynamicCallbackService.done,
            task_queue="task-queue",
            source_context="context",
        )


# 1. Start a Worker with only a dynamic service.
# 2. Start a Workflow-backed operation under an unregistered service name and cancel it.
# 3. Check that the backing Workflow is canceled and interceptors saw both requests.
@pytest.mark.requires_local_server
async def test_standalone_caller_cancels_dynamic_service_operation(
    client: Client, env: WorkflowEnvironment
):
    if env.supports_time_skipping_v1:
        pytest.skip("Nexus requires a local server")
    task_queue = str(uuid.uuid4())
    endpoint = make_nexus_endpoint_name(task_queue)
    await env.create_nexus_endpoint(endpoint, task_queue)

    interceptor = RecordingInterceptor()
    backing_id = str(uuid.uuid4())
    async with Worker(
        client,
        task_queue=task_queue,
        nexus_service_handlers=[DynamicServices()],
        workflows=[DynamicServiceWaitingWorkflow],
        interceptors=[interceptor],
    ):
        nexus_client: NexusClient[Any] = client.create_nexus_client("orders", endpoint)
        handle: NexusOperationHandle[Any] = await nexus_client.start_operation(
            "wait", backing_id, id=str(uuid.uuid4())
        )
        backing = client.get_workflow_handle(backing_id)

        async def started():
            try:
                _ = await backing.describe()
            except RPCError as err:
                assert err.status != RPCStatusCode.NOT_FOUND
                raise

        # The standalone start returns before the handler starts the backing Workflow.
        await assert_eventually(started)
        await handle.cancel()
        with pytest.raises(WorkflowFailureError) as err:
            await backing.result()
        assert isinstance(err.value.__cause__, temporalio.exceptions.CancelledError)
    assert interceptor.starts == [("orders", "wait", temporalio.common.RawValue)]
    assert interceptor.cancels == [("orders", "wait")]
