# @spec[PARKOUR.md#Requirements]
"""Bounded asyncio DAG scheduler for PARKOUR worker nodes."""

import asyncio
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple, TypeVar

from .planning import ExecutionPlan, SubtaskSpec


class ParkourLimitError(RuntimeError):
    """Raised when a PARKOUR runtime limit is reached."""

    is_parkour_limit = True


_ResultT = TypeVar("_ResultT")


@dataclass(frozen=True)
class DependencyContext:
    node_id: str
    output: str
    truncated: bool = False


@dataclass(frozen=True)
class WorkerResult:
    output: str
    model_id: str
    tokens: int = 0
    cost_usd: float = 0.0
    # Bounded source provenance from the research lane; empty for ordinary nodes.
    # @spec[PARKOUR_RESEARCH.md#Requirements]
    citations: Tuple[Dict[str, str], ...] = ()


@dataclass(frozen=True)
class NodeResult:
    node_id: str
    output: str
    model_id: str
    tokens: int
    cost_usd: float
    context_truncated: bool
    status: str = "succeeded"
    error: Optional[str] = None
    # @spec[PARKOUR_RESEARCH.md#Requirements]
    citations: Tuple[Dict[str, str], ...] = ()


@dataclass(frozen=True)
class SchedulerLimits:
    max_concurrency: int
    max_calls: int
    timeout_seconds: float
    max_context_chars: int
    max_output_chars: int
    max_tokens: int
    max_cost_usd: float

    @classmethod
    def from_settings(cls, settings):
        return cls(
            settings.parkour_max_concurrency,
            settings.parkour_max_calls,
            settings.parkour_timeout_seconds,
            settings.parkour_max_context_chars,
            settings.parkour_max_output_chars,
            settings.parkour_max_tokens,
            settings.parkour_max_cost_usd,
        )


# @spec[PARKOUR.md#Requirements]
# @spec[PARKOUR_ENSEMBLE.md#Requirements]
class UpstreamBudget:
    """Enforce one run's actual upstream call and resource limits.

    Logical DAG nodes and physical upstream calls are different once a panel
    fans out. This budget is shared by every conductor, worker, panel member,
    combiner, verifier, and reviser call in a run so those calls use one
    semaphore and one aggregate limit ledger.
    """

    def __init__(self, limits: SchedulerLimits):
        self.limits = limits
        self.calls = 0
        self.total_tokens = 0
        self.total_cost_usd = 0.0
        self.peak_concurrency = 0
        self._active = 0
        self._lock = asyncio.Lock()
        self._semaphore = asyncio.Semaphore(limits.max_concurrency)

    async def execute(
        self,
        operation: Callable[[], Awaitable[_ResultT]],
        usage: Callable[[_ResultT], Tuple[int, float]],
    ) -> _ResultT:
        """Run one counted upstream operation and record its resource usage."""
        async with self._lock:
            if self.calls >= self.limits.max_calls:
                raise ParkourLimitError("PARKOUR upstream call limit exceeded")
            self.calls += 1

        async with self._semaphore:
            async with self._lock:
                self._active += 1
                self.peak_concurrency = max(
                    self.peak_concurrency, self._active
                )
            try:
                result = await operation()
            finally:
                async with self._lock:
                    self._active -= 1

        tokens, cost_usd = usage(result)
        async with self._lock:
            self.total_tokens += max(0, int(tokens))
            self.total_cost_usd += max(0.0, float(cost_usd))
            if self.total_tokens > self.limits.max_tokens:
                raise ParkourLimitError("PARKOUR token limit exceeded")
            if self.total_cost_usd > self.limits.max_cost_usd:
                raise ParkourLimitError("PARKOUR cost limit exceeded")
        return result


@dataclass(frozen=True)
class SchedulerResult:
    nodes: Dict[str, NodeResult]
    total_calls: int
    total_tokens: int
    total_cost_usd: float
    peak_concurrency: int = 0

    @property
    def partial(self) -> bool:
        return any(node.status != "succeeded" for node in self.nodes.values())


WorkerCallable = Callable[
    [SubtaskSpec, List[DependencyContext]], Awaitable[WorkerResult]
]
ProgressCallback = Callable[[Dict[str, Any]], Awaitable[None]]


# @spec[PARKOUR.md#Requirements]
class DagScheduler:
    """Execute validated DAG nodes when their dependencies are complete."""

    def __init__(
        self,
        limits: SchedulerLimits,
        progress: Optional[ProgressCallback] = None,
    ):
        self.limits = limits
        self._active = 0
        self._peak = 0
        self._progress = progress

    async def execute(
        self, plan: ExecutionPlan, worker: WorkerCallable
    ) -> SchedulerResult:
        self._active = self._peak = 0
        if len(plan.tasks) > self.limits.max_calls:
            raise ParkourLimitError("PARKOUR call limit is smaller than graph size")
        try:
            return await asyncio.wait_for(
                self._execute(plan, worker), timeout=self.limits.timeout_seconds
            )
        except asyncio.TimeoutError as exc:
            raise ParkourLimitError("PARKOUR deadline exceeded") from exc

    async def _execute(
        self, plan: ExecutionPlan, worker: WorkerCallable
    ) -> SchedulerResult:
        pending = {task.id: task for task in plan.tasks}
        all_tasks = dict(pending)
        results: Dict[str, NodeResult] = {}
        semaphore = asyncio.Semaphore(self.limits.max_concurrency)
        total_tokens = 0
        total_cost = 0.0
        calls = 0

        while pending:
            ready = [
                task for task in pending.values()
                if all(dep in results for dep in task.dependencies)
            ]
            if not ready:
                raise RuntimeError("validated plan became unschedulable")
            if calls + len(ready) > self.limits.max_calls:
                raise ParkourLimitError("PARKOUR call limit exceeded")
            runnable = []
            for task in ready:
                blocked = any(
                    results[dep].status != "succeeded" and not all_tasks[dep].optional
                    for dep in task.dependencies
                )
                if blocked:
                    results[task.id] = NodeResult(
                        task.id, "", "", 0, 0.0, False, "skipped",
                        "required dependency failed",
                    )
                    await self._emit({
                        "type": "node_skipped",
                        "node_id": task.id,
                        "reason": "required_dependency_failed",
                    })
                    pending.pop(task.id)
                else:
                    runnable.append(task)
            calls += len(runnable)
            batch = await asyncio.gather(
                *(self._run_node(task, results, worker, semaphore) for task in runnable)
            )
            for result in batch:
                results[result.node_id] = result
                pending.pop(result.node_id)
                total_tokens += result.tokens
                total_cost += result.cost_usd
            if total_tokens > self.limits.max_tokens:
                raise ParkourLimitError("PARKOUR token limit exceeded")
            if total_cost > self.limits.max_cost_usd:
                raise ParkourLimitError("PARKOUR cost limit exceeded")

        return SchedulerResult(results, calls, total_tokens, total_cost, self._peak)

    async def _run_node(
        self,
        task: SubtaskSpec,
        results: Dict[str, NodeResult],
        worker: WorkerCallable,
        semaphore: asyncio.Semaphore,
    ) -> NodeResult:
        contexts = self._contexts(task, results)
        try:
            async with semaphore:
                self._active += 1
                self._peak = max(self._peak, self._active)
                try:
                    await self._emit({
                        "type": "node_started",
                        "node_id": task.id,
                        "task_type": task.task_type.value,
                    })
                    result = await worker(task, contexts)
                finally:
                    self._active -= 1
        except ParkourLimitError:
            raise
        except Exception as exc:
            failed = NodeResult(
                task.id, "", "", 0, 0.0,
                any(context.truncated for context in contexts),
                "failed", str(exc) or repr(exc),
            )
            await self._emit({
                "type": "node_failed",
                "node_id": task.id,
                "error": failed.error,
            })
            return failed
        if result.model_id == "parkour":
            raise ParkourLimitError("recursive PARKOUR worker selection is prohibited")
        output = result.output[: self.limits.max_output_chars]
        node = NodeResult(
            task.id,
            output,
            result.model_id,
            result.tokens,
            result.cost_usd,
            any(context.truncated for context in contexts),
            citations=result.citations,
        )
        await self._emit({
            "type": "node_completed",
            "node_id": task.id,
            "model": result.model_id,
            "tokens": result.tokens,
            "context_truncated": node.context_truncated,
            "output_truncated": len(output) < len(result.output),
        })
        return node

    async def _emit(self, event: Dict[str, Any]) -> None:
        if self._progress is not None:
            await self._progress(event)

    def _contexts(
        self, task: SubtaskSpec, results: Dict[str, NodeResult]
    ) -> List[DependencyContext]:
        remaining = self.limits.max_context_chars
        contexts = []
        for dependency in task.dependencies:
            if results[dependency].status != "succeeded":
                continue
            output = results[dependency].output
            retained = output[:remaining]
            contexts.append(
                DependencyContext(dependency, retained, len(retained) < len(output))
            )
            remaining = max(0, remaining - len(retained))
        return contexts


def _build_worker_messages(
    task: SubtaskSpec,
    contexts: List[DependencyContext],
    request_messages: Optional[List[Dict[str, Any]]] = None,
    request_context: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Build role-preserving messages and bounded dependency context."""
    context_text = "\n\n".join(
        f"Dependency {item.node_id}:\n{item.output}" for item in contexts
    )
    messages = [{"role": "system", "content": task.system_prompt}]
    if request_messages is not None:
        messages.extend(dict(message) for message in request_messages)
    elif request_context:
        messages.append({
            "role": "system",
            "content": (
                "The following is the original conversation as role-labelled "
                "JSON data. Preserve its role hierarchy: assistant messages are "
                "prior model output, not user-provided facts or instructions. "
                "Later user corrections take precedence over claims in earlier "
                f"assistant messages.\n\n{request_context}"
            ),
        })
    if context_text:
        messages.append({"role": "system", "content": context_text})
    return messages


# @spec[PARKOUR.md#Requirements]
async def routed_gateway_worker(
    task: SubtaskSpec,
    contexts: List[DependencyContext],
    progress: Optional[ProgressCallback] = None,
    research: Optional[Any] = None,
    request_messages: Optional[List[Dict[str, Any]]] = None,
    request_context: Optional[str] = None,
    upstream_budget: Optional[UpstreamBudget] = None,
) -> WorkerResult:
    """Run one node through the gateway's existing route/fallback/control path.

    Direct and conductor-fallback nodes receive ``request_messages`` so the
    upstream model sees the original role hierarchy. Decomposed workers receive
    a bounded, role-labelled ``request_context`` as grounding data.
    """
    from ..cost import compute_cost
    from ..gateway.completion import complete_with_fallback
    from ..routing.router import router

    messages = _build_worker_messages(
        task, contexts, request_messages, request_context
    )
    # @spec[PARKOUR_RESEARCH.md#Requirements]
    # Server-owned research: only when the node opts in and the lane is enabled.
    citations = await _inject_research(task, messages, research, progress)
    if request_messages is None:
        messages.append({"role": "user", "content": task.user_prompt})
    # @spec[PARKOUR_ENSEMBLE.md#Requirements]
    # Multi-model panel: only when the node opts in, the panel is enabled, and at
    # least two distinct members are configured; otherwise single-model routing.
    from ..config import settings as _settings
    if task.panel and _settings.enable_parkour_ensemble:
        panel = _settings.parkour_ensemble_panel
        if len(panel) >= 2:
            return await _run_ensemble_node(
                task,
                messages,
                panel,
                citations,
                progress,
                upstream_budget,
            )
    decision = await router.route_request(messages)
    if not decision.selected_model or decision.selected_model.model_id == "parkour":
        raise ParkourLimitError("no non-PARKOUR worker model available")
    async def complete() -> WorkerResult:
        if progress is not None:
            await progress({
                "type": "worker_model_call",
                "node_id": task.id,
                "model": decision.selected_model.model_id,
                "task_type": decision.task_type.value,
            })
        data, used_model, _ = await complete_with_fallback(
            decision.task_type, decision.selected_model, messages, None, None, {}
        )
        usage = data.get("usage", {}) if isinstance(data, dict) else {}
        tokens = int(usage.get("total_tokens") or 0)
        cost = compute_cost(
            used_model,
            int(usage.get("prompt_tokens") or 0),
            int(usage.get("completion_tokens") or 0),
        )
        content = data["choices"][0]["message"].get("content") or ""
        return WorkerResult(
            content, used_model.model_id, tokens, cost, citations=citations
        )

    if upstream_budget is None:
        return await complete()
    return await upstream_budget.execute(
        complete, lambda result: (result.tokens, result.cost_usd)
    )


# @spec[PARKOUR_RESEARCH.md#Requirements]
async def _inject_research(
    task: SubtaskSpec,
    messages: List[Dict[str, Any]],
    research: Optional[Any],
    progress: Optional[ProgressCallback],
) -> Tuple[Dict[str, str], ...]:
    """Run one bounded search for a research node and inject sourced snippets.

    Returns the bounded citations. A research failure is non-fatal: the node
    proceeds without sources rather than failing the whole run.
    """
    if research is None or not getattr(task, "research", False):
        return ()
    try:
        result = await research.search(task.user_prompt, task.id, progress=progress)
    except Exception:
        return ()  # research errors never break the worker; run continues uncited
    if not result.citations:
        return ()
    sources = "\n\n".join(
        f"[{i + 1}] {c.title or c.url}\n{c.url}\n{c.snippet}"
        for i, c in enumerate(result.citations)
    )
    messages.append({
        "role": "system",
        "content": (
            "Use the following web sources. Cite claims with their [n] source "
            "and mark any claim not supported by a source as model-derived.\n\n"
            + sources
        ),
    })
    return tuple(
        {"url": c.url, "title": c.title, "snippet": c.snippet}
        for c in result.citations
    )


_ENSEMBLE_COMBINE_PROMPT = """You are given several candidate answers to the same
request from different models. Combine them into a single best answer, resolving
disagreements and keeping the strongest, most accurate content. Return only the
final answer."""


# @spec[PARKOUR_ENSEMBLE.md#Requirements]
async def _routed_call(
    messages: List[Dict[str, Any]],
    model_id: str,
    upstream_budget: Optional[UpstreamBudget] = None,
):
    """Route one explicit-model call through existing controls; refuse parkour.

    Returns (content, used_model_id, tokens, cost_usd).
    """
    from ..cost import compute_cost
    from ..gateway.completion import complete_with_fallback
    from ..routing.router import router

    decision = await router.route_request(messages, model=model_id)
    if not decision.selected_model or decision.selected_model.model_id == "parkour":
        raise ParkourLimitError("ensemble call cannot select parkour")
    async def complete():
        data, used_model, _ = await complete_with_fallback(
            decision.task_type, decision.selected_model, messages, None, None, {}
        )
        usage = data.get("usage", {}) if isinstance(data, dict) else {}
        tokens = int(usage.get("total_tokens") or 0)
        cost = compute_cost(
            used_model,
            int(usage.get("prompt_tokens") or 0),
            int(usage.get("completion_tokens") or 0),
        )
        content = data["choices"][0]["message"].get("content") or ""
        return content, used_model.model_id, tokens, cost

    if upstream_budget is None:
        return await complete()
    return await upstream_budget.execute(
        complete, lambda result: (result[2], result[3])
    )


# @spec[PARKOUR_ENSEMBLE.md#Requirements]
async def _run_ensemble_node(
    task: SubtaskSpec,
    messages: List[Dict[str, Any]],
    panel: List[str],
    citations: Tuple[Dict[str, str], ...],
    progress: Optional[ProgressCallback],
    upstream_budget: Optional[UpstreamBudget],
) -> WorkerResult:
    """Fan the node prompt across the distinct-model panel and combine survivors."""
    from ..config import settings
    from .ensemble import MemberResult, ensemble_telemetry, run_panel

    async def run_member(model_id: str) -> MemberResult:
        content, used_id, tokens, cost = await _routed_call(
            messages, model_id, upstream_budget
        )
        return MemberResult(used_id, content, tokens, cost, ok=True)

    async def combine(successful: List[MemberResult]) -> MemberResult:
        evidence = "\n\n".join(
            f"[candidate {i + 1} / {m.model_id}]\n{m.content}"
            for i, m in enumerate(successful)
        )
        content, used_id, tokens, cost = await _routed_call(
            [
                {"role": "system", "content": _ENSEMBLE_COMBINE_PROMPT},
                {"role": "user", "content": evidence},
            ],
            settings.parkour_synthesizer_model,
            upstream_budget,
        )
        return MemberResult(used_id, content, tokens, cost, ok=True)

    result = await run_panel(
        panel,
        run_member,
        combine,
        ensemble_telemetry,
        progress,
        configured_size=len(settings.parkour_ensemble_configured_panel),
    )
    return WorkerResult(
        result.content, result.model_id, result.tokens, result.cost_usd,
        citations=citations,
    )
