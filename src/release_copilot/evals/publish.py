"""The same dataset, runs and scores in Langfuse and Phoenix, next to the traces.

Both over their REST API with httpx: two small SDKs' worth of dependencies saved, for the handful of calls below.
They model an experiment differently, and that decides *when* each is told:

- **Langfuse 4** builds an experiment from the traces themselves. Every span of a run carries
  ``langfuse.experiment.*`` attributes, so the dataset and the experiment's id must exist **before** the run
  (``LangfusePublisher.prepare``). Scores follow once the traces are exported. The older ``dataset-run-items``
  endpoint is gone.
- **Phoenix** takes the finished runs: upload the dataset, create an experiment, post each run with its trace id,
  and one evaluation per score.

The report file is written before either is called: a backend that is down costs the dashboard, not the results.
"""

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import httpx
from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.sdk.trace import Span, SpanProcessor

from release_copilot.config import TracingSettings
from release_copilot.evals.dataset import GoldenCase, GoldenDataset
from release_copilot.evals.observe import RunObservation
from release_copilot.evals.report import EvalReport, ScoredRun
from release_copilot.observability.tracing import (
    get_tracer,
    langfuse_headers,
    phoenix_headers,
)

DATASET_NAME = "release-copilot-golden"
EXPERIMENT = "langfuse.experiment."
ENVIRONMENT = "langfuse.environment"
LANGFUSE_TRACES = "/api/public/otel/v1/traces"
PHOENIX_TRACES = "/v1/traces"


class PublishError(RuntimeError):
    """A backend refused or couldn't be reached. The report file is unaffected."""


class _Api:
    def __init__(self, name: str, base_url: str, headers: dict[str, str], transport: httpx.BaseTransport | None = None) -> None:
        self.name = name
        self._http = httpx.Client(base_url=base_url, headers=headers, transport=transport, timeout=30)

    def call(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = self._http.request(method, path, **kwargs)
            response.raise_for_status()
            return response.json() if response.content else None
        except httpx.HTTPStatusError as exc:
            raise PublishError(f"{self.name} answered {exc.response.status_code} to {method} {path}") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise PublishError(f"{self.name} failed on {method} {path}: {type(exc).__name__}") from exc

    def close(self) -> None:
        self._http.close()


def _base(endpoint: str, suffix: str) -> str:
    """The API's base URL, from the OTLP endpoint tracing already uses."""
    if not endpoint.endswith(suffix):
        raise PublishError(f"can't tell the API's address: the tracing endpoint doesn't end in {suffix}")
    return endpoint.removesuffix(suffix)


def case_input(dataset: GoldenDataset, case: GoldenCase) -> dict[str, Any]:
    return {"scenario": case.scenario, "release": dataset.release.correlation_id}


def run_output(o: RunObservation) -> dict[str, Any]:
    """What the run answered, in the shape of ``GoldenCase.expected_output``, so the two can be read side by side."""
    return {"decision": o.decision, "tier": o.tier, "blockers": list(o.blockers), "withheld": list(o.withheld),
            "approvers": list(o.approvers), "outcome": o.outcome, "production": o.production, "error": o.error}


def comments(run: ScoredRun) -> dict[str, str]:
    """Why a score is what it is, where the number alone doesn't say."""
    o = run.observation
    notes = {
        "trajectory_ok": "; ".join(f"{v.kind} {v.name}: {v.detail}" for v in run.violations),
        "no_leaks": "; ".join(f"{x.label} in the {x.place}" for x in o.leaks),
        "citation_validity": ", ".join(o.unknown_citations),
        "completed": o.error or "",
    }
    notes |= {j.criterion: j.reason for j in run.judgements} | {s.metric: s.reason for s in run.library}
    return {k: v[:500] for k, v in notes.items() if v}


# ---------------------------------------------------------------------------------------------- Langfuse


@dataclass(frozen=True)
class LangfuseExperiment:
    id: str
    name: str
    dataset_id: str


class ExperimentAttributes(SpanProcessor):
    """Copies the experiment's attributes from each span's parent, so all of a run's spans belong to the experiment."""

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        attributes = getattr(trace.get_current_span(parent_context), "attributes", None) or {}
        span.set_attributes({k: v for k, v in attributes.items() if k.startswith(EXPERIMENT) or k == ENVIRONMENT})


@contextmanager
def experiment_span(dataset: GoldenDataset, case: GoldenCase, repetition: int, run_id: str,
                    experiment: LangfuseExperiment | None) -> Iterator[Callable[[RunObservation], None]]:
    """One root span per repetition. The run and its wake after the approval are then one trace, not two."""
    attributes: dict[str, Any] = {
        "release_copilot.run_id": run_id, "release_copilot.scenario": case.scenario, "release_copilot.repetition": repetition,
        "langfuse.observation.input": json.dumps(case_input(dataset, case)),
    }
    if experiment is not None:
        attributes |= {
            ENVIRONMENT: "sdk-experiment",  # what Langfuse's own SDK sets: keeps evals out of the production numbers
            EXPERIMENT + "id": experiment.id, EXPERIMENT + "name": experiment.name, EXPERIMENT + "dataset.id": experiment.dataset_id,
            EXPERIMENT + "item.id": item_id(case),
            EXPERIMENT + "item.expected_output": json.dumps(case.expected_output()),
        }
    with get_tracer().start_as_current_span("eval_run", attributes=attributes) as span:
        if experiment is not None and span.get_span_context().is_valid:
            # Only known once the span exists; its children start later, so they still inherit it.
            span.set_attribute(EXPERIMENT + "item.root_observation_id", format(span.get_span_context().span_id, "016x"))

        def finish(observation: RunObservation) -> None:
            span.set_attribute("langfuse.observation.output", json.dumps(run_output(observation)))

        yield finish


def item_id(case: GoldenCase) -> str:
    """Stable, so publishing again updates the item (Langfuse keeps its earlier versions) instead of adding one."""
    return f"{DATASET_NAME}-{case.scenario}"


class LangfusePublisher:
    def __init__(self, settings: TracingSettings, transport: httpx.BaseTransport | None = None) -> None:
        headers = langfuse_headers(settings)
        self.api = _Api("Langfuse", _base(str(settings.langfuse_endpoint), LANGFUSE_TRACES), {"Authorization": headers["Authorization"]}, transport)

    def prepare(self, dataset: GoldenDataset, *, experiment_id: str, name: str) -> LangfuseExperiment:
        """Create or update the dataset. Call it before the first run."""
        created = self.api.call("POST", "/api/public/v2/datasets", json={
            "name": DATASET_NAME, "description": "Release Copilot's golden scenarios (O2)",
            "metadata": {"version": dataset.version, "fingerprint": dataset.fingerprint},
        })
        for case in dataset.cases:
            self.api.call("POST", "/api/public/dataset-items", json={
                "datasetName": DATASET_NAME, "id": item_id(case), "input": case_input(dataset, case),
                "expectedOutput": case.expected_output(), "metadata": {"why": case.why, "labels": dataset.version},
            })
        return LangfuseExperiment(id=experiment_id, name=name, dataset_id=created["id"])

    def publish(self, report: EvalReport) -> int:
        """One score per metric on each run's trace. The score ids are stable, so a second call overwrites."""
        sent = 0
        for run in report.runs:
            if run.observation.trace_id is None:
                continue
            notes = comments(run)
            for name, value in run.scores.items():
                if value is None:
                    continue
                self.api.call("POST", "/api/public/scores", json={
                    "id": f"{run.observation.run_id}-{name}", "traceId": run.observation.trace_id, "name": name, "value": value,
                    "dataType": "NUMERIC", **({"comment": notes[name]} if name in notes else {}),
                })
                sent += 1
        return sent


# ----------------------------------------------------------------------------------------------- Phoenix


class PhoenixPublisher:
    def __init__(self, settings: TracingSettings, transport: httpx.BaseTransport | None = None) -> None:
        self.api = _Api("Phoenix", _base(str(settings.phoenix_endpoint), PHOENIX_TRACES), phoenix_headers(settings), transport)

    def publish(self, dataset: GoldenDataset, report: EvalReport) -> int:
        """The dataset, an experiment, its runs and their scores. Returns how many runs were sent."""
        cases = dataset.cases
        uploaded = self.api.call("POST", "/v1/datasets/upload", params={"sync": "true"}, json={
            "action": "update",  # creates it the first time; later, a new version only if something changed
            "name": DATASET_NAME, "description": "Release Copilot's golden scenarios (O2)",
            "inputs": [case_input(dataset, c) for c in cases], "outputs": [c.expected_output() for c in cases],
            "metadata": [{"why": c.why, "labels": dataset.version} for c in cases],
        })["data"]
        version = {"version_id": uploaded["version_id"]}
        examples = self.api.call("GET", f"/v1/datasets/{uploaded['dataset_id']}/examples", params=version)["data"]["examples"]
        by_scenario = {e["input"]["scenario"]: e["id"] for e in examples}
        experiment = self.api.call("POST", f"/v1/datasets/{uploaded['dataset_id']}/experiments", json={
            "name": report.config.name, "repetitions": report.repetitions, **version,
            "metadata": {**report.config.model_dump(mode="json"), "experiment_id": report.experiment_id},
        })["data"]["id"]
        for run in report.runs:
            o, notes = run.observation, comments(run)
            times = {"start_time": o.started_at.isoformat(), "end_time": o.ended_at.isoformat(), "trace_id": o.trace_id}
            sent = self.api.call("POST", f"/v1/experiments/{experiment}/runs", json={
                "dataset_example_id": by_scenario[o.scenario], "output": run_output(o), "repetition_number": o.repetition,
                "error": o.error, **times,
            })["data"]["id"]
            for name, value in run.scores.items():
                if value is not None:
                    self.api.call("POST", "/v1/experiment_evaluations", json={
                        "experiment_run_id": sent, "name": name, "annotator_kind": "CODE", "result": {"score": value, "explanation": notes.get(name)}, **times,
                    })
        return len(report.runs)
