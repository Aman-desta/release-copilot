"""Offline evaluation (O2): a golden dataset, deterministic metrics, and a harness that runs the whole copilot.

    dataset.py + golden.yaml   what a correct run of each scenario looks like (written by a person)
    runner.py                  runs a scenario end to end against the mocks, as the approver too
    observe.py                 what the run did, as plain data: everything the metrics need, saved with the report
    trajectory.py, metrics.py  observation + golden case -> scores (pure: a saved run can be scored again for free)
    document.py                the document and its evidence, as the judge reads them (O3)
    rubrics.py, judge.py       three criteria, one model call each, and code that checks the answer (O3)
    calibration.py + 3 yaml    the judge against a person, known errors and bias; agreement.py has the statistics (O3)
    deepeval_metrics.py        the same questions asked with DeepEval (optional)
    report.py, compare.py      N runs -> a report; two reports -> which differences are real
    publish.py                 the same dataset, runs and scores in Phoenix and Langfuse

It drives the mocks' control plane (``/_admin``) over HTTP. That is for evals and tests only: no agent has it as a
tool, and nothing outside this package calls it.
"""
