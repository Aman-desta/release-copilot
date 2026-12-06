"""G1: untrusted tool content. Personal data is redacted and prompt injections are withheld before any model,
store or output sees the text.

- ``model``: the ``UntrustedText`` field marker, findings, the result of one check, and withheld records.
- ``pii``: PII detectors (regexes with a Luhn check; Presidio when installed) and ``redact_spans``.
- ``injection``: the heuristic signals and the small-model classifier.
- ``spotlight``: the delimiters that mark untrusted text as data in a prompt.
- ``sanitizer``: the pipeline (``Sanitizer.check``) and the walk over domain objects (``Sanitizer.sanitize``).
"""
