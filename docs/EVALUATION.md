# Evaluation plan

The screenshot supplied with the task lists these categories:
- Overall score
- Security
- Error handling
- Code completion
- Performance optimization

This project addresses them as follows:

- Security: API keys are read from environment variables; `.env` is ignored by Git; user-supplied files are handled through supported extensions.
- Error handling: unsupported formats, empty documents and invalid retrieval methods raise clear errors; folder ingestion reports per-file failures.
- Code completion: ingestion, six retrieval methods, persistence, CLI and UI are implemented.
- Performance: vectors are batched for document ingestion and dense retrieval uses NumPy matrix multiplication; top-K limits result output.
- Overall score: functionality is organized into focused modules and covered by offline tests.

These are implementation targets, not a guarantee of a particular evaluator score. The evaluation platform's exact scoring rubric is not visible in the supplied screenshot.
