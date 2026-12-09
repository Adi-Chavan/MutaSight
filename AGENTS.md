# MutaSight agent instructions

- Before changing the pipeline, models, or evaluation, read [CONTEXT.md](CONTEXT.md) and the relevant [decisions](docs/decisions.md). Use the [roadmap](docs/roadmap.md) to identify the active milestone and its acceptance criteria. Follow the [engineering conventions](README.md#engineering-conventions).
- Work one milestone at a time. Inspect adjacent code and existing dependencies before adding either an abstraction or a package. Prefer the simplest maintainable design that meets the requirements, including error handling and validation.
- For behavior changes, write or update a focused test first and confirm it catches the missing or incorrect behavior. Run the affected tests and the applicable real-data checks. Report commands, results, and gaps. Claim real-slide verification only after executing those checks on the actual fixtures.
- Follow the project's split, annotation, and provenance rules. Profile representative workloads before optimizing or adding native code.
- Resolve routine engineering choices autonomously. Raise significant changes to architecture, project scope, research validity, or the AWS budget with the maintainer before proceeding.
- Update the relevant source document when behavior, a decision, or milestone status changes. Keep the other documents linked to it.
