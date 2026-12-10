# MutaSight Agent Instructions

## Project Context

- Before changing the pipeline, models or evaluation, read [CONTEXT.md](CONTEXT.md) and the relevant [decisions](docs/decisions.md).
- Use the [roadmap](docs/roadmap.md) to identify the active milestone and its acceptance criteria.
- Follow the [engineering conventions](README.md#engineering-conventions).
- Preserve locked requirements. Do not treat provisional choices or experimental hypotheses as finalized decisions.

## Engineering Discipline

- Work one milestone at a time. Avoid unrelated changes and unnecessary scope expansion.
- Inspect existing code, adjacent components and dependencies before introducing abstractions or packages.
- Prefer simple, modular, maintainable implementations with appropriate validation and error handling.
- Address root causes rather than symptoms. Avoid temporary workarounds, unnecessary abstractions and duplicated logic.
- Resolve routine engineering decisions autonomously. Escalate significant changes affecting architecture, project scope, research validity or the AWS budget.
- Profile representative workloads before optimizing or introducing C++ or native code.

## Testing and Scientific Integrity

- For behavior changes, write or update a focused test first and confirm it catches the missing or incorrect behavior.
- Run affected tests and applicable real-data checks. Never claim verification without execution evidence.
- Follow dataset splitting, annotation, calibration and provenance requirements.
- Prevent data leakage and preserve reproducibility.
- Never fabricate metrics, benchmarks or experimental results.
- Claim real-slide verification only after executing checks on actual fixtures.

## Git Discipline

- Inspect `git status` and relevant diffs before making changes.
- Preserve existing user changes and unrelated work.
- Keep changes focused and logically grouped.
- Stage explicit paths only. Never use `git add -A`, `git add .` or `git commit -a`.
- Never commit datasets, model weights, generated artifacts, credentials or environment files.
- Use descriptive Conventional Commit messages when committing.
- Never reset, discard, stash, rebase or force-push existing work without explicit permission.
- **Do not commit autonomously. Ask the maintainer before creating a commit.**
- Never push changes or create, switch or delete branches without authorization.

## Documentation

- Update the relevant source document whenever behavior, decisions or milestone status changes.
- Cross-reference existing documentation instead of duplicating information.
- Do not create unnecessary Markdown files, implementation reports or speculative specifications.
- Keep documentation consistent with actual implementation.

## Execution and Communication

- Continue autonomously through implementation, testing, debugging and relevant documentation updates.
- Do not interrupt progress for routine technical choices.
- Do not introduce unnecessary dependencies, infrastructure or AWS expenditure.
- At completion, report changes, executed commands, test results, known limitations and remaining work directly in the terminal.
- Stop at the assigned milestone boundary. Do not start unrelated milestones without direction.