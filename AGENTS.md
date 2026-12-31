# Agent Rules

## OpenSpec first

For every code, config, documentation, benchmark, or experiment change:

1. Update the relevant OpenSpec artifacts first.
2. Record requirement, design, and task changes before editing implementation files.
3. Apply implementation only after OpenSpec reflects the intended behavior.
4. Do not silently change behavior, defaults, metrics, datasets, model paths, or experiment protocol.
5. If a requested change conflicts with existing OpenSpec requirements, update OpenSpec and explain the conflict before implementation.

Planning-only requests stop after OpenSpec updates. Implementation starts only when the user explicitly asks to apply the change.
