# Evidence required for a comparative claim

The earlier document listed percentage improvements in code quality and error detection. The repository supplied no reproducible evaluation tying those figures to a dataset, independent reference answers and a matched baseline. Treat them as unverified. They have been removed from the results.

## What the software measures

The circuit tests compare complex state reconstruction, reduced two-qubit concurrence and known analytical examples in a simulator. The transformer tests compare gradients, isolation, next-token scores and replay behavior. The code generator can optionally adjust sampling using a supplied field. Its effect on correctness or speed is unknown.

## Comparative experiment

1. Before inference, record the model revision, independent task split, primary outcome, tolerated regressions, stopping criterion and method for uncertainty estimates.
2. Use the same prompts, information, candidate count, tool permissions and resource limits across the base model, enabled intervention, shuffled intervention and a matched classical alternative. Blind the evaluator.
3. Score whole solutions using independent held-out tests in isolation. Count failed or missing generations. Report results by task family with paired intervals and retain negative results.
4. Include setup, state construction and delivery, inference, corrections, memory and wall time. Separate existing-cache reuse from cold creation.
5. Replicate on fresh tasks. Identify a physical mechanism and evaluate against matched classical methods before making a quantum advantage claim.

A changed output, a larger diagnostic, a passing regression suite or a simulator run alone cannot establish that claim.
