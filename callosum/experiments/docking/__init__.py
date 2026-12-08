"""`Docking-v0`: the analytic two-agent docking task of the second research line.

The task (`PLAN.md` "B. Docking-v0") is a pure-torch batched environment
(`callosum.experiments.docking.env.DockingBatchGPU`) with no MuJoCo/Warp dependency: two point
ships around a round station, each with its own randomly assigned berth that the partner does
not observe. The pure rules live in `callosum.experiments.docking.logic`, the parameters in
`callosum.experiments.docking.config`, the held-out evaluator in
`callosum.experiments.docking.eval`.

This package deliberately imports nothing at module level: the env needs torch (absent from the
CI/dev install) and is imported explicitly by the trainer's `--task docking` branch and by the
evaluator, so the pure logic/config modules stay importable everywhere.
"""
