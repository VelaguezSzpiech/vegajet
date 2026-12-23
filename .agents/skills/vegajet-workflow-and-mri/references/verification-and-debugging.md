# Verification and debugging

Trace a bug, flaky test, build failure or regression to its root cause before proposing a fix, especially under time pressure or after a failed patch.

## Systematic debugging

1. **Investigate.** Reproduce the failure. Save the command, inputs, first error and expected result. Check recent changes. Trace a bad value back across component boundaries until you find where it first diverges.
2. **Compare.** Read the working reference end to end. List differences in inputs, dependencies, state and ordering. Check assumptions rather than trusting a familiar symptom.
3. **Test one hypothesis.** State the suspected cause and the observation that would disprove it. Change one variable. If the prediction fails, undo the experiment and revisit the evidence instead of stacking fixes.
4. **Fix and verify.** Capture the failure in a regression test, fix the cause, then rerun the reproducer and related tests. If the fix fails, return to investigation. Follow any tighter retry limit in your brief.

If an npm test leaves a file behind, run `"$VJ_REPO/.agents/skills/vegajet-workflow-and-mri/scripts/find-polluter.sh" pollution.marker 'src/**/*.test.ts'` in a clean, disposable project checkout. The helper runs one test file at a time and stops when the marker appears.

The [pressure scenarios](pressure-scenarios/) are practice cases, not instructions for the current task.

## Verification before completion

Use fresh evidence from the current turn before claiming completion.

### Gate
1. Name the command that proves the claim.
2. Run the full command fresh.
3. Read the full output and exit code.
4. Compare the output to the claim; report the actual state if it does not match.
5. State the claim with the evidence.

### Claim to Evidence
| Claim | Fresh evidence |
|---|---|
| Tests pass | Test output shows 0 failures |
| Lint clean | Linter output shows 0 errors |
| Build passes | Build command exits 0 |
| Bug fixed | Original symptom test passes |
| Regression test works | Fails with fix reverted, passes when restored |
| Agent finished | VCS diff inspected and relevant checks rerun |
| Requirements met | Checklist verified item by item |

- State only what the fresh output proves; report gaps and unknowns explicitly.
- Apply before commits, PRs, handoffs, completion claims, or moving to the next task.
