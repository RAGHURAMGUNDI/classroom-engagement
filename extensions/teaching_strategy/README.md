# Teaching strategy response analytics — isolated research extension

Compare class-level posture percentages immediately before and after independently annotated teaching transitions. This is descriptive, not causal. No student-level data, media, network access, or database writes.

## Run
From repository root:
```sh
python -m unittest discover -s extensions/teaching_strategy -v
python extensions/teaching_strategy/analyse.py --aggregates approved.csv --annotations phases.csv --approved-export
```

One session per input. Aggregate CSV requires minute (zero-based), insufficient (0/1), head_up_pct and head_up_pct_valid_lower_bound (or equivalent columns for the selected metric). The lower bound must be independently certified as a conservative count of distinct valid contributors, not visible people or frame counts. Existing exports without this field intentionally produce no results. Do not fabricate it. Annotations CSV requires minute,phase; allowed phases: board, presentation, questioning, discussion, independent_work. Obtain independent observer annotations and instructor permission.

For each transition, compare mean of three complete consecutive minutes on each side, requiring stable annotated phases, valid group size >=5 in every minute, and no overlapping accepted windows. Report mean and median difference in percentage points only for transition types with at least five accepted events. No event timestamps are returned. This does not guarantee anonymity against repeated queries; use only approved exports and review output before sharing. No inferential intervals yet: repeated events within a lecture are dependent; future work should use session-clustered inference with multiple independent lectures. No real-world validation or dashboard integration yet.

This extension intentionally does not modify the existing pipeline, dashboard, dependencies or CI. Claude should review it independently and integrate only after indicator-level disclosure fixes and team approval.
