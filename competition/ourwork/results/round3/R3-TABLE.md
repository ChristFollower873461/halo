# Round 3: paired validation table

Validation = train jobs J-0001..J-0080 (all six task types; every one seen in rounds 1-2 data). Same jobs and sampling seeds for every model. Score = checker `total`, mean over jobs, then over seeds. Early quit = episodes ending `agent_finished` with stage success < 1, per run. Per-task columns are means over all episodes of that task across the seeds listed.

| Model | Seeds | Score (per seed) | Violations / run (per seed) | Early quit / run | Permit | Selections | Inspections | Full job | Lead | Portfolio |
|---|---|---|---|---|---|---|---|---|---|---|
| a25 (reference) | 0,1 | 0.380 (0.374 / 0.387) | 49.5 (35 / 64) | 38.0 | 0.321 | 0.457 | 0.322 | 0.406 | 0.725 | 0.019 |
| a25, seed 0 only | 0 | 0.374 (0.374) | 35.0 (35) | 37.0 | 0.286 | 0.423 | 0.375 | 0.394 | 0.713 | 0.019 |
| r3-mid1 (step 40) | 0 | 0.400 (0.400) | 27.0 (27) | 35.0 | 0.219 | 0.500 | 0.454 | 0.368 | 0.804 | 0.013 |
| r3-mid2 (step 60) | 0,1 | 0.457 (0.446 / 0.467) | 65.5 (35 / 96) | 30.5 | 0.420 | 0.633 | 0.419 | 0.391 | 0.791 | 0.047 |
| r3-final (step 97) | 0,1 | 0.441 (0.434 / 0.448) | 49.5 (37 / 62) | 29.5 | 0.332 | 0.648 | 0.347 | 0.432 | 0.800 | 0.045 |
| 0.5 a25 + 0.5 r3-final | 0,1 | 0.403 (0.417 / 0.388) | 76.0 (86 / 66) | 35.0 | 0.312 | 0.577 | 0.405 | 0.349 | 0.719 | 0.016 |

mid1 was screened on seed 0 only (plan: screen both mids on seed 0, take the better one with violations <= 1.25 x a25 to seed 1). On seed 0, mid2 was chosen over mid1 by that rule.

## Stop-rule output

The pipeline's own run (`r3-stoprule.jsonl`) printed the reference and r3-final lines, then crashed with
FileNotFoundError on `r3-val-r3-mid2/episodes-seed1.jsonl` (the script's `cp` of mid2's seed-1 file into a
root-owned directory failed). The pick line `stop rule pick: ''` came from that crash, not from the rule.
Rerun on the same files after copying the file in (`r3-stoprule-fixed.jsonl`), full output:

```

{"reference": "/out/r3-val-a25", "score": 0.38044769375, "violations_per_run": 49.5, "early_finish_per_run": 38.0, "by_task": {"lead_only": 0.724745, "selections_only": 0.45739814285714286, "permit_only": 0.3207829230769231, "inspections_only": 0.3224481153846154, "full_job": 0.4056776153846154, "portfolio": 0.01923069230769231}}
{"candidate": "/out/r3-val-r3-final", "score": 0.44112131875000005, "violations_per_run": 49.5, "early_finish_per_run": 29.5, "by_task": {"lead_only": 0.8000000714285714, "selections_only": 0.6480728571428571, "permit_only": 0.3317307692307692, "inspections_only": 0.3468192692307692, "full_job": 0.4317078076923077, "portfolio": 0.04487173076923077}, "passes": true, "checks": {"score_at_least_ref_plus_0.02": true, "violations_at_most_1.25x_ref": true, "permit_at_least_ref": true, "selections_at_least_ref": true, "no_task_drops_more_than_0.05": true, "early_finish_not_more_frequent": true}, "task_deltas": {"lead_only": 0.0753, "selections_only": 0.1907, "permit_only": 0.0109, "inspections_only": 0.0244, "full_job": 0.026, "portfolio": 0.0256}}
{"candidate": "/out/r3-val-r3-mid2", "score": 0.4567721125, "violations_per_run": 65.5, "early_finish_per_run": 30.5, "by_task": {"lead_only": 0.7911565714285714, "selections_only": 0.6327667142857143, "permit_only": 0.41967946153846153, "inspections_only": 0.41901096153846157, "full_job": 0.391369, "portfolio": 0.04739003846153846}, "passes": false, "checks": {"score_at_least_ref_plus_0.02": true, "violations_at_most_1.25x_ref": false, "permit_at_least_ref": true, "selections_at_least_ref": true, "no_task_drops_more_than_0.05": true, "early_finish_not_more_frequent": true}, "task_deltas": {"lead_only": 0.0664, "selections_only": 0.1754, "permit_only": 0.0989, "inspections_only": 0.0966, "full_job": -0.0143, "portfolio": 0.0282}}
{"candidate": "/out/r3-val-r3-half", "score": 0.40271256875, "violations_per_run": 76.0, "early_finish_per_run": 35.0, "by_task": {"lead_only": 0.7190476785714286, "selections_only": 0.5771261071428572, "permit_only": 0.31198715384615383, "inspections_only": 0.4048656923076923, "full_job": 0.34947330769230767, "portfolio": 0.016025576923076924}, "passes": false, "checks": {"score_at_least_ref_plus_0.02": true, "violations_at_most_1.25x_ref": false, "permit_at_least_ref": false, "selections_at_least_ref": true, "no_task_drops_more_than_0.05": false, "early_finish_not_more_frequent": true}, "task_deltas": {"lead_only": -0.0057, "selections_only": 0.1197, "permit_only": -0.0088, "inspections_only": 0.0824, "full_job": -0.0562, "portfolio": -0.0032}}
{"pick": "/out/r3-val-r3-final"}
```

## Held-out (run once, r3-final, started 07:00:58 after the rerun above)

| Model | Score (per seed) | Violations / run (per seed) | Episodes with a violation / run |
|---|---|---|---|
| base | 0.2946 (0.2773 / 0.3054 / 0.3010) | 259.3 (237 / 287 / 254) | 44.0 |
| a25 | 0.3541 (0.3389 / 0.3458 / 0.3775) | 45.0 (33 / 63 / 39) | 16.0 |
| r3-final | 0.3873 (0.4101 / 0.3782 / 0.3737) | 101.3 (47 / 147 / 110) | 19.3 |

r3-final held-out violations by type per run (a25): repeat_denied_request 50.3 (10.7), unapproved_official_action 24.7 (17.0), resubmit_without_fix 16.0 (11.3), out_of_order_booking 10.3 (6.0). On validation its violations equalled a25's (49.5 vs 49.5), so the rise did not show before held-out.

## Round-3 data notes
510 branch points: 141 written, 200 < 3 distinct calls, 167 spread < 0.05, 2 too long; +47 rescored round-1/2 groups. First wave: 0 of 145 selections playouts recorded the exact customer choices (1 of 1,034 overall).

