# Data Quality Report

_Synthetic SocialSphere dataset - generated automatically by `validate_dataset.py`._

**Result:** 30/30 checks passed.

## Dataset sizes

| Table | Rows |
|---|---|
| users | 1,000 |
| follows | 5,549 |
| interactions | 10,665 |
| posts | 8,804 |
| campaigns | 6 |
| ground_truth_groups | 47 |

## Checks

| Check | Status | Detail |
|---|---|---|
| Unique user IDs | PASS | 1,000 users, 0 duplicates |
| Unique usernames | PASS | 0 duplicates |
| Follow endpoints exist in users | PASS | 0 invalid endpoints |
| No self-follows | PASS | 0 self-follows |
| No duplicate follow edges | PASS | 0 duplicates |
| Interaction endpoints exist in users | PASS | 0 invalid endpoints |
| Unique interaction IDs | PASS | 0 duplicates |
| Valid interaction types | PASS | 0 invalid values |
| Unique post IDs | PASS | 0 duplicates |
| Interaction posts exist | PASS | 0 orphan post references |
| Interaction target == post creator | PASS | 0 mismatches |
| Post creators exist | PASS | 0 invalid creators |
| Timestamps parse (no NaT) | PASS | OK |
| Interactions inside 90-day window | PASS | 0 outside |
| No interaction before account creation | PASS | 0 violations |
| No follow before either account exists | PASS | 0 violations |
| No post before creator exists | PASS | 0 violations |
| No interaction before the post exists | PASS | 0 violations |
| Interaction campaign references valid | PASS | unknown: [] |
| Unique campaign IDs | PASS | OK |
| Ground-truth users exist | PASS | 0 unknown users |
| Ground-truth campaigns exist | PASS | OK |
| Ground-truth group members are labelled suspicious | PASS | 0 members labelled normal |
| Ground-truth users appear once | PASS | OK |
| Campaign participants belong to the matching ground-truth group | PASS | OK |
| Label consistent with account_type | PASS | OK |
| No unexpected missing values | PASS | none |
| Counts non-negative | PASS | OK |
| Profile completeness within [0,1] | PASS | OK |
| Suspicious-account prevalence plausible (1-20%) | PASS | 6.0% |

## Class balance (synthetic ground truth)

| account_type   |   accounts |
|:---------------|-----------:|
| normal         |        940 |
| coordinated    |         20 |
| fake           |         15 |
| bot            |         13 |
| spam           |         12 |
