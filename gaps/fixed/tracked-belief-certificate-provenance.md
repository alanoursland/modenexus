# Nested belief edits leave stale tracker certificate provenance

MN-03 in the ModeNexus 0.2.0 review, confirmed through the planner on the
Windows checkout with Python 3.9 on 2026-11-26. The archived nested-edit
regression also reproduced with Anaconda Python 3.11.7.

## Evidence

Before the fix, `TrackedBelief` invalidated exactness and
retained-mass metadata on list mutation. The dictionaries inside the list
remain mutable and can be edited without triggering invalidation.

In a two-action planner, an exact tracker belief assigned 0.75 to `left`
and 0.25 to `right`. Choosing the correct side reached the goal. Changing
the first row's state from `left` to `right` changed the selected action from
`left` to `right` and expected utility from 0.75 to 1.0. Both results had
`certificate_scope == "exact-tracker-belief"` and
`root_action_certified == True`. The second calculation used the edited
distribution while retaining the original tracker provenance.

## Why it matters

Consumers can attribute a policy certificate to the tracker's exact
posterior even after application code edits the input distribution.

## Completion criteria

- Make exported states immutable or invalidate tracker exactness and retained
  mass on nested edits. Cover constructor inputs, copies, and slices where
  mutable aliases could otherwise preserve stale metadata.
- Regress the planner case with a valid state edit. The edit is blocked or
  the resulting plan lacks the original exact-tracker provenance. An
  unedited exact tracker belief retains its existing certificate scope.

## Verification

The [tracker](../../modenexus/tracking.py) checks the current rows against a
snapshot before returning exactness or retained-mass metadata. Construction,
copying, and slicing isolate state mappings. Slices that omit rows discard
both claims.

The [tracker regression](../../tests/test_tracking.py) covers constructor
aliases, copies, slices, and edits to an approximate belief with known mass.
The [planner regression](../../tests/test_belief_planning.py) verifies that a
legal nested edit changes the selected action and changes the certificate
scope from `exact-tracker-belief` to `tracked-belief-mass-unknown`.

The full suite passed with Anaconda Python 3.11.7 (410 passed, 1 skipped
because c2d was unavailable).
