# Screenshot track (planned)

The screenshot track will evaluate the same puzzles shown as rendered images instead of text: the released
dataset holds a screenshot view of every validation puzzle with the same `paired_case_id` as its text
view, so the two tracks can be compared puzzle by puzzle. It will reuse the parts of this repository that
do not depend on the view: the run matrix and profiles, the planner and job scripts, the merge rule and
the statistics.

It is not part of this repository yet. When it is added, this folder will hold its protocol, its additional
code (rendering checks and the screenshot harness) and a pointer to its results in `results/vision/`.
