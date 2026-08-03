# CLAUDE.md

Every doc for this project lives in the sibling `dp-doc` repo. Start at `dp-doc/ORIENT.md`, then `dp-doc/TASK-RECORD.md`, then the ADR that owns the subject you are about to touch.

This repo carries code only. It is gated by `lintmax-py`: run `uv tool run --from lintmax-py lintmax-py fix .` before committing, and read its exit status inside an `if` rather than printing it.
