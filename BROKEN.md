# Breaking changes

Every change from 0.73.2 on that can stop existing code, configs, checkpoints, saved models, scripts or T1 clients from working after an upgrade, newest release first. [wiki/Changelog.md](wiki/Changelog.md) has the full notes for each release and links here; [wiki/Changelog-guide.md](wiki/Changelog-guide.md) says what counts as breaking and how to write an entry.

For each change: what changed, who it affects, and what to do.

A release that is not listed broke nothing.

## Releases checked

| Release | Breaking changes |
| --- | --- |
| 0.73.3 | None. Nothing is removed or renamed; V4 and V4.1 `forward` gain an optional `inputs_embeds` keyword and behave as before without it. T1 stays 1.2.26.12.0.1. |
| 0.73.3.dev1 | None. T1 moves to 1.2.26.12.0.1 in the same generation, so no client is refused. `new_oven("glm5.3")` now builds GLM-5.3's released shape instead of a guessed GLM-4 one; models already built keep their saved config and load as before. |
| 0.73.2 | None. Nothing is removed or renamed, and the T1 contract is unchanged. |
