# Breaking changes

Every change from 0.73.2 on that can stop existing code, configs, checkpoints, saved models, scripts or T1 clients from working after an upgrade, newest release first. [wiki/Changelog.md](wiki/Changelog.md) has the full notes for each release and links here; [wiki/Changelog-guide.md](wiki/Changelog-guide.md) says what counts as breaking and how to write an entry.

For each change: what changed, who it affects, and what to do.

A release that is not listed broke nothing.

## 0.73.3.post1

The same three changes as 0.73.4.dev2, below.

## 0.73.4.dev2

### A scoped token or a T2S key can no longer rotate its key

- **What changed:** `POST /auth/t1/rotate` answers `403 AUTH_INSUFFICIENT_SCOPE` unless the request authenticates with the key itself. It used to accept any credential for the key and return the whole key.
- **Who it affects:** a client that rotates with a `T1S.` token from `POST /auth/token`, or with a T2S spelling of a key that has more scopes than T2S carries.
- **What to do:** send the key itself in `Authorization`, or have an admin use `POST /auth/t1/admin/rotate`.

### `/jobs/{id}`, `/jobs/{id}/cancel`, `/events` and `/events/stream` need a credential

- **What changed:** all four answer `401` without a key, as `wiki/T1-API.md` always said they did. A job belongs to the key that submitted it: anyone else but an admin gets `404`.
- **Who it affects:** a script that polls jobs or events with no `Authorization` header, or follows another key's job. The Python SDK's and waiter's `list_events` did not send the key either, so an older SDK or waiter gets `401` from it.
- **What to do:** send a T1 key, and upgrade `hypernix` on the machine that runs the SDK or waiter.

### git in a `/code` sandbox refuses repositories with unusual settings

- **What changed:** a repository whose `.git/config` sets anything beyond what `git init`, `clone`, `branch` and `checkout` write (a filter, `textconv`, an alias, an `include`…), or whose `.git` is a link or a file, answers `403`.
- **Who it affects:** callers of `POST /code/sandbox/{id}/git` in such a repository.
- **What to do:** remove those settings from the sandbox's `.git/config`.

## Releases checked

| Release | Breaking changes |
| --- | --- |
| 0.73.4.dev3 | None. |
| 0.73.4.dev1 | None. |
| 0.73.3 | None. Nothing is removed or renamed; V4 and V4.1 `forward` gain an optional `inputs_embeds` keyword and behave as before without it. T1 stays 1.2.26.12.0.1. |
| 0.73.3.dev1 | None. T1 moves to 1.2.26.12.0.1 in the same generation, so no client is refused. `new_oven("glm5.3")` now builds GLM-5.3's released shape instead of a guessed GLM-4 one; models already built keep their saved config and load as before. |
| 0.73.2 | None. Nothing is removed or renamed, and the T1 contract is unchanged. |
