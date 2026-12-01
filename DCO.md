<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Developer Certificate of Origin (DCO)

VegaJet uses the Developer Certificate of Origin, version 1.1, for contributions
submitted after the relicensing commit `3362577`. The DCO is a statement by the
contributor that they have the right to submit the code under the project's
license; it is not a copyright assignment and it is not a CLA.

## The sign-off

Every commit in a pull request must contain a trailer with the contributor's real
name and an email address they can receive mail at:

```
Signed-off-by: Full Name <name@example.org>
```

Create it with:

```sh
git commit -s -m "core: explain what changed"
```

`git commit -s` appends the trailer using `user.name` and `user.email`. If those
are not your real identity, set them before committing:

```sh
git config user.name "Full Name"
git config user.email "name@example.org"
```

To fix a branch whose commits are missing the trailer, amend the last commit with
`git commit --amend -s --no-edit`, or rebase interactively and add the trailer to
each commit. Do not add a sign-off for another person.

## What the sign-off certifies

By signing off, you certify the Developer Certificate of Origin 1.1:

```
Developer Certificate of Origin
Version 1.1

Copyright (C) 2004, 2006 The Linux Foundation and its contributors.

Everyone is permitted to copy and distribute verbatim copies of this
license document, but changing it is not allowed.

Developer's Certificate of Origin 1.1

By making a contribution to this project, I certify that:

(a) The contribution was created in whole or in part by me and I
    have the right to submit it under the open source license
    indicated in the file; or

(b) The contribution is based upon previous work that, to the best
    of my knowledge, is covered under an appropriate open source
    license and I have the right under that license to submit that
    work with modifications, whether created in whole or in part
    by me, under the same open source license (unless I am
    permitted to submit under a different license), as indicated
    in the file; or

(c) The contribution was provided directly to me by some other
    person who certified (a), (b) or (c) and I have not modified
    it.

(d) I understand and agree that this project and the contribution
    are public and that a record of the contribution (including all
    personal information I submit with it, including my sign-off) is
    maintained indefinitely and may be redistributed consistent with
    this project or the open source license(s) involved.
```

## Scope and exceptions

- Applies to every new commit on a pull request: code, tests, docs, build files
  and kernels.
- Merge commits created by the maintainer do not need a sign-off; the commits
  they merge do.
- Commits made before `3362577` are covered by the sole-author provenance note in
  `CONTRIBUTING.md` and are not re-signed. Rewriting that history is an owner
  decision and is out of scope for a contribution PR.
- AI-assisted commits are allowed. The human who submits the pull request signs
  off and is responsible for the contribution; an `Agent:` trailer naming the
  tool is welcome but does not replace the human sign-off.
- A contribution that cannot be certified must not be submitted. Open an issue
  instead and let the owner decide.

## Enforcement status

There is no DCO check in CI on this branch yet: adding
`.github/workflows/dco.yml` or the Probot DCO app requires a workflow change and
branch-protection change, both owner actions. Until that lands, reviewers check
the trailer by hand. The intended check is a workflow that fails a pull request
when any non-merge commit lacks a `Signed-off-by` trailer matching its author.
See `docs/HYGIENE_OWNER_CHECKLIST.md` for the exact owner steps.

## Why DCO and not a CLA

The AGPL-3.0-only license and the relicensing provenance note establish that the
project can accept inbound contributions under the same license (inbound =
outbound). A DCO records that fact per commit without requiring contributors to
assign copyright. A CLA would only become necessary if the owner chooses a
licensing option that requires broader rights than AGPL-3.0-only; that decision
belongs in `LICENSING.md`, not here.
