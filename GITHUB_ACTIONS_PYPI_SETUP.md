# GitHub Actions PyPI Trusted Publishing

The `publish.yml` workflow uses PyPI Trusted Publishing (GitHub OIDC). It does
not use an upload token or repository secret. The recorded v0.5.1 publishing
workflow completed both the PyPI publish and post-publish verification on
2026-11-18, and PyPI currently reports version 0.5.1. This verifies that the
publisher worked at that time; review the account-side settings before each
new release.

## Overview

The repository includes a GitHub Actions workflow (`.github/workflows/publish.yml`) that automatically publishes tagged releases to PyPI using OIDC for secure, keyless authentication.

## Configuration Steps

### Step 1: Create PyPI Trusted Publisher

1. Visit: https://pypi.org/manage/account/publishing/
2. Click "Add a new pending publisher"
3. Fill in the form:

   | Field | Value |
   |-------|-------|
   | **PyPI Project Name** | `zeta-scaling-toolkit` |
   | **Owner** | `Slangy0-AFK` (your GitHub username) |
   | **Repository name** | `zeta-scaling-toolkit` |
   | **Workflow name** | `publish.yml` |
   | **Environment name** | `publish` |

4. Click "Add publisher"
5. Confirm the publisher details exactly match the workflow's repository,
   workflow filename, and environment before creating a release tag.

### Step 2: Configure the GitHub Environment

Create the `publish` environment, which is part of the Trusted Publisher
identity:

1. Go to: https://github.com/Slangy0-AFK/zeta-scaling-toolkit/settings/environments
2. Click "New environment"
3. Name: `publish`
4. Add required reviewers if release approval is part of the repository's policy.
5. Click "Configure environment"

### Step 3: Verify Workflow File

The workflow file is already in place:
```
.github/workflows/publish.yml
```

Key configuration:
- **Trigger:** Automatically runs when tags matching `v*` are pushed
- **Environment:** Uses the required `publish` environment
- **Permissions:** Requests `id-token: write` for OIDC
- **Action:** Uses `pypa/gh-action-pypi-publish@v1.14.3`
- **Credentials:** No API token, `PYPI_TOKEN` secret, or manual upload fallback
- **Checks:** Verifies that the tag matches `pyproject.toml`, builds both
  distributions, and runs `twine check` before publishing

### Step 4: Confirm the Existing Setup

The v0.5.1 workflow run completed its PyPI publish and post-publish
verification on 2026-11-18. Confirm the current publisher identity in PyPI
before publishing a new version.

### Step 5: Monitor the Workflow

1. Go to: https://github.com/Slangy0-AFK/zeta-scaling-toolkit/actions
2. Find the workflow run for your tag
3. Watch the "Publish to PyPI" job
4. Check the logs for success or errors

## Workflow Details

### Trigger
```yaml
on:
  push:
    tags:
      - 'v*'
```
Runs when any tag starting with `v` is pushed.

### Permissions
```yaml
permissions:
  id-token: write    # For OIDC token generation
  contents: read     # To read repository content
```

### Steps
1. Checkout the tagged commit and set up Python 3.12.
2. Verify the tag matches `pyproject.toml`.
3. Build the wheel and source distribution; validate them with Twine.
4. Publish using the `publish` environment and OIDC identity.

## PyPI Trusted Publisher Links

- **Learn more:** https://docs.github.com/en/actions/deployment/security-hardening-your-deployments/about-security-hardening-with-openid-connect
- **PyPI Publishers:** https://pypi.org/manage/account/publishing/
- **Setup Guide:** https://docs.pypi.org/trusted-publishers/

## Troubleshooting

### Trusted publishing authentication fails
- Verify the PyPI publisher uses owner `Slangy0-AFK`, repository
  `zeta-scaling-toolkit`, workflow `publish.yml`, and environment `publish`.
- Confirm the workflow has `id-token: write` permission and the GitHub
  `publish` environment is available.
- Do not replace OIDC with a token to bypass a failed identity check.

### Verification fails
- PyPI indexing can take a few seconds
- Check https://pypi.org/project/zeta-scaling-toolkit/ and the PyPI release
  metadata after publication.

## Future Releases

For a future release:

```bash
git tag vX.Y.Z
git push origin vX.Y.Z
```

The tag must point to a reviewed commit whose package metadata has the same
version. The workflow builds and validates the wheel and source distribution
before requesting the PyPI OIDC publisher. Verify the resulting version on
PyPI after the workflow completes.

## Security Best Practices

- Configure release approvals on the `publish` environment.
- Review the workflow run and verify the PyPI version after publication.
- Keep GitHub Actions dependencies and Python runtime current.

## Support

- GitHub Actions Documentation: https://docs.github.com/en/actions
- PyPI Trusted Publishers: https://docs.pypi.org/trusted-publishers/
- OpenID Connect: https://docs.github.com/en/actions/deployment/security-hardening-your-deployments/about-security-hardening-with-openid-connect
