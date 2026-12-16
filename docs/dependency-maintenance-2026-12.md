# Dependency maintenance on 16 December 2026

The update keeps Python 3.11 through 3.15 and the public API unchanged. NumPy 2.4.6 remains the latest compatible release for Python 3.11. NumPy 2.5.5 requires Python 3.12 or later. The project version still comes from Git.

## Version changes

[PyPI release metadata](https://docs.pypi.org/api/json/) supplied the direct versions. The pinned uv resolver selected the transitive versions. The workflows use the full commit SHA for [setup-uv 10.4.2](https://github.com/astral-sh/setup-uv/releases/tag/v10.4.2).

| Component | Before | After | Change |
| --- | --- | --- | --- |
| uv | 0.13.7 | 0.13.16 | Toolchain |
| astral-sh/setup-uv | 10.3.3 | 10.4.2 | CI |
| coverage | 7.17.1 | 7.18.0 | Direct pin |
| numpy (Python 3.12+) | 2.5.4 | 2.5.5 | Direct pin |
| packaging | 26.3 | 26.4 | Direct pin |
| pip | 26.3 | 26.3.1 | Direct pin |
| pytest-env | 1.8.4 | 1.11.1 | Direct pin |
| pyyaml | 6.0.3 | 6.0.5 | Direct pin |
| ruff | 0.17.3 | 0.17.7 | Direct pin |
| tqdm | 4.70.1 | 4.70.2 | Direct pin |
| zizmor | 1.32.0 | 1.33.1 | Direct pin |
| cachecontrol | 0.14.4 | 0.15.0 | Lockfile only |
| certifi | 2026.10.23 | 2026.11.20 | Lockfile only |
| charset-normalizer | 3.5.2 | 3.5.3 | Lockfile only |
| cuda-bindings | 13.4.4 | 13.5.1 | Lockfile only |
| cuda-pathfinder | 1.8.5 | 1.10.0 | Lockfile only |
| cyclonedx-python-lib | 11.12.0 | 11.14.0 | Lockfile only |
| filelock | 4.2.7 | 4.6.1 | Lockfile only |
| fonttools | 4.68.0 | 4.69.1 | Lockfile only |
| idna | 3.20 | 3.22 | Lockfile only |
| markdown-it-py | 4.2.0 | 4.4.0 | Lockfile only |
| nvidia-cuda-cccl | 13.3.4.3.1 | 13.3.5.0.6 | Lockfile only |
| nvidia-nvjitlink | 13.4.92 | 13.5.79 | Lockfile only |
| platformdirs | 4.14.3 | 4.15.1 | Lockfile only |
| py-serializable | 2.1.0 | 2.2.0 | Lockfile only |
| pyparsing | 3.3.3 | 3.3.4 | Lockfile only |
| urllib3 | 2.8.0 | 2.8.1 | Lockfile only |

## Security checks

Before the update, `make audit-dependencies PYTHON_VERSION=3.11` failed with 30 findings in filelock 4.2.7. PyTorch 2.15.0 requires filelock. The project does not call filelock directly. The scan establishes that the affected package was present. It does not establish that the application used each affected lock operation.

After the update, `tools/run_security_audit.py` ran the following checks on Linux. All three commands returned zero.

- `make audit-dependencies PYTHON_VERSION=3.11` and `make audit-dependencies PYTHON_VERSION=3.15` used pip-audit 2.10.1 and the PyPI advisory service. Both exports included all locked groups. Neither scan reported a vulnerability.
- `make audit-workflows` used zizmor 1.33.1 in offline mode. It reported no findings.

The audited `uv.lock` SHA-256 was `7dcebcb2a6eb1632b1c0cec91fbbaef49f73570ca2ccc50edcd29b458124aa69`.
A separate PyPI check covered each locked release, both build pins and uv. The GitHub Advisory Database returned no matching Actions advisories for checkout, upload-artifact or setup-uv. The repository has no container definitions, submodules or vendored packages. These checks do not cover native libraries inside wheels or host drivers.

## Advisory details

The minimum fixed version comes from PyPI. The severity and links come from GitHub. All fixes fit the existing PyTorch dependency constraint.

| Advisory | Severity | Package | Before | Minimum fix | Applied | Status | Breaking change required | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CVE-2026-144333 | low | filelock | 4.2.7 | 4.3.0 | 4.6.1 | fixed | No | [GHSA-f65c-c2qh-wf3m](https://github.com/advisories/GHSA-f65c-c2qh-wf3m) |
| CVE-2026-144334 | medium | filelock | 4.2.7 | 4.3.0 | 4.6.1 | fixed | No | [GHSA-fmp2-7mgr-gp5h](https://github.com/advisories/GHSA-fmp2-7mgr-gp5h) |
| CVE-2026-144335 | medium | filelock | 4.2.7 | 4.3.0 | 4.6.1 | fixed | No | [GHSA-cx2x-xp53-fq3w](https://github.com/advisories/GHSA-cx2x-xp53-fq3w) |
| CVE-2026-144336 | low | filelock | 4.2.7 | 4.3.0 | 4.6.1 | fixed | No | [GHSA-qg3h-xpfc-449f](https://github.com/advisories/GHSA-qg3h-xpfc-449f) |
| CVE-2026-144338 | low | filelock | 4.2.7 | 4.3.0 | 4.6.1 | fixed | No | [GHSA-5qxg-3g64-7g62](https://github.com/advisories/GHSA-5qxg-3g64-7g62) |
| CVE-2026-144339 | low | filelock | 4.2.7 | 4.3.0 | 4.6.1 | fixed | No | [GHSA-57mc-wxv7-332q](https://github.com/advisories/GHSA-57mc-wxv7-332q) |
| CVE-2026-144340 | medium | filelock | 4.2.7 | 4.3.0 | 4.6.1 | fixed | No | [GHSA-c7vg-7rqj-fjhq](https://github.com/advisories/GHSA-c7vg-7rqj-fjhq) |
| CVE-2026-144342 | low | filelock | 4.2.7 | 4.3.0 | 4.6.1 | fixed | No | [GHSA-jcqr-c9r9-vgjh](https://github.com/advisories/GHSA-jcqr-c9r9-vgjh) |
| CVE-2026-144349 | medium | filelock | 4.2.7 | 4.3.0 | 4.6.1 | fixed | No | [GHSA-jcf5-mpj4-xfg8](https://github.com/advisories/GHSA-jcf5-mpj4-xfg8) |
| CVE-2026-144350 | low | filelock | 4.2.7 | 4.3.0 | 4.6.1 | fixed | No | [GHSA-gvhc-qmqx-22pq](https://github.com/advisories/GHSA-gvhc-qmqx-22pq) |
| CVE-2026-144351 | low | filelock | 4.2.7 | 4.3.0 | 4.6.1 | fixed | No | [GHSA-69rv-9gxw-r2jh](https://github.com/advisories/GHSA-69rv-9gxw-r2jh) |
| CVE-2026-144352 | low | filelock | 4.2.7 | 4.3.0 | 4.6.1 | fixed | No | [GHSA-v72p-9mx4-gh3c](https://github.com/advisories/GHSA-v72p-9mx4-gh3c) |
| CVE-2026-144353 | low | filelock | 4.2.7 | 4.3.0 | 4.6.1 | fixed | No | [GHSA-hjx8-83j4-9x3q](https://github.com/advisories/GHSA-hjx8-83j4-9x3q) |
| CVE-2026-144381 | low | filelock | 4.2.7 | 4.3.0 | 4.6.1 | fixed | No | [GHSA-gqj6-5294-r46r](https://github.com/advisories/GHSA-gqj6-5294-r46r) |
| CVE-2026-144382 | low | filelock | 4.2.7 | 4.3.0 | 4.6.1 | fixed | No | [GHSA-7mx6-8qvh-pvc4](https://github.com/advisories/GHSA-7mx6-8qvh-pvc4) |
| CVE-2026-144383 | low | filelock | 4.2.7 | 4.3.0 | 4.6.1 | fixed | No | [GHSA-8gxc-gmm5-cjc4](https://github.com/advisories/GHSA-8gxc-gmm5-cjc4) |
| CVE-2026-144384 | low | filelock | 4.2.7 | 4.3.0 | 4.6.1 | fixed | No | [GHSA-h4mc-mqxc-5vrm](https://github.com/advisories/GHSA-h4mc-mqxc-5vrm) |
| CVE-2026-144385 | low | filelock | 4.2.7 | 4.3.0 | 4.6.1 | fixed | No | [GHSA-vggp-mrgc-7g8j](https://github.com/advisories/GHSA-vggp-mrgc-7g8j) |
| CVE-2026-144386 | low | filelock | 4.2.7 | 4.3.0 | 4.6.1 | fixed | No | [GHSA-x3f4-g3q6-f985](https://github.com/advisories/GHSA-x3f4-g3q6-f985) |
| CVE-2026-144387 | low | filelock | 4.2.7 | 4.3.0 | 4.6.1 | fixed | No | [GHSA-j77v-qg7h-37qr](https://github.com/advisories/GHSA-j77v-qg7h-37qr) |
| CVE-2026-144388 | low | filelock | 4.2.7 | 4.3.0 | 4.6.1 | fixed | No | [GHSA-8f2v-28m2-26xx](https://github.com/advisories/GHSA-8f2v-28m2-26xx) |
| CVE-2026-144389 | low | filelock | 4.2.7 | 4.3.0 | 4.6.1 | fixed | No | [GHSA-6hxh-7x44-pwfg](https://github.com/advisories/GHSA-6hxh-7x44-pwfg) |
| CVE-2026-144391 | low | filelock | 4.2.7 | 4.3.0 | 4.6.1 | fixed | No | [GHSA-q5j8-xrw5-8mhf](https://github.com/advisories/GHSA-q5j8-xrw5-8mhf) |
| CVE-2026-144392 | low | filelock | 4.2.7 | 4.3.0 | 4.6.1 | fixed | No | [GHSA-f37p-fqrx-f498](https://github.com/advisories/GHSA-f37p-fqrx-f498) |
| CVE-2026-144393 | low | filelock | 4.2.7 | 4.3.0 | 4.6.1 | fixed | No | [GHSA-jw9g-h6rh-jp8v](https://github.com/advisories/GHSA-jw9g-h6rh-jp8v) |
| CVE-2026-144394 | low | filelock | 4.2.7 | 4.3.0 | 4.6.1 | fixed | No | [GHSA-fff3-xpx8-wvvv](https://github.com/advisories/GHSA-fff3-xpx8-wvvv) |
| CVE-2026-144395 | medium | filelock | 4.2.7 | 4.3.0 | 4.6.1 | fixed | No | [GHSA-22wc-j8c9-7gxg](https://github.com/advisories/GHSA-22wc-j8c9-7gxg) |
| CVE-2026-144403 | low | filelock | 4.2.7 | 4.3.0 | 4.6.1 | fixed | No | [GHSA-6w8w-m5rc-xhvp](https://github.com/advisories/GHSA-6w8w-m5rc-xhvp) |
| CVE-2026-144404 | low | filelock | 4.2.7 | 4.3.0 | 4.6.1 | fixed | No | [GHSA-qhq2-c99f-cqjv](https://github.com/advisories/GHSA-qhq2-c99f-cqjv) |
| CVE-2026-144405 | low | filelock | 4.2.7 | 4.2.12 | 4.6.1 | fixed | No | [GHSA-386w-3w6q-9c53](https://github.com/advisories/GHSA-386w-3w6q-9c53) |
