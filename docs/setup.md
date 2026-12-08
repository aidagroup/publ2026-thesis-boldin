# Dev & deploy workflow

Two machine roles:

| Role | Machine | Does |
|------|---------|------|
| **Dev / authoring** | this macOS box | edit code, lint, type-check, light CPU checks, **CPU simulation** in a throwaway env (see [Local](#local-macos)). **No GPU sim** – ManiSkill/SAPIEN GPU needs Linux+CUDA. |
| **Training** | lab GPU server (`culab.ru`), reached **only through the JupyterHub web UI and its terminal** (no SSH): 1× NVIDIA A100-SXM4-80GB, driver 570.172.08 (CUDA ≤ 12.8) | run ManiSkill sim + MARL training. Code arrives via `git clone` / `git pull` from GitHub. |

The training server is a JupyterHub single-user **container**, not a persistent
shell machine (image `jupyter/singleuser-gpu_570`, Ubuntu 24.04, user `jovyan`,
no root; no `tmux`/`screen`; `git`, `curl`, `pip`, `conda`, `gcc`, `nohup`,
`setsid` are there; probed 2026-08-30). What that means in practice:

- **`$HOME` (`/home/jovyan`) is a persistent 100 GB disk** (2026-10-07; it was 4.0 GB
  with 888 MB free on 2026-10-04). Checkout, venv, caches and results all live there,
  so a container restart loses nothing and needs no re-clone or re-download.
- **The overlay filesystem (`/`, so `/tmp`) is big** (291 GB, 76 GB free on 2026-10-04) but
  **is wiped when the container restarts** (observed 2026-10-08). Only temporary files
  belong there.
- Before 2026-10-07 `$HOME` was too small and everything heavy lived in a `/tmp` scratch
  directory; that layout still exists as an opt-in (below).
- **Closing the browser tab kills the notebook kernel**, and with it anything
  started from a notebook cell. Long runs must be detached processes started
  from the terminal (File → New → Terminal), see
  [server-runbook.md](server-runbook.md#long-runs-detached).

## Environment (uv)

- Python is pinned to **3.12** (`.python-version`). SAPIEN has no wheels for 3.13+.
- PyTorch: `cu128` build on Linux, CPU/MPS on macOS – handled automatically by `pyproject.toml` (`[tool.uv.sources]`). See [CUDA index](#cuda-index-why-cu128) for why `cu128`.
- Dependencies are split into extras so the Mac doesn't try to install the Linux-only sim stack:
  - `sim`  – ManiSkill (Linux-only), PettingZoo
  - `train` – torch, tensordict, torchrl, benchmarl
  - `dev`  – ruff, pytest

### Local (macOS)

```bash
uv sync                       # base only (numpy, gymnasium)
make dev                      # + train + dev  (installs torch MPS build)
```

The project venv does **not** include ManiSkill on macOS (`pyproject.toml` marks
it Linux-only). ManiSkill 3.0.1 does install and run **CPU simulation** on the
Mac in a throwaway env, which is the first check for anything sim-related
(scene loads, rest pose is stable, both arms reach the cube, gripper grasp):

```bash
PYTHONPATH=. uv run --no-project --python 3.12 --with mani-skill==3.0.1 --with torch \
    python scripts/experiments/arm/smoke_env.py --sim-backend cpu --num-envs 2
```

The smoke scripts take `--sim-backend` / `--num-envs`. GPU simulation and
training still need the server.

### Server (Linux + CUDA)

In a JupyterHub terminal (File → New → Terminal), **once** (a container restart does not
repeat this):

```bash
git clone -b step/2.1-ippo-so101 https://github.com/aidagroup/publ2026-thesis-boldin.git ~/callosum
cd ~/callosum
bash scripts/ops/setup_server.sh --smoke
```

The scripts work from any checkout path; `~/callosum` is the recommended one.
Later: `cd "$CALLOSUM_REPO" && bash scripts/ops/update_server.sh` (hard-syncs the checkout to the
latest pushed code, safe after force-pushes, then re-runs setup; options in
[server-runbook.md](server-runbook.md#1-environment-clone-or-update-then-setup)).
(`CALLOSUM_REPO` comes from `~/.callosum-env.sh`, below). The repo is cloned over
HTTPS because there is no SSH key on the server; if the repository is private,
git will ask for a username and a read-only token (check on the server).

The script is idempotent and never resolves dependencies — `uv sync --frozen`
installs exactly what `uv.lock` pins. It:

1. checks Linux + `nvidia-smi`, prints GPU and driver;
2. **picks a layout**. The default is the *home layout* (everything heavy under
   `~/.callosum`, persistent). The *scratch layout* is used only on request
   (`CALLOSUM_SCRATCH=<dir>`, or `CALLOSUM_LAYOUT=scratch`) or when the data root has
   < 30 GB free; see the next section;
3. installs uv into `~/.local/bin` if missing (no root; installer from
   `astral.sh`, fallback `pip install --user uv`), Python 3.12, and syncs
   `sim` + `train` + `dev`;
4. fixes the two server quirks SAPIEN trips over — the unversioned `libcuda.so`
   and the Vulkan render device — only if the stock setup does not work, and
   pre-fetches SAPIEN's PhysX GPU library from GitHub (details in
   [server-runbook.md](server-runbook.md#server-quirks-sapien-physx-vulkan));
5. **verifies**: torch CUDA build, a real CUDA matmul (not just
   `is_available()`), the GPU's compute capability against the torch CUDA
   version, `mani_skill` import, our custom `so101_pg` agent (SO-ARM101 + parallel gripper), and that `TwoSO101-v0` /
   `FaceTurn-v0` actually register;
6. with `--smoke`, runs the GPU-backend checks that cannot run on macOS
   (`smoke_env.py`, `smoke_face_turn.py`).

### Disk layout on the server

Default (*home layout*): everything persistent, under `$HOME`. `CALLOSUM_DATA` moves the
data root (default `~/.callosum`).

| What | Where | Survives restart? |
|---|---|---|
| repo checkout | `~/callosum` (recommended; any path works) | yes |
| venv (`UV_PROJECT_ENVIRONMENT`) | `~/.callosum/venv` | yes |
| uv cache, uv-managed Python | `~/.callosum/uv-cache`, `…/python` (same filesystem as the venv: uv hardlinks) | yes |
| Hugging Face cache (`HF_HOME`) | `~/.callosum/hf` | yes |
| ManiSkill assets (`MS_ASSET_DIR`; default is `~/.maniskill`) | `~/.callosum/maniskill` | yes |
| SAPIEN PhysX GPU lib (`~/.sapien`, hardcoded by SAPIEN) | `~/.sapien`, a real directory | yes |
| other caches (pip, torch hub, matplotlib via `XDG_CACHE_HOME`) | `~/.callosum/cache` | yes |
| Vulkan loader + lavapipe (conda env), conda package cache, ICD manifest, libcuda shim, probe logs | `~/.callosum/mesa`, `conda-pkgs`, `vulkan`, `vklib`, `lib`, `*.log` | yes |
| uv binary | `~/.local/bin` (~50 MB) | yes |
| **results** `runs/` (demos, checkpoints, logs) | symlink `<checkout>/runs` → `~/callosum-runs` (`CALLOSUM_RUNS`); the store stays put when the checkout is re-cloned | yes |
| archives of finished runs | `~/callosum-archive` | yes |
| env file for new terminals | `~/.callosum-env.sh`, sourced from `~/.bashrc` | yes |
| temporary files (`TMPDIR`) | `/tmp` | no |

A restart therefore costs nothing: open a terminal, `cd ~/callosum`, continue
(`python -m callosum.experiments.arm.trainer --resume runs/<name>` continues a killed run from its
full-state checkpoint). One data root serves one active checkout (the editable install in
the venv points at the checkout that ran setup last).

*Scratch layout* (opt-in with `CALLOSUM_SCRATCH=/big/disk/dir bash scripts/ops/setup_server.sh`,
or `CALLOSUM_LAYOUT=scratch`; automatic only when the data root has < 30 GB free): the same
sub-directories under `$CALLOSUM_SCRATCH` (default `/tmp/<user>-callosum`), and `~/.sapien`
becomes a symlink into it. Assumed wiped on restart: re-run setup then (re-downloads torch
and the CUDA wheels, several GB). `runs/` is still the `~/callosum-runs` symlink.
`CALLOSUM_LAYOUT=home` never falls back to scratch.

`~/.callosum-env.sh` is rewritten from scratch on every setup run (first line:
`# callosum-layout: home|scratch`), so exports of an earlier layout do not linger, and
sourcing it twice does not duplicate `LD_LIBRARY_PATH` entries. Without it sourced, `uv run`
does not know about the venv and silently builds a second one inside the checkout; setup
removes such a stray `.venv`, and new terminals source the file via `~/.bashrc`.

Coming from the old `/tmp` layout (old `~/.callosum-env.sh` with `/tmp` exports, a
`~/.sapien` symlink into `/tmp`): nothing has to be cleaned by hand. Clone into
`~/callosum` and run setup. It ignores the inherited `CALLOSUM_SCRATCH`, drops stale
`/tmp` library paths, replaces a dangling `~/.sapien` link by a real directory (copying
the old target if it still exists), and rewrites the env file. `~/callosum-runs` and
`~/callosum-archive` are never touched. Details: [server-runbook.md](server-runbook.md#migration-from-the-tmp-layout).

Rendering: SAPIEN needs a **Vulkan render device even for state-only
observations** (its URDF loader builds `RenderMaterial()` unconditionally;
`render_backend="none"` only removes the renderer from the scene). The setup
script checks this and, if needed, installs a newer Vulkan loader with conda
(see the runbook).

`conda.anaconda.org` (conda-forge) is reachable from the current pod (verified
2026-12-06), so the loader can be installed even when `conda` itself is absent —
use micromamba from GitHub and the setup script's paths:

```bash
curl -Ls https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64 \
  -o /usr/local/bin/micromamba && chmod +x /usr/local/bin/micromamba
MAMBA_ROOT_PREFIX=~/.callosum/mamba micromamba create -y -p ~/.callosum/mesa \
  -c conda-forge mesalib vulkan-tools
mkdir -p ~/.callosum/vklib
ln -sfn ~/.callosum/mesa/lib/libvulkan.so.1 ~/.callosum/vklib/libvulkan.so.1
# per run (or add to the terminal profile; this is what the setup env file would export):
export LD_LIBRARY_PATH=~/.callosum/vklib
export VK_ICD_FILENAMES=~/.callosum/mesa/share/vulkan/icd.d/lvp_icd.x86_64.json
python -c "import sapien; sapien.Scene(); print('vulkan ok')"
```

This is enough for ManiSkill state observations and the scripted-conductor gates
(`render_backend="none"`); camera rendering still needs a hardware device.

## Network access on the server

Outbound internet on the server is **allowlisted**, not open. Currently reachable:

| Host | Used for |
|------|----------|
| `github.com` | `git clone` / `git pull` (HTTPS); uv's Python download; SAPIEN's PhysX GPU library |
| `pypi.org`, `files.pythonhosted.org` | `uv sync` (regular packages) |
| `download.pytorch.org` | `uv sync` (torch `cu128` wheels) |
| `astral.sh` | uv installer in `setup_server.sh` |
| `huggingface.co` | model weights (V-JEPA, phase 2) |
| `llm-proxy.spirit.culab.ru` | LLM API proxy, usable from the server |
| `ultralytics.com`, `kaggle.com` | not used by this project |

Use `llm-proxy.spirit.culab.ru` from the server for any LLM tooling; ask the
server owner for the API format.

Anything else is blocked, notably `wandb.ai` (so there is no hosted experiment
tracker). `conda.anaconda.org` (conda-forge, used only by the Vulkan-loader
fallback in the setup script) is reachable from the current pod (verified
2026-12-06, HTTP 200). The server owner can open
additional hosts on request. Before adding a dependency or service that
downloads from a new host, check it is reachable from the server:

```bash
curl -sI https://<host> | head -1
```

Measured from the server's terminal on 2026-10-04: `download.pytorch.org/whl/cu128/`
→ `HTTP/2 200`; `download-r2.pytorch.org` → `404` on `/` (the host is reachable).
That matters: `download.pytorch.org` redirects the actual wheel download to
`download-r2.pytorch.org`, which an earlier probe (2026-08-30) could not reach, so
the first `uv sync` on the server is the real confirmation that the `cu128` wheels
from `uv.lock` install. If it fails on that host, ask the owner to open it; do not
install torch from PyPI instead (its Linux default targets CUDA 13, beyond what
driver 570 can run).

## CI

`.github/workflows/ci.yml` runs on every PR and on pushes to `main`: `ruff check`,
`ruff format --check`, an import smoke check, and `pytest`. It installs only the `dev`
extra — the `sim`/`train` extras pull ManiSkill and a multi-GB CUDA torch build, so
anything touching the simulator is verified on the training server instead.

## Packaging

`callosum` is a real (hatchling-built) package, installed **editable** into the venv by
`uv sync`. That makes `import callosum` behave identically from pytest, `scripts/*.py`,
notebooks, and on the server — no `sys.path`/cwd juggling — while edits still take effect
immediately without reinstalling.

## Deploy loop (git-based)

```
edit locally  →  git commit  →  git push                              (dev / macOS)
                                    │
                                    ▼
JupyterHub terminal:  bash scripts/ops/update_server.sh  →  detached run
                                    │
                                    ▼
JupyterHub file browser: download results                              (→ dev / macOS)
```

- **Code** flows dev → server via git push/pull (this repo). There is no rsync/scp/SSH to the server; never edit code on the server (its checkout is disposable).
- **Results** (checkpoints, TensorBoard logs) are written to `runs/`, which on the server is a symlink into `$HOME` so it survives a container restart (git-ignored). Pull them back with the JupyterHub file browser (right-click → Download; tar up a directory first) and view TensorBoard either through JupyterHub or locally (see [server-runbook.md](server-runbook.md#4-watching-and-collecting-results)). `$HOME` is a persistent 100 GB disk, so checkpoints may stay there. There is no hosted experiment tracker: `wandb.ai` is not on the server's allowlist.
- The state-based baseline needs no camera rendering, but SAPIEN still needs a Vulkan device (see the Server section). Camera/vision observations come in later.

> Note: `uv.lock` is committed for reproducibility – the same resolved versions install on both machines.

## CUDA index: why `cu128`

The server's driver (570.172.08) supports CUDA **up to 12.8**. A torch build for a
newer CUDA installs fine but fails at runtime on this driver, so `cu128` is the
ceiling. The A100 (Ampere, compute capability 8.0) is supported by every current
CUDA build, so the GPU itself imposes no lower bound.

The `cu128` wheel index tops out at **torch 2.11.0** (audited 2026-07-28):

| Index | Newest torch |
|-------|--------------|
| `cu128` (current) | 2.11.0 ← our ceiling |
| `cu129` | 2.13.0 |
| `cu130` | 2.13.0 |

Moving to `cu129`/`cu130` (torch ≥2.13) requires the server owner to upgrade the
NVIDIA driver first. If that happens, `torch` + `torchrl` + `tensordict` must move
**together** (they are released in lockstep), and the result must be verified against
ManiSkill/SAPIEN on the server.

Bonus of a future upgrade: torch ≥2.13 also clears GHSA-rrmf-rvhw-rf47
(`torch.jit.script` memory corruption — local-only, negligible for our use since we
never script untrusted input).
