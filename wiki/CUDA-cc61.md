# `cuda-cc61` — CUDA 13.x that can still build for a GTX 1080

CUDA 13.0 removed offline compilation and library support for Maxwell,
Pascal and Volta (compute capability 5.0 to 7.0). On a distribution whose
`cuda` package is now 13.x, `nvcc -arch=sm_61` is an error and nothing you
build runs on a GTX 10-series card. `hnx cuda-cc61` clones the installed
CUDA 13.x, puts an `nvcc` router in it that sends Pascal builds to a 12.x
toolkit, and replaces the system package with the clone.

```bash
hnx cuda-cc61 status                 # what is installed, what a build would do
hnx cuda-cc61 build                  # clone + modify into ~/.cache/hypernix/cuda-cc61/<version>
hnx cuda-cc61 install                # print the commands that swap it in
hnx cuda-cc61 install --yes          # ...and run them
hnx cuda-cc61 restore --yes          # put the original package back
hnx cuda-cc61 route -- -arch=sm_61 x.cu   # which compiler a command line gets
```

## Read this part first

**It does not add sm_61 to CUDA 13's compiler.** The 13.x `ptxas` and the
13.x libraries (cuBLAS, cuFFT, cuSPARSE and the rest) are closed binaries
with Pascal code generation taken out. Nothing can put it back, and a
toolkit that only *accepted* `-arch=sm_61` would build programs that fail
at launch. What you get instead is one toolkit at the usual path that does
the right thing for both kinds of build:

| the command line asks for | compiled by | linked against |
| --- | --- | --- |
| anything below 7.5 (`sm_61`, `compute_61`, `TORCH_CUDA_ARCH_LIST=6.1`) | CUDA 12.x | 12.x libraries (rpath added) |
| nothing, on a machine whose GPU is Pascal | CUDA 12.x | 12.x libraries |
| 7.5 and up only | CUDA 13.x | 13.x libraries |

On a Pascal machine `nvcc --version` reports the 12.x compiler, because
that is what a bare `nvcc x.cu` uses there; PyTorch's extension builder
checks this number against the CUDA your PyTorch was built with.

When a build goes to 12.x, any `-I`, `-L` or library path under the 13.x
root is moved to the same place in the 12.x root, so PyTorch extensions and
CMake projects that found `/opt/cuda` get 12.x headers and `libcudart`.

## What you need first

1. **The 580 driver.** CUDA 13 needs 580.65.06 or newer, and the 590
   branch dropped Pascal. On Arch that is `nvidia-580xx-dkms` instead of the
   official `nvidia` packages. `status` warns when the driver is 590 or
   later.
2. **A CUDA 12.x toolkit.** 12.9 is the last that targets sm_61. On Arch,
   the AUR package `cuda-12.9`; elsewhere NVIDIA's 12.9 runfile with
   `--toolkit --toolkitpath=/opt/cuda-12.9`. `status` finds it under
   `/opt/cuda-12*`, `/opt/cuda12*` or `/usr/local/cuda-12*`; `--legacy-root`
   points at any other place.
3. **PyTorch built with sm_61.** HyperNix does not change PyTorch. The
   CUDA 12.6 wheels still include sm_61.

## Clone, modify, replace

**Clone.** `build` copies every file the package manager says the `cuda`
package owns (`pacman -Ql`, `dpkg -L` or `rpm -ql`), `/etc` files
included, into `<stage>/root/`, laid out as on the real system. With no
package manager owning the toolkit it copies the whole prefix. Files are
hard-linked where the filesystem allows, so the stage costs little space.

**Modify.** In the copy, `bin/nvcc` becomes `bin/nvcc.hnx-modern` and the
router (a short Python script with no HyperNix import) takes its place.
`hypernix-cc61.json` in the toolkit root records what was built from what.
`--embed-legacy` also copies the 12.x toolkit into `<root>/legacy/<version>`,
for one that no package owns.

**Replace.** On Arch `build` writes a `PKGBUILD` for `cuda-cc61`, which
`provides` everything `cuda` did and `conflicts` with it, so packages that
depend on `cuda` stay installed. `install.sh` runs `makepkg` and
`sudo pacman -U`; pacman asks before removing `cuda`. `restore.sh` runs
`sudo pacman -S cuda`. Without pacman, `install.sh` moves the prefix to
`<prefix>.hnx-backup-<version>` and copies the clone in; `restore.sh` moves
it back. Read both scripts in the stage before running them;
`install`/`restore` print them unless given `--yes`.

After an update to `cuda` (which pacman will not apply while `cuda-cc61`
is installed), run `restore`, update, then `build` and `install` again.

## Steering the router

| variable | effect |
| --- | --- |
| `HNX_CUDA_FORCE=legacy` or `modern` | use that compiler whatever the command line says |
| `HNX_CUDA_NATIVE_ARCH=6.1` | the GPU to assume when none is named (default: detected at build time) |
| `HNX_CC61_NO_RPATH=1` | do not add the 12.x library rpath to legacy links |
| `HNX_CUDA_ROUTE_DEBUG=1` | print the choice on stderr |

Exit codes: 0 fine, 1 failed, 2 blocked (`status` names why), 3 nothing to
do (CUDA 12.x is already installed, or the clone already is).
