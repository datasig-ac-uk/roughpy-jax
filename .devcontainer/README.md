# Build and debug in VSCode devcontainer

The `.devcontainer/` folder provides build and debug settings for running in VSCode locally or in GitHub Codespaces remotely.

## Opening devcontainer locally

Open your `roughpy-jax` repo folder in VSCode. It will detect the `.devcontainer/` folder and prompt to open in a Dev Container. Alternatively, run the editor command `Dev Containers: Reopen in Dev Container`.

A new devcontainer will take a few minutes to create. The `Dockerfile` sets up a persistent Python environment in `/opt/venv`, outside the bind-mounted workspace, into which RoughPy and the Python-side development dependencies are installed. After the image is built, the devcontainer runs `postCreateCommand` to build and install `roughpy-jax` binaries and set up `pre-commit` hooks.

## Testing python code

Tests can be run individually or together from the VSCode Tests pane. This also supports running tests in debug. Alternatively, tests can be run from a terminal by running `python -m pytest`.

## Debugging in C++

The default build of `roughpy-jax` does not contain debug information, so you need to recompile the `.so` files in the `roughpy_jax/` folder. If you need to do this manually, run the editor command `CMake: Configure` and then `CMake: Build` to replace the files. The launch configuration described below does this automatically.

VSCode debugging scenarios are specified in `.vscode/launch.json`. Developers frequently need to edit this file with changes that should not be added to the repo, so to avoid crosstalk the `.vscode/` folder is git-ignored. To get set up, create one by copying `.devcontainer/example_launch.json`:

```sh
    mkdir -p .vscode
    cp .devcontainer/example_launch.json .vscode/launch.json
```

Then open the Run and Debug pane and there will be an example `gdb pytest` scenario that runs test_dense_ft_fma under gdb. For example usage, put a breakpoint in the constructor in `third_party/rough_path_primitives/include/rpp/cpu/single_thread/operations/basic/ft_fma.hpp` and when you start the debug session you can step through C++ code.

## Running in GitHub Codespaces

The devcontainer supports running a web-based VSCode instance directly in the browser. In your GitHub fork of the repo, click the Code button at the top right of the commit history, then Codespaces, then Create codespace. This will take a few minutes to set up and then the features above are also available online.
