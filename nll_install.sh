
#!/bin/bash

set -e  # Exit on any error

NLL_PATH="$HOME/github/nll"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH_PATH="$SCRIPT_DIR/patch/nll/NLLocLib.patch"

echo "Installing NonLinLoc to $NLL_PATH..."

# Check if patch file exists
if [ ! -f "$PATCH_PATH" ]; then
    echo "Error: Patch file not found at $PATCH_PATH"
    exit 1
fi

# Clone NonLinLoc if directory doesn't exist
if [ ! -d "$NLL_PATH" ]; then
    echo "Cloning NonLinLoc repository..."
    git clone --depth=1 https://github.com/ut-beg-texnet/NonLinLoc "$NLL_PATH"
else
    echo "NonLinLoc directory already exists, updating..."
    cd "$NLL_PATH"
    # A previous run left a patch applied, possibly an older version of it
    # that "patch -R" with the current file cannot revert. This directory is
    # managed by this script: restore the upstream sources so that git pull
    # does not stop on modified files and the patch applies cleanly.
    if ! git diff --quiet; then
        echo "Restoring upstream sources (previous patch)..."
        git checkout -- .
    fi
    git pull --depth=1
fi

# Navigate to src directory
cd "$NLL_PATH/src"

# Clean previous build
echo "Cleaning previous build..."
rm -rf bin
mkdir bin
rm -f CMakeCache.txt

# Apply patch and build NonLinLoc
echo "Applying NLLocLib patch..."
patch -p0 -f < "$PATCH_PATH"

echo "Building NonLinLoc..."
cmake .
make

# Create symlink
echo "Creating symlink..."
ln -sf "$NLL_PATH/src/bin" "$NLL_PATH/bin"

echo "NonLinLoc installation completed successfully!"
echo "Binary location: $NLL_PATH/bin"
