#!/bin/sh
# Fails when a shipped Strata Python file imports a Strata module that is not shipped.
# Usage: check-modules.sh <strata checkout> [strata-src]
#
# Without it the miss surfaces only at model load, as "cannot import name ... from
# 'serve'", after the package is built.
#
# Three kinds of module are checked:
#   serve  a module named by a shipped serve/*.py file. Upstream writes the import five
#          ways and all five have to be read: `from serve import x`, `from serve.x import
#          y`, `import serve.x`, and, inside serve/, `from . import x` and `from .x import
#          y`.
#   tools  an imported name that has a file in the tools/ folder of the pinned Strata
#          tree. Only that tree can tell an upstream module from a standard library one.
#   strata_control  a module named by a shipped serve/*.py or tools/*.py file
#          (`from strata_control import x`, `from strata_control.x import y`).
#          Only __init__.py and nemochonk_family.py ship. Imports in
#          strata_control/ files are not scanned: its top-level imports are
#          stdlib-only, and lazy imports in companion/run-config helpers
#          (gguf_preflight, nemochonk_fit) belong to code the backend never
#          calls. Scanning them would demand modules the backend does not use.
#          `discovery` is likewise exempt: tools/_paths.py imports it inside
#          a try/except that swallows the failure (best-effort install-folder
#          search), so its absence is pre-existing behaviour, not a load error.
set -eu

src=${1:?usage: check-modules.sh <strata checkout> [strata-src]}
pkg=${2:-strata-src}

if [ ! -d "$pkg/serve" ]; then
	echo "strata: $pkg/serve is missing" >&2
	exit 1
fi

serve_files=$(ls "$pkg"/serve/*.py 2>/dev/null || true)
if [ -z "$serve_files" ]; then
	echo "strata: $pkg/serve holds no Python module" >&2
	exit 1
fi
all_files=$(ls "$pkg"/serve/*.py "$pkg"/tools/*.py 2>/dev/null || true)

# The names of a `from ... import a, b as c` line: aliases, parentheses and comments
# removed, one name per line.
import_list() {
	sed 's/#.*//; s/[()]//g; s/[[:space:]]\{1,\}as[[:space:]]\{1,\}[A-Za-z0-9_]*//g' |
		tr ',' '\n' | sed 's/[[:space:]]//g' | grep -E '^[A-Za-z0-9_]+$' || true
}

# shellcheck disable=SC2086 # the file lists are split on whitespace on purpose
serve_imports=$(
	{
		sed -n 's/^[[:space:]]*from[[:space:]]\{1,\}serve[[:space:]]\{1,\}import[[:space:]]\{1,\}//p' $all_files |
			import_list
		sed -n 's/^[[:space:]]*from[[:space:]]\{1,\}\.[[:space:]]\{1,\}import[[:space:]]\{1,\}//p' $serve_files |
			import_list
		grep -hoE '(from|import)[[:space:]]+serve\.[A-Za-z0-9_]+' $all_files |
			sed 's/.*serve\.//'
		sed -n 's/^[[:space:]]*from[[:space:]]\{1,\}\.\([A-Za-z0-9_]\{1,\}\)[[:space:]].*/\1/p' $serve_files
	} | sort -u
)

# The tools modules of the pinned tree, which layout it uses.
p=
if [ -d "$src/terminal/tools" ]; then p=terminal/; fi
known=$(git -C "$src" ls-tree --name-only HEAD "${p}tools/" | sed -n 's|.*/\([A-Za-z0-9_]*\)\.py$|\1|p')
if [ -z "$known" ]; then
	echo "strata: cannot list the tools modules in $src" >&2
	exit 1
fi

control_imports=$(
	{
		sed -n 's/^[[:space:]]*from[[:space:]]\{1,\}strata_control[[:space:]]\{1,\}import[[:space:]]\{1,\}//p' $all_files |
			import_list
		grep -hoE '(from|import)[[:space:]]+strata_control\.[A-Za-z0-9_]+' $all_files |
			sed 's/.*strata_control\.//'
	} | grep -vx discovery | sort -u
)

missing=
for m in $serve_imports; do
	[ -f "$pkg/serve/$m.py" ] || [ -f "$pkg/serve/$m/__init__.py" ] || missing="$missing serve/$m.py"
done
# shellcheck disable=SC2086 # ditto
for m in $control_imports; do
	[ -f "$pkg/strata_control/$m.py" ] || missing="$missing strata_control/$m.py"
done
# shellcheck disable=SC2086 # ditto
for m in $(sed -n -E 's/^[[:space:]]*(from|import)[[:space:]]+([A-Za-z0-9_]+).*/\2/p' $all_files | sort -u); do
	if echo "$known" | grep -qx "$m" && [ ! -f "$pkg/tools/$m.py" ]; then
		missing="$missing tools/$m.py"
	fi
done

if [ -n "$missing" ]; then
	echo "strata: modules imported but not shipped:$(echo $missing | tr ' ' '\n' | sort -u | tr '\n' ' ')" >&2
	exit 1
fi
echo "==> every Strata module that is imported is shipped"
