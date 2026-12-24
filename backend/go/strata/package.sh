#!/bin/bash
#
# Assemble the backend image contents in package/:
#   strata          the Go backend (pure Go, no shared libraries)
#   run.sh          entry point; points the backend at everything below
#   strata-engine   launcher for the Strata engine (picks engines/<name>)
#   engines/<name>/ upstream engine package(s), each with its own CUDA / ROCm /
#                   oneAPI / Metal runtime and RUNPATH $ORIGIN
#   engines-hy4/<name>/
#                   the same targets for Tencent Hy4-Flash, whose engine is
#                   the separate program strata-hy4
#   engines-inkling/<name>/
#                   the same targets for Thinking Machines Inkling 2 Mini,
#                   whose engine is the separate program strata-inkling
#   engines-glimmer/<name>/
#                   the same targets for Meta Muse-Glimmer 1.5 30B, whose
#                   engine is the separate program strata-glimmer. Empty on
#                   Linux Intel (SYCL): upstream publishes no package there.
#   engines-nemochonk/<name>/
#                   the targets Mistral AI's NemoChonk-Nano-95B-A7B runs on (its
#                   engine is strata-nemochonk); upstream builds it for fewer
#                   targets than the four above, so this folder can be missing
#   python/         portable CPython with regex and jinja2
#   strata-src/     the Strata Python modules the tokenizer helper imports
#
# Everything under engines/, python/ and strata-src/ comes from `make engine`.
# No GPU runtime is added from the build image: the engine packages already
# carry theirs, and a second copy would only add size and risk a mismatch.

set -e

CURDIR=$(dirname "$(realpath "$0")")

for d in engines engines-hy4 engines-inkling engines-glimmer python strata-src; do
	if [ ! -d "$CURDIR/$d" ]; then
		echo "ERROR: $CURDIR/$d is missing, run 'make engine' first" >&2
		exit 1
	fi
done
# A stale strata-src (stamp present, files not re-copied) must fail here, not
# at first model load: the tokenizer helper imports strata_control and the
# serve dialects from strata-src.
for f in strata_control/__init__.py strata_control/nemochonk_family.py tools/nemochonk_tokenizer.py serve/frontend.py tools/strata_tokenizer.py; do
	if [ ! -f "$CURDIR/strata-src/$f" ]; then
		echo "ERROR: $CURDIR/strata-src/$f is missing, run 'make engine-source' first" >&2
		exit 1
	fi
done
if [ ! -x "$CURDIR/strata" ]; then
	echo "ERROR: $CURDIR/strata is missing, run 'make strata' first" >&2
	exit 1
fi
for d in engines engines-hy4 engines-inkling; do
	if [ -z "$(ls -A "$CURDIR/$d")" ]; then
		echo "ERROR: $CURDIR/$d is empty" >&2
		exit 1
	fi
done
# strata-nemochonk exists only on the targets upstream builds it for (CUDA, AMD,
# Apple Silicon), so an empty folder is a mistake while a missing one is not.
if [ -d "$CURDIR/engines-nemochonk" ] && [ -z "$(ls -A "$CURDIR/engines-nemochonk")" ]; then
	echo "ERROR: $CURDIR/engines-nemochonk is empty" >&2
	exit 1
fi

rm -rf "$CURDIR/package"
mkdir -p "$CURDIR/package"

cp -avf "$CURDIR/strata" "$CURDIR/package/"
cp -avf "$CURDIR/run.sh" "$CURDIR/strata-engine" "$CURDIR/package/"
chmod +x "$CURDIR/package/run.sh" "$CURDIR/package/strata-engine"

# cp -a keeps the symlinks that the CUDA / ROCm library packages use.
cp -af "$CURDIR/engines" "$CURDIR/package/engines"
cp -af "$CURDIR/engines-hy4" "$CURDIR/package/engines-hy4"
cp -af "$CURDIR/engines-inkling" "$CURDIR/package/engines-inkling"
cp -af "$CURDIR/engines-glimmer" "$CURDIR/package/engines-glimmer"
# Upstream has no strata-nemochonk package for Intel SYCL, so this folder is not
# always there.
if [ -d "$CURDIR/engines-nemochonk" ]; then
	cp -af "$CURDIR/engines-nemochonk" "$CURDIR/package/engines-nemochonk"
fi
cp -af "$CURDIR/python" "$CURDIR/package/python"
cp -af "$CURDIR/strata-src" "$CURDIR/package/strata-src"

# Drop the make stamps and caches; they are not needed at run time.
find "$CURDIR/package" -name '.stamp-*' -type f -delete
find "$CURDIR/package/python" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true

# Fail the build, not the first request, if an engine cannot be started.
for e in "$CURDIR"/package/engines/*/; do
	if [ ! -x "${e}strata" ]; then
		echo "ERROR: ${e}strata is not executable" >&2
		exit 1
	fi
done
for e in "$CURDIR"/package/engines-hy4/*/; do
	if [ ! -x "${e}strata-hy4" ]; then
		echo "ERROR: ${e}strata-hy4 is not executable" >&2
		exit 1
	fi
done
for e in "$CURDIR"/package/engines-inkling/*/; do
	if [ ! -x "${e}strata-inkling" ]; then
		echo "ERROR: ${e}strata-inkling is not executable" >&2
		exit 1
	fi
done
# NemoChonk's engine is optional (no package on Intel SYCL), so this glob only
# matches when the folder was copied. A matching folder without an executable
# program is an error.
for e in "$CURDIR"/package/engines-nemochonk/*/; do
	[ -d "$e" ] || continue
	if [ ! -x "${e}strata-nemochonk" ]; then
		echo "ERROR: ${e}strata-nemochonk is not executable" >&2
		exit 1
	fi
done

for e in "$CURDIR"/package/engines-glimmer/*/; do
	[ -d "$e" ] || continue # an empty folder: the target has no Glimmer package
	if [ ! -x "${e}strata-glimmer" ]; then
		echo "ERROR: ${e}strata-glimmer is not executable" >&2
		exit 1
	fi
done

echo "Packaging completed successfully"
listing=("$CURDIR/package/" "$CURDIR/package/engines/" "$CURDIR/package/engines-hy4/" "$CURDIR/package/engines-inkling/" "$CURDIR/package/engines-glimmer/")
if [ -d "$CURDIR/package/engines-nemochonk" ]; then
	listing+=("$CURDIR/package/engines-nemochonk/")
fi
ls -liah "${listing[@]}"
