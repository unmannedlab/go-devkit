#!/usr/bin/env bash
# Run from the checkout after uv build, with the devkit installed in the active environment.
set -euo pipefail
version=$(python -c 'from go_devkit import __version__; print(__version__)')
tag="v$version"
if [[ -n ${1:-} && $1 != "$tag" ]]; then
    echo "Requested tag $1 disagrees with package $tag" >&2
    exit 1
fi

assets="dist/$tag"
mkdir "$assets"
python examples/build_starter.py
starter="go-mini-starter-$version.zip"
cp "dist/great_outdoors_devkit-$version-py3-none-any.whl" \
   "dist/great_outdoors_devkit-$version.tar.gz" "dist/$starter" \
   samples/go-mini-v2.zip samples/go-calibration-v1.npz \
   examples/train_thermal.py examples/thermal_results.json \
   notebooks/01_thermal_labels.ipynb notebooks/02_calibration.ipynb \
   src/go_devkit/registry/calib_{2024,2025,refined}.yaml "$assets/"
cd "$assets"
unzip -tq "$starter"
unzip -p "$starter" calibration.html > calibration.html
test -s calibration.html
for file in *.whl *.ipynb *.npz go-mini-v2.zip; do
    unzip -p "$starter" "$file" | cmp "$file" -
done
for file in train_thermal.py thermal_results.json; do
    unzip -p "$starter" "examples/$file" | cmp "$file" -
    tar -xOf "great_outdoors_devkit-$version.tar.gz" "great_outdoors_devkit-$version/examples/$file" | cmp "$file" -
done
for file in sequences.yaml annotations.yaml annotation_ranges.json; do
    unzip -p ./*.whl "go_devkit/registry/$file" | cmp "../../src/go_devkit/registry/$file" -
done
for year in 2024 2025 refined; do
    unzip -p ./*.whl "go_devkit/registry/calib_$year.yaml" | cmp "calib_$year.yaml" -
done
sha256sum *.whl *.tar.gz *.zip *.ipynb *.npz *.yaml *.html *.py *.json > SHA256SUMS
sha256sum -c SHA256SUMS
for file in ../../src/go_devkit/registry/radar_rows/*.npz; do
    unzip -p ./*.whl "go_devkit/registry/radar_rows/$(basename "$file")" | cmp "$file" -
done
