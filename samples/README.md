# GO-Mini v2

The archive contains six April 2024 and six January 2025 training examples.
Each includes RGB and thermal imagery, an RGB mask, projected and refined
thermal masks, and short and long captions. The original labels are sparse GO
IDs. The Python loader maps them to contiguous GO23 indices.

[The selection](../examples/mini_pairs.csv) uses unique timestamps within
10 ms in the same training session. Images were reviewed side by side for scene
correspondence and variety. The two cameras have different viewpoints. Avoid
pixel-wise comparison of RGB and thermal imagery without registration.

## Rebuild

From an editable devkit checkout with the four original v2 ZIPs in
`/path/to/data/annotations_v2` or `/path/to/data/annotations`, run

```bash
python examples/build_mini.py /path/to/data --out /tmp/go-mini-v2.zip
sha256sum /tmp/go-mini-v2.zip
```

Expected size is 7,489,093 bytes. The SHA-256 digest is
`d708cbe9b5e0c98ee99ea3093560349d5323fe9c36956d1f05001919a0e8216b`.
The builder verifies the source hashes, training sessions and time differences.
The archive contains a manifest with the original timestamps in nanoseconds,
session IDs, source archives and individual file sizes and checksums. Paths
under each annotation directory preserve the source split and filename.

## Attribution

The examples are selected from [The Great Outdoors dataset](https://unmannedlab.org/the-great-outdoors-dataset/),
Peng Jiang et al., Texas A&M University and DEVCOM Army Research Laboratory,
[IEEE IV 2026](https://doi.org/10.1109/IV66570.2026.11623979).
The images, masks and captions are unchanged and distributed under
[CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/).
The devkit code uses the [Apache 2.0 license](../LICENSE).

## Build the starter bundle

From the repository root, run `uv build` and then
`uv run python examples/build_starter.py`. The ZIP under `dist/` includes the
wheel, sample archive, notebook, attribution and a ready-to-open gallery.
The wheel itself excludes all sample images. Before publishing the v0.2.0 tag,
verify that the release commit includes this directory and the notebook.
After publishing, test an empty-cache wheel install and Colab run against that tag.
