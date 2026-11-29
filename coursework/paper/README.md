# Course report source

`main.tex` uses the supplied CVPR author kit in final mode. `cvpr.sty`,
`preamble.tex`, and `ieeenat_fullname.bst` are the supplied kit files.
The available data and scoring records were used for all figures. The score
screenshot is the original user-provided PNG from the post-deadline submission.

Replace the blank values in the `\author` block and compile from this directory
with `tectonic main.tex` or `latexmk -pdf main.tex`. The course PDF is named
`report.pdf`. All needed rendered figures are in `figures/`.

To reproduce figures, run `make_figures.py` from a workspace with the
project's identity benchmark, embedding, and release caches, the Kaggle images, and the existing FP32 Pascal environment. The default rebuilds the metadata and evaluation
plots from the recorded data and reuses the rendered match panels in
`figures/`. Add `--refresh-match-panels` to regenerate the overlays with the
pinned models and cached keypoints.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PROJECT/artifacts/embedding_benchmark/deps" \
  "$PYTHON" coursework/paper/make_figures.py --project "$PROJECT" --raw "$RAW"
```
