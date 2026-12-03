# CIRLens

**See where a composed image retrieval model fails, and why.**

CIRLens runs a composed image retrieval (CIR) model on a benchmark and opens the results in your browser.
Besides the usual Recall@K, it probes every query to answer questions that Recall@K hides:

- **Image or text?** Does the query need both the reference image and the text, or does one of them alone find the target?
- **Does it read the text?** Does the target fall when two attribute words swap places ("red shirt, blue collar" → "blue shirt, red collar"), when one attribute is replaced, or when the words are shuffled?
- **Image plus text, or more?** Is the composed query just an image vector plus a text vector, or do the two interact?
- **Close calls.** Which queries are near-ties between the target and a wrong image?
- **Data issues.** Which wrong top-1 results nearly duplicate the target (likely false negatives)? How often does the model return the reference itself?
- **Slices.** Which kinds of text (negation, counting, spatial words, colors, ...) and which metadata groups fail most?
- **Per query.** Top-K results, every probe, Grad-CAM or occlusion maps of the reference and the target, word attributions, and a box to try another text. The model is loaded only when you ask for these.
- **Two models.** Which queries does one model get that the other misses, and which does every model miss?

It works with FashionIQ, CIRR and CIRCO out of the box, reads your own data from a JSONL file, and wraps your own model with three methods.

## Install

```bash
pip install -e ".[models]"     # from a clone; Python 3.9+
```

`pip install -e .` without `[models]` is enough to browse saved results without running a model.

## Try it in two minutes

A synthetic dataset of two-block images is included, so you can try everything without a download:

```bash
python examples/toy_dataset.py toy_data
cirlens run --dataset jsonl --data-root toy_data --model clip_sum --model-arg arch=ViT-B-32 --out runs/toy
cirlens serve runs            # open http://127.0.0.1:8765
```

## Standard benchmarks

| Dataset | `--dataset` | Expected layout under `--data-root` | Metric |
|---|---|---|---|
| FashionIQ | `fashioniq` | `captions/`, `image_splits/`, `images/` | R@K per category and their average |
| CIRR | `cirr` | `cirr/captions/`, `cirr/image_splits/`, `dev/`, `test1/`, `train/` | R@K and Recall<sub>subset</sub>, reference removed from its ranking |
| CIRCO | `circo` | `annotations/`, `COCO2017_unlabeled/` | mAP@K |

These are the layouts of the official releases (CIRCO as in SEARLE). Check a copy with `cirlens check`:

```bash
cirlens check --dataset cirr --data-root /data/CIRR --split val
```

Test splits whose targets are hidden can be browsed, but they have no metrics or target-based probes.

## Built-in models

| `--model` | What | Main arguments |
|---|---|---|
| `clip_sum` | Zero-shot baseline: normalized CLIP image + text embeddings | `arch` (any open_clip model), `weights` (`openai`, an open_clip tag or a checkpoint path), `text_weight` |
| `clip4cir` | CLIP4Cir: fine-tuned CLIP + Combiner | `arch`, `clip_weights`, `combiner_weights` (the authors' release) |

For example, with the CLIP4Cir release:

```bash
cirlens run --dataset fashioniq --data-root /data/FashionIQ --split val \
  --model clip4cir --model-arg arch=RN50x4 \
  --model-arg clip_weights=fiq_clip_RN50x4_fullft.pt \
  --model-arg combiner_weights=fiq_comb_RN50x4_fullft.pt \
  --out runs/fiq_clip4cir
```

Our port of the released RN50x4 checkpoints gives FashionIQ val R@10 / R@50 of 39.17 / 64.20 (dress), 44.55 / 65.51 (shirt) and 47.73 / 71.29 (toptee), an average of 43.82 / 67.00. On CIRR val it gives R@1 / R@5 / R@10 / R@50 of 45.42 / 78.45 / 87.90 / 97.68 and Recall<sub>subset</sub>@1 of 72.97. The FashionIQ averages are within about half a point of those that papers cite for CLIP4Cir.

## Your own dataset

Put your images in a folder with a `queries.jsonl` file, one query per line:

```json
{"id": "q1", "reference": "images/12.jpg", "text": "make the shirt red", "targets": ["images/45.jpg"],
 "meta": {"category": "shirt"}, "foils": {"swap": "images/46.jpg"}}
```

- Only `reference` and `text` are required. Image ids are paths relative to the folder.
- `meta` fields with a few distinct values become slices in the viewer.
- `foils` are optional named hard negatives, such as an image with the attributes swapped. The viewer reports how often each one beats the target.
- `partition` puts queries on separate galleries, as FashionIQ does with its categories.

An optional `dataset.json` sets the gallery, the metric and other options; see [cirlens/data/jsonl.py](cirlens/data/jsonl.py). Then:

```bash
cirlens run --dataset jsonl --data-root my_dataset --model clip_sum --out runs/mine
```

## Your own model

Subclass `CIRModel` and implement three methods. Every probe, map and live edit is built on them.

```python
from cirlens import CIRModel, register_model

@register_model("my_model")
class MyModel(CIRModel):
    def __init__(self, checkpoint, device=None, precision="fp32"):
        super().__init__(device, precision)
        ...                                   # load weights
        self.transform = ...                  # PIL image -> (C, H, W) tensor

    def encode_gallery(self, pixels):         # (B, C, H, W) -> (B, D)
        ...

    def encode_reference(self, pixels):       # -> whatever compose() needs (tensor or dict of tensors)
        ...

    def compose(self, ref_feats, texts):      # -> (B, D) composed queries
        ...

    def gradcam_layer(self, side):            # optional; without it the viewer uses occlusion maps
        ...
```

Pass the file with `--plugin` to both `cirlens run` and `cirlens serve`. [examples/custom_model.py](examples/custom_model.py) is a complete, runnable example.

## What the probes measure

| Probe | How | Caveat |
|---|---|---|
| `drop_text` | Rank again with an empty text | — |
| `blank_image` | Rank again with a gray image (the model's mean color) as the reference | A gray image is not "no image"; models never saw one in training |
| `shuffle` | Words in a random order (seeded) | Short texts may keep their meaning when shuffled |
| `swap` | Two different attribute words of one kind (colors, materials or patterns) trade places; coordinated pairs like "black and white" are skipped | English word lists; needs two attribute words, so only some queries qualify |
| `replace` | One attribute word becomes a contrasting one | The new word may still fit the target |
| `additivity` | Random pairs of queries are crossed into (R₁, m₂) and (R₂, m₁); the four embeddings split into a reference part, a text part and an interaction part | Describes the geometry of the query, not accuracy |
| `neighbors` | Cosine of the target to the wrong top-1 and to its nearest gallery image | Uses the model's own image embedding, so a "duplicate" is a duplicate for this model |
| `foils` | Scores of the dataset's named hard negatives | Only for datasets with `foils` |

Grad-CAM uses LayerCAM weights (per-location positive gradients). Plain Grad-CAM averages gradients over the map, and for CLIP's attention-pooled features those averages often cancel. Occlusion maps work for any model: they hide one window at a time with the mean color and record how much the score drops.

## Sharing results

`cirlens run` writes a *bundle*, a folder of JSON and NumPy files with ranks, scores, probe results and, unless you pass `--no-embeddings`, embeddings. Bundles contain no images. To view someone else's bundle, point the viewer to your own copy of the dataset:

```bash
cirlens serve shared_runs/ --data-root cirr=/data/CIRR --data-root fashioniq=/data/FashionIQ
```

Bundles record the paths of the dataset and of the model's weights on the machine that made them. Check them before you publish a bundle.

## Command line

```
cirlens run      rank a dataset with a model and compute the probes
cirlens serve    open the viewer on one or more bundle folders
cirlens check    validate a dataset's annotations and image files
cirlens info     list datasets, models and probes
```

`cirlens run --max-queries 200` makes a quick test run. `cirlens serve --no-models` never loads a model. The viewer listens on 127.0.0.1 by default.

## Development

```bash
pip install -e ".[models,dev]"
pytest
```

The tests use a tiny CPU model and the synthetic dataset, so they need no GPU or downloads.

## License

MIT. The CLIP4Cir Combiner follows the authors' MIT-licensed implementation.
