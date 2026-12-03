"""Command line: ``cirlens run``, ``cirlens serve``, ``cirlens check`` and ``cirlens info``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List


def _parse_kv(items: List[str], what: str) -> Dict:
    out = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"{what} must look like key=value, got {item!r}")
        k, v = item.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def _build_dataset(args):
    from .registry import get_dataset

    kwargs = _parse_kv(args.dataset_arg, "--dataset-arg")
    if args.split:
        kwargs["split"] = args.split
    return get_dataset(args.dataset)(args.data_root, **kwargs)


def cmd_run(args) -> None:
    from .analysis.runner import DEFAULT_PROBES, run
    from .registry import get_model, load_plugins

    load_plugins(args.plugin)
    dataset = _build_dataset(args)
    model_args = {}
    if args.model_config:
        model_args.update(json.loads(Path(args.model_config).read_text()))
    model_args.update(_parse_kv(args.model_arg, "--model-arg"))
    runtime = {"device": args.device, "precision": args.precision}
    model = get_model(args.model)(**model_args, **runtime)
    probes = DEFAULT_PROBES if args.probes == "all" else [p for p in args.probes.split(",") if p]
    run(dataset, model, args.out, model_spec={"name": args.model, "args": model_args,
                                             "plugins": [str(Path(p).resolve()) if Path(p).exists() else p
                                                         for p in args.plugin or []]},
        topk=args.topk, batch_size=args.batch_size, num_workers=args.workers, probes=probes,
        seed=args.seed, save_embeddings=not args.no_embeddings, name=args.name,
        max_queries=args.max_queries)


def cmd_check(args) -> None:
    from .registry import load_plugins

    load_plugins(args.plugin)
    dataset = _build_dataset(args)
    queries = dataset.queries()
    parts = dataset.partitions()
    print(f"{dataset.name}/{dataset.split}: {len(queries)} queries")
    for p in parts:
        nq = sum(q.partition == p.name for q in queries)
        print(f"  partition {p.name!r}: {nq} queries, gallery of {len(p.gallery)} images")
    problems = dataset.check()
    images = {q.reference for q in queries} | {t for q in queries for t in q.targets}
    for p in parts:
        images |= set(p.gallery)
    missing = [i for i in images if not Path(dataset.image_path(i)).exists()]
    print(f"  images referenced: {len(images)}, missing on disk: {len(missing)}")
    for m in missing[:5]:
        print(f"    missing: {dataset.image_path(m)}")
    for prob in problems:
        print(f"  problem: {prob}")
    if not problems and not missing:
        print("  ok")


def cmd_serve(args) -> None:
    import uvicorn

    from .server.app import create_app

    roots = _parse_kv(args.data_root, "--data-root")
    app = create_app(args.runs or ["runs"], data_roots={k: str(v) for k, v in roots.items()},
                     plugins=args.plugin, allow_models=not args.no_models, device=args.device)
    print(f"CIRLens on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


def cmd_info(args) -> None:
    from .analysis.runner import PROBES
    from .registry import dataset_names, load_plugins, model_names

    load_plugins(args.plugin)
    print("datasets:", ", ".join(sorted(dataset_names())))
    print("models:  ", ", ".join(sorted(model_names())))
    print("probes:")
    for k, v in PROBES.items():
        print(f"  {k:12} {v}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="cirlens", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def dataset_opts(p):
        p.add_argument("--dataset", required=True, help="fashioniq, cirr, circo, jsonl or a plugin's name")
        p.add_argument("--data-root", required=True, help="dataset folder")
        p.add_argument("--split", default=None, help="split (default: the loader's default)")
        p.add_argument("--dataset-arg", action="append", default=[], metavar="KEY=VALUE",
                       help="extra loader option, e.g. categories=dress")
        p.add_argument("--plugin", action="append", default=[], help="module or .py file with custom classes")

    p = sub.add_parser("run", help="rank a dataset with a model and compute the probes")
    dataset_opts(p)
    p.add_argument("--model", required=True, help="clip_sum, clip4cir or a plugin's name")
    p.add_argument("--model-arg", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--model-config", help="JSON file with model arguments")
    p.add_argument("--out", required=True, help="output bundle folder")
    p.add_argument("--name", help="display name of the run")
    p.add_argument("--topk", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--probes", default="all", help="comma-separated probe names, or 'all'")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--precision", default="fp32", choices=["fp32", "fp16", "bf16"])
    p.add_argument("--no-embeddings", action="store_true", help="do not store embeddings "
                   "(disables live text edits and the neighbor views)")
    p.add_argument("--max-queries", type=int, help="only the first N queries (for a quick test)")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("check", help="validate a dataset's annotations and image files")
    dataset_opts(p)
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("serve", help="open the viewer on one or more bundle folders")
    p.add_argument("runs", nargs="*", help="bundle folders or folders containing bundles (default: ./runs)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--data-root", action="append", default=[], metavar="DATASET=PATH",
                   help="where a dataset's images are on this machine, e.g. cirr=/data/CIRR")
    p.add_argument("--plugin", action="append", default=[])
    p.add_argument("--device", default=None, help="device for Grad-CAM and live edits")
    p.add_argument("--no-models", action="store_true", help="browse only; never load a model")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("info", help="list datasets, models and probes")
    p.add_argument("--plugin", action="append", default=[])
    p.set_defaults(func=cmd_info)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
