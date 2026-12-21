"""Command-line interface: ``perceptra-seg segment-box`` and ``perceptra-seg serve``."""

import argparse
import sys
from pathlib import Path


def segment_box_command(args: argparse.Namespace) -> None:
    from perceptra_seg import Segmentor

    with Segmentor(model=args.model, backend=args.backend, device=args.device) as segmentor:
        result = segmentor.segment_from_box(
            image=args.image, box=tuple(map(int, args.box)), output_formats=["png"]
        )

    if args.out:
        Path(args.out).write_bytes(result.png_bytes)
        print(f"Saved mask to {args.out}")
    print(f"Score: {result.score:.3f}, Area: {result.area} pixels")
    print(f"Latency: {result.latency_ms:.1f}ms")


def serve_command(args: argparse.Namespace) -> None:
    import uvicorn

    from perceptra_seg.config import load_config
    from perceptra_seg.server.main import create_app

    config = load_config(args.config)
    uvicorn.run(
        create_app(config),
        host=config.server.host,
        port=config.server.port,
        workers=config.server.workers,
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="perceptra-seg", description="Segmentation with SAM v1/v2/v3")
    subparsers = parser.add_subparsers(dest="command", help="Command to execute")

    box_parser = subparsers.add_parser("segment-box", help="Segment the object inside a bounding box")
    box_parser.add_argument("--image", required=True, help="Input image path or URL")
    box_parser.add_argument(
        "--box", required=True, nargs=4, metavar=("X1", "Y1", "X2", "Y2"), help="Bounding box in pixels"
    )
    box_parser.add_argument("--out", help="Where to write the mask as a PNG")
    box_parser.add_argument("--backend", default="torch", choices=["torch"])
    box_parser.add_argument("--model", default="sam_v1", choices=["sam_v1", "sam_v2", "sam_v3"])
    box_parser.add_argument("--device", default="cuda")

    serve_parser = subparsers.add_parser("serve", help="Start the REST server")
    serve_parser.add_argument("--config", help="Path to config.yaml (default: $SEGMENTOR_CONFIG)")

    args = parser.parse_args()
    if args.command == "segment-box":
        segment_box_command(args)
    elif args.command == "serve":
        serve_command(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
