"""Command-line client for the AuraSafe gateway.

    python scripts/aurasafe_client.py text "hello world"
    python scripts/aurasafe_client.py image path/to/photo.jpg
    python scripts/aurasafe_client.py video path/to/clip.mp4            # HTTP, whole file
    python scripts/aurasafe_client.py stream path/to/clip.webm          # WebSocket, blocks mid-upload
    python scripts/aurasafe_client.py health

Options: --url http://localhost:8000  --api-key KEY (or AURASAFE_API_KEY)  --region EU (demo override)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

import httpx
import websockets

CHUNK = 256 * 1024


def headers(args) -> dict:
    return {"X-API-Key": args.api_key} if args.api_key else {}


def show(resp: httpx.Response) -> int:
    try:
        print(json.dumps(resp.json(), indent=2))
    except ValueError:
        print(resp.status_code, resp.text)
    return 0 if resp.status_code == 200 else 1


def cmd_text(args) -> int:
    return show(httpx.post(f"{args.url}/v1/scan/text", json={"text": args.target, "region": args.region},
                           headers=headers(args), timeout=60))


def cmd_image(args) -> int:
    with open(args.target, "rb") as f:
        return show(httpx.post(f"{args.url}/v1/scan/image", files={"file": f},
                               data={"region": args.region} if args.region else None,
                               headers=headers(args), timeout=60))


def cmd_video(args) -> int:
    with open(args.target, "rb") as f:
        return show(httpx.post(f"{args.url}/v1/scan/video", files={"file": f},
                               data={"region": args.region} if args.region else None,
                               headers=headers(args), timeout=600))


async def cmd_stream(args) -> int:
    ws_url = args.url.replace("http", "ws", 1) + "/v1/ws/upload-stream"
    if args.api_key:
        ws_url += f"?api_key={args.api_key}"
    async with websockets.connect(ws_url, max_size=None) as ws:
        print(json.loads(await ws.recv()))
        await ws.send(json.dumps({"filename": os.path.basename(args.target), "region": args.region}))

        async def upload():
            with open(args.target, "rb") as f:
                while chunk := f.read(CHUNK):
                    await ws.send(chunk)
                    await asyncio.sleep(0.05)  # simulate a real upload
            await ws.send(json.dumps({"event": "eof"}))

        sender = asyncio.create_task(upload())
        final = None
        try:
            async for raw in ws:
                msg = json.loads(raw)
                print(msg)
                if msg.get("event") in ("complete", "blocked", "error"):
                    final = msg
        except websockets.exceptions.ConnectionClosed:
            pass
        sender.cancel()
        return 0 if final and final.get("event") == "complete" else 1


def cmd_health(args) -> int:
    return show(httpx.get(f"{args.url}/health/ready", timeout=10))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["text", "image", "video", "stream", "health"])
    p.add_argument("target", nargs="?", help="text, or a file path")
    p.add_argument("--url", default=os.getenv("AURASAFE_URL", "http://localhost:8000"))
    p.add_argument("--api-key", default=os.getenv("AURASAFE_API_KEY"))
    p.add_argument("--region", default=None)
    args = p.parse_args()
    if args.command != "health" and not args.target:
        p.error(f"{args.command} needs a target")
    if args.command == "stream":
        return asyncio.run(cmd_stream(args))
    return {"text": cmd_text, "image": cmd_image, "video": cmd_video, "health": cmd_health}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
