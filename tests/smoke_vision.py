"""Live vision smoke test against a running server (uses the user's config).

Sends a chat completion with an inline image and prints the reply + usage.
Requires vision.vision_model_name set and the key allowed (allow_vision).

    ~/exl2work/venv/bin/python tests/smoke_vision.py \
        --url http://127.0.0.1:5000 --key <API_KEY> [--image path.png]
"""
import argparse
import base64
import json
import pathlib
import urllib.request


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:5000")
    ap.add_argument("--key", default="")
    ap.add_argument("--image", default="")
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()

    if args.image:
        data = pathlib.Path(args.image).read_bytes()
        b64 = base64.b64encode(data).decode()
        url = f"data:image/png;base64,{b64}"
    else:
        # 1x1 red pixel PNG
        url = ("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ"
               "AAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")

    body = {
        "model": "default",
        "max_tokens": args.max_tokens,
        "stream": False,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Describe this image in one sentence."},
            {"type": "image_url", "image_url": {"url": url}},
        ]}],
    }
    req = urllib.request.Request(
        args.url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "x-api-key": args.key},
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            out = json.loads(resp.read())
        print(json.dumps(out, indent=2)[:2000])
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code}: {e.read().decode()[:1000]}")


if __name__ == "__main__":
    main()