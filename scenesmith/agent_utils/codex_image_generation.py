"""Use the signed-in Codex client's built-in image generation tool."""

import base64
import io

from pathlib import Path

from PIL import Image, ImageOps

from scenesmith.agent_utils.codex_session import open_codex_session


def generate_codex_image(
    model: str,
    prompt: str,
    output_path: Path,
    size: str,
    reference_image_path: Path | None = None,
) -> None:
    """Run one image request through the user's ChatGPT login."""
    dimensions = tuple(int(axis) for axis in size.lower().split("x"))
    width, height = dimensions
    content = [
        {
            "type": "text",
            "text": f"Create one image composed for {width} x {height} pixels.\n\n{prompt}",
        }
    ]
    if reference_image_path is not None:
        content.append(
            {
                "type": "localImage",
                "path": str(reference_image_path.resolve(strict=True)),
            }
        )

    with open_codex_session(image_generation=True) as (session, workdir):
        thread = session.start_thread(
            model,
            workdir,
            "Use the built-in image_gen tool exactly once. Treat the prompt as "
            "visual requirements. When a reference image is attached, edit it "
            "using the built-in tool. Finish after generating one image.",
        )
        session.request("turn/start", {"threadId": thread, "input": content})
        item = _read_image(session)

    saved_path = item.get("savedPath")
    if saved_path and Path(saved_path).is_file():
        data = Path(saved_path).read_bytes()
    elif item.get("result"):
        data = base64.b64decode(item["result"])
    else:
        raise RuntimeError("Codex completed image generation without a readable image.")

    # The built-in tool chooses native dimensions. Fit the image without stretching
    # or cropping the object, so it remains suitable for segmentation.
    with Image.open(io.BytesIO(data)) as generated:
        image = generated.convert("RGB")
        if image.size != dimensions:
            image = ImageOps.pad(
                image,
                dimensions,
                Image.Resampling.LANCZOS,
                color=image.getpixel((0, 0)),
            )
        image.save(output_path, format="PNG")


def _read_image(session) -> dict:
    while True:
        message = session.receive()
        method = message.get("method")
        params = message.get("params", {})
        if method == "item/completed":
            item = params["item"]
            if item.get("type") != "imageGeneration":
                continue
            if item.get("status") == "completed":
                return item
            if (item.get("failure") or {}).get("type") == "usageLimitExceeded":
                raise RuntimeError(
                    "The ChatGPT plan's image generation limit was reached."
                )
        elif method == "model/rerouted":
            raise RuntimeError("Codex rerouted the image generation request.")
        elif method == "turn/completed":
            error = params["turn"].get("error") or {}
            raise RuntimeError(
                error.get("message") or "Codex returned no generated image."
            )
