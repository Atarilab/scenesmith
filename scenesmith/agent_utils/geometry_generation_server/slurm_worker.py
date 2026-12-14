"""Remote side of SceneSmith's masked-image reconstruction protocol."""

import base64
import io
import os
import sys
import traceback

from pathlib import Path
from tempfile import TemporaryDirectory


def main() -> None:
    # Reserve stdout for response records, including when CUDA libraries print.
    with os.fdopen(os.dup(1), "wb") as stream:
        os.dup2(2, 1)
        import numpy as np
        from PIL import Image
        from sam3d_reconstruction import generate_3d_from_mask, load_reconstruction

        pipeline = load_reconstruction(
            Path.cwd(), Path(sys.argv[1]).expanduser().resolve(), accelerated=True
        )
        stream.write(b"READY\n")
        stream.flush()
        for line in sys.stdin.buffer:
            try:
                rgba = Image.open(io.BytesIO(base64.b64decode(line))).convert("RGBA")
                mask = np.asarray(rgba.getchannel("A")) > 0
                with TemporaryDirectory() as tmp:
                    output = Path(tmp) / "mesh.glb"
                    generate_3d_from_mask(
                        rgba.convert("RGB"), mask, pipeline, output, accelerated=True
                    )
                    stream.write(
                        b"GLB " + base64.b64encode(output.read_bytes()) + b"\n"
                    )
            except Exception:
                stream.write(
                    b"ERROR "
                    + base64.b64encode(traceback.format_exc().encode())
                    + b"\n"
                )
            stream.flush()


if __name__ == "__main__":
    main()
