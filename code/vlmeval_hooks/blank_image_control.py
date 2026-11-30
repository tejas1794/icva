"""Image-removal control (Section 4.1.1), as used in our VLMEvalKit wrapper.

Every input image is replaced by the same uniform gray 448x448 image, keeping the
prompt, the number of image slots and decoding identical. Mix it into any
evaluator class, e.g. `class Gemma4Blank(BlankImageMixin, Gemma4): pass`.
"""
import os
from PIL import Image

BLANK = os.environ.get("BLANK_IMAGE", "blank_gray_448.png")


def make_blank_image(path=BLANK, size=448, value=128):
    Image.new("RGB", (size, size), (value, value, value)).save(path)
    return path


class BlankImageMixin:
    def generate_inner(self, message, dataset=None):
        msg = [dict(m, value=BLANK) if m["type"] == "image" else m for m in message]
        return super().generate_inner(msg, dataset=dataset)
