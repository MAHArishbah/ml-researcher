"""A generated picture must reach the browser as exactly the bytes st.image would send for its file."""
import os
from pathlib import Path

import pytest
from PIL import Image
from streamlit.elements.lib import image_utils
from streamlit.elements.lib.layout_utils import LayoutConfig

from ml_researcher import imagegen


def _sent(image) -> tuple:
    data = Path(image).read_bytes() if isinstance(image, str) else image
    fmt = image_utils._validate_image_format_string(data, "auto")
    return fmt, image_utils._ensure_image_size_and_format(data, LayoutConfig(width="content"), fmt)


@pytest.mark.parametrize("mode, name, size", [
    ("RGB", "a.png", (1408, 768)), ("RGBA", "b.png", (300, 200)), ("L", "c.png", (300, 200)),
    ("RGB", "d.jpg", (300, 200)), ("RGB", "wide.png", (2000, 500))])
def test_same_bytes_as_streamlit(tmp_path, mode, name, size):
    p = str(tmp_path / name)
    Image.effect_noise(size, 60).convert(mode).save(p)
    assert _sent(imagegen.for_display(p)) == _sent(p)


def test_converted_once_until_the_file_changes(tmp_path):
    p = tmp_path / "a.png"
    Image.new("RGB", (50, 50), "red").save(p)
    first = imagegen.for_display(str(p))
    assert isinstance(first, bytes) and imagegen.for_display(str(p)) is first
    Image.new("RGB", (50, 50), "blue").save(p)
    os.utime(p, ns=(1, 1))
    assert imagegen.for_display(str(p)) != first


def test_unreadable_file_is_left_to_streamlit(tmp_path):
    p = tmp_path / "broken.png"
    p.write_bytes(b"not a picture")
    assert imagegen.for_display(str(p)) == str(p)
    assert imagegen.for_display(str(tmp_path / "gone.png")) == str(tmp_path / "gone.png")
