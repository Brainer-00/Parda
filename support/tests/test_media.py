"""Shared safe media IO used by all image CLI entrypoints and the UI."""
import numpy as np
import pytest

from parda.media import read_image, save_png


def test_novel_path_and_unicode_no_overwrite(tmp_path):
    target=tmp_path/"fixture"/"café.png"
    image=np.full((12,20,3),150,np.uint8)
    save_png(image,target)
    before=target.read_bytes()
    assert np.array_equal(read_image(target),image)
    with pytest.raises(FileExistsError):
        save_png(np.zeros_like(image),target)
    assert target.read_bytes()==before
    with pytest.raises(ValueError):
        save_png(image,tmp_path/"bad.jpg")
