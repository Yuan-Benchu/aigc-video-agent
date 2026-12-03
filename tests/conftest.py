"""所有测试共用的设置。"""

import pytest

from app.storyboard import film


@pytest.fixture(autouse=True)
def plain_video_codec(monkeypatch):
    """测试里写视频一律用 mp4v：有的机器上 OpenCV 的 H.264 编码器会在进程退出时崩掉，让测试时过时不过。"""
    monkeypatch.setattr(film, "CODECS", film.PLAIN_CODECS)
