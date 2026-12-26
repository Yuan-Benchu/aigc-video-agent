"""技能库：各种写法的技能卡都认得出、搜得到、读得了，坏的跳过去，读不到文件夹外面。卡片都是现写的假卡。不联网。"""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from app.assistant import library
from app.assistant.library import HEAD_BYTES, MAX_FILES, PART_CHARS, SkillLibrary


def put(folder: Path, front: str = "", body: str = "", **files: str) -> Path:
    """写一张假技能卡。front 是 --- 中间那几行，空的就不写这一段。"""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SKILL.md").write_text(f"---\n{front}\n---\n\n{body}" if front else body, encoding="utf-8")
    return folder


def add(folder: Path, name: str, text: str = "内容") -> None:
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def only(folder: Path) -> library.Skill:
    [skill] = SkillLibrary([folder]).pinned()
    return skill


# ---- 认卡片 ----

@pytest.mark.parametrize(("written", "about"), [
    ("description: 写吵架的台词", "写吵架的台词"),
    ('description: "写对白: 有\\"潜台词\\"的那种"', '写对白: 有"潜台词"的那种'),
    ("description: '写 it''s 这种'", "写 it's 这种"),
    ("description: >-\n  第一行\n  第二行\nlicense: MIT", "第一行 第二行"),
    ("description: |\n  第一行\n\n  - 第二行\nlicense: MIT", "第一行 - 第二行"),
    ("description:\n  换了行才写\n  还有一行", "换了行才写 还有一行"),
    ('description:\n  "换行又带引号"', "换行又带引号"),
    ("description: 写了一半\n  接着写", "写了一半 接着写"),
    ("# 留给自己的话\ndescription: 写开场\n# 又一句", "写开场"),
    ("metadata:\n  description: 这是别人的\ndescription: 这才是", "这才是"),
])
def test_every_way_of_writing_a_description_becomes_one_line(tmp_path, written, about):
    put(tmp_path / "card", f"name: quarrel\n{written}", "# 吵架\n")
    skill = only(tmp_path / "card")
    assert (skill.id, skill.title, skill.about) == ("quarrel", "吵架", about)


def test_a_card_without_a_description_uses_its_first_paragraph(tmp_path):
    put(tmp_path / "card", "name: plain", "# 标题\n\n> 教你写开场。\n\n后面的话")
    assert only(tmp_path / "card").about == "教你写开场。"


def test_a_card_with_no_front_at_all_is_called_by_its_folder(tmp_path):
    put(tmp_path / "opening", body="第一句话。\n")
    skill = only(tmp_path / "opening")
    assert (skill.id, skill.title, skill.about) == ("opening", "opening", "第一句话。")


def test_a_comment_inside_code_is_not_the_title(tmp_path):
    put(tmp_path / "card", "name: card", "```bash\n# 先装好\n```\n\n# 真标题\n")
    assert only(tmp_path / "card").title == "真标题"


def test_windows_line_ends_and_a_byte_order_mark_are_fine(tmp_path):
    (tmp_path / "SKILL.md").write_bytes("\ufeff---\r\nname: win\r\ndescription: 一行\r\n---\r\n# 标题\r\n".encode())
    skill = only(tmp_path)
    assert (skill.id, skill.title, skill.about) == ("win", "标题", "一行")


@pytest.mark.parametrize("shift", range(3))
def test_a_character_cut_in_half_at_the_end_of_the_head_does_no_harm(tmp_path, shift):
    put(tmp_path / "card", "name: long", "a" * shift + "长" * HEAD_BYTES)
    assert only(tmp_path / "card").id == "long"


def test_a_broken_card_is_skipped_and_logged(tmp_path, caplog):
    put(tmp_path / "good", "name: good")
    (tmp_path / "garbled").mkdir()
    (tmp_path / "garbled" / "SKILL.md").write_bytes(b"\xff\xfe\x00\x81")
    (tmp_path / "strange" / "SKILL.md").mkdir(parents=True)  # 名字对，却是个文件夹
    (tmp_path / "not-a-card").mkdir()
    with caplog.at_level(logging.WARNING, logger="aigc"):
        assert [skill.id for skill in SkillLibrary([tmp_path]).pinned()] == ["good"]
    assert "garbled" in caplog.text and "strange" in caplog.text and "not-a-card" not in caplog.text


# ---- 认文件夹 ----

def test_a_repository_its_skills_folder_and_a_single_card_all_work(tmp_path):
    put(tmp_path / "ours" / "skills" / "one", "name: one")
    put(tmp_path / "theirs" / "skills" / "two", "name: two")
    put(tmp_path / "lonely", "name: three")
    shelf = SkillLibrary([tmp_path / "ours" / "skills", tmp_path / "theirs", tmp_path / "lonely"])
    assert shelf.libraries == [{"name": "ours", "count": 1}, {"name": "theirs", "count": 1}, {"name": "lonely", "count": 1}]
    assert [skill.id for skill in shelf.pinned()] == ["one"]


def test_cards_inside_a_card_are_not_counted(tmp_path):
    put(put(tmp_path / "big", "name: big") / "skills" / "small", "name: small")
    assert SkillLibrary([tmp_path]).libraries[0]["count"] == 1


def test_a_missing_folder_leaves_the_others_working(tmp_path, caplog):
    put(tmp_path / "here" / "one", "name: one")
    shelf = SkillLibrary([tmp_path / "gone", tmp_path / "here"])
    assert shelf.libraries == [{"name": "gone", "count": 0}, {"name": "here", "count": 1}]
    assert shelf.pinned() == [] and shelf.search("one")
    assert "gone" in caplog.text


def test_no_folders_at_all_is_an_empty_library():
    shelf = SkillLibrary([])
    assert (shelf.libraries, shelf.pinned(), shelf.search("短剧")) == ([], [], [])


def test_the_same_name_belongs_to_whoever_came_first(tmp_path):
    put(tmp_path / "ours" / "a", "name: hook", "我们的")
    for folder in ("b", "c"):
        put(tmp_path / "theirs" / folder, "name: hook", f"他们的 {folder}")
    shelf = SkillLibrary([tmp_path / "ours", tmp_path / "theirs"])
    assert [skill.id for skill in shelf.search("hook")] == ["hook", "theirs/hook", "theirs/hook-2"]
    assert shelf.read("hook")["text"] == "我们的"
    assert shelf.read("theirs/hook-2")["text"] == "他们的 c"


def test_many_asking_at_once_scan_only_once(tmp_path, monkeypatch):
    put(tmp_path / "one", "name: one")
    scanned, real = [], library._cards_in
    monkeypatch.setattr(library, "_cards_in", lambda folder: scanned.append(folder) or real(folder))
    shelf = SkillLibrary([tmp_path])
    assert scanned == []  # 只是记下来，还没扫
    found = []
    threads = [threading.Thread(target=lambda: found.append(len(shelf.pinned()))) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert found == [1] * 8 and len(scanned) == 1


# ---- 搜 ----

def shelf_of(tmp_path: Path, **abouts: str) -> SkillLibrary:
    for name, about in abouts.items():
        put(tmp_path / "ours" / name, f"name: {name}\ndescription: {about}")
    return SkillLibrary([tmp_path / "ours"])


def ids(shelf: SkillLibrary, query: str, limit: int = 8) -> list[str]:
    return [skill.id for skill in shelf.search(query, limit)]


def test_a_word_in_the_title_beats_the_same_word_in_the_description(tmp_path):
    put(tmp_path / "a", "name: a\ndescription: 讲转场也讲别的", "# 剪辑")
    put(tmp_path / "b", "name: b\ndescription: 讲剪辑也讲别的", "# 转场")
    assert ids(SkillLibrary([tmp_path]), "转场") == ["b", "a"]


def test_our_own_library_comes_first_when_the_match_is_equal(tmp_path):
    put(tmp_path / "ours" / "z", "name: zed\ndescription: 写伏笔")
    put(tmp_path / "theirs" / "a", "name: abc\ndescription: 写伏笔")
    assert ids(SkillLibrary([tmp_path / "ours", tmp_path / "theirs"]), "伏笔") == ["zed", "abc"]


def test_half_a_word_counts_for_less_than_the_whole_word(tmp_path):
    shelf = shelf_of(tmp_path, face="人脸特写，眼神特写", goods="拍产品特写，还有布光、摆盘、背景这些事情怎么办")
    assert ids(shelf, "产品特写") == ["goods", "face"]


def test_english_words_are_matched_whole_and_in_any_case(tmp_path):
    shelf = shelf_of(tmp_path, talk="Dialogue and SUBTEXT", texture="text and textures")
    assert ids(shelf, "subtext Dialogue") == ["talk"]


@pytest.mark.parametrize("about", ["写短剧。Do NOT use for 打戏设计。", "写短剧，不用于打戏设计"])
def test_what_a_card_says_it_is_not_for_does_not_find_it(tmp_path, about):
    shelf = shelf_of(tmp_path, drama=about, fight="打戏设计")
    assert ids(shelf, "打戏") == ["fight"] and ids(shelf, "短剧") == ["drama"]


def test_the_limit_holds_and_nothing_found_is_an_empty_list(tmp_path):
    shelf = shelf_of(tmp_path, **{f"card{number}": "写短剧" for number in range(5)})
    assert len(ids(shelf, "短剧", limit=3)) == 3
    assert ids(shelf, "量子") == ids(shelf, "") == ids(shelf, "，。!") == []


# ---- 读 ----

@pytest.fixture
def card(tmp_path) -> Path:
    folder = put(tmp_path / "ours" / "card", "name: card\ndescription: 简介", "# 标题\n\n先看 [方法](references/methods.md)。\n")
    add(folder, "references/methods.md", "三个方法")
    add(folder, "references/deep/cases.md", "例子")
    add(folder, "data.json", "{}")
    return folder


def test_reading_a_card_gives_the_body_with_its_links_and_the_other_files(card):
    for chore in ("README.zh.md", "LICENSE.txt", "UPSTREAM.md", "agents/openai.yaml", "scripts/run.py", ".git/notes.md"):
        add(card, chore)
    assert SkillLibrary([card.parent]).read("card") == {
        "skill": "card", "title": "标题", "library": "ours", "file": "SKILL.md",
        "text": "# 标题\n\n先看 [方法](references/methods.md)。", "part": 1, "parts": 1,
        "files": ["references/methods.md", "references/deep/cases.md", "data.json"],
    }


@pytest.mark.parametrize("asked", ["references/methods.md", "./references/methods.md", "references\\methods.md", "methods.md", "Methods.MD"])
def test_a_file_can_be_asked_for_the_way_the_card_writes_it(card, asked):
    page = SkillLibrary([card.parent]).read("card", asked)
    assert (page["file"], page["text"]) == ("references/methods.md", "三个方法")
    assert "SKILL.md" in page["files"] and "references/methods.md" not in page["files"]


@pytest.mark.parametrize("asked", [
    "../secret.md", "../../secret.md", "references/../../secret.md", "..\\secret.md", "secret.md", "没有的.md", ".git/notes.md", " ", "\0",
])
def test_anything_outside_the_card_does_not_exist(card, asked):
    add(card.parent, "secret.md", "外面的")
    add(card, ".git/notes.md", "藏着的")
    with pytest.raises(KeyError):
        SkillLibrary([card.parent]).read("card", asked)


def test_an_absolute_path_does_not_exist_even_when_it_points_inside(card):
    with pytest.raises(KeyError):
        SkillLibrary([card.parent]).read("card", str(card / "data.json"))


def test_a_shortcut_leading_outside_does_not_exist(card, tmp_path):
    add(tmp_path / "outside", "secret.md", "外面的")
    link = card / "linked"
    if sys.platform == "win32":  # 目录联接不用管理员权限就能建，符号链接要
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(tmp_path / "outside")], check=True, capture_output=True)
    else:
        link.symlink_to(tmp_path / "outside", target_is_directory=True)
    shelf = SkillLibrary([card.parent])
    assert (link / "secret.md").is_file()
    assert not any("secret" in name for name in shelf.read("card")["files"])
    with pytest.raises(KeyError):
        shelf.read("card", "linked/secret.md")


def test_an_unknown_skill_says_so(card):
    with pytest.raises(KeyError, match="没有叫「nobody」的技能"):
        SkillLibrary([card.parent]).read("nobody")


def test_a_name_that_fits_two_files_asks_which_one(card):
    add(card, "other/methods.md")
    with pytest.raises(ValueError, match="other/methods.md、references/methods.md"):
        SkillLibrary([card.parent]).read("card", "methods.md")


def test_files_that_are_not_text_cannot_be_read(card):
    add(card, "run.py")
    (card / "broken.md").write_bytes(b"\xff\xfe\x00\x81")
    shelf = SkillLibrary([card.parent])
    with pytest.raises(ValueError, match="不是能读的文字文件"):
        shelf.read("card", "run.py")
    with pytest.raises(ValueError, match="坏了"):
        shelf.read("card", "broken.md")


@pytest.mark.parametrize("line", ["一段话。\n\n", "一行话。\n", "没有换行"])
def test_a_long_file_comes_in_parts_that_add_up(card, line):
    whole = line * (PART_CHARS * 5 // 2 // len(line))
    add(card, "long.md", whole)
    shelf = SkillLibrary([card.parent])
    pages = [shelf.read("card", "long.md", part) for part in (1, 2, 3)]
    assert "".join(page["text"] for page in pages) == whole
    assert all(page["parts"] == 3 and len(page["text"]) <= PART_CHARS for page in pages)
    assert pages[0]["text"].endswith(line)
    for part in (0, 4):
        with pytest.raises(ValueError, match="一共 3 段"):
            shelf.read("card", "long.md", part)


def test_only_the_first_forty_files_are_listed_articles_before_data(card):
    for number in range(MAX_FILES + 5):
        add(card, f"references/{number:02}.md")
    files = SkillLibrary([card.parent]).read("card")["files"]
    assert len(files) == MAX_FILES and "data.json" not in files
