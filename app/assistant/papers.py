"""稿子：助手写的剧本、分镜和别的文字稿。摆在聊天右边，助手能改，用户也能直接改，谁改的、改过几版都留着。

一份稿子一个文件：<目录>/<对话号>_<稿子号>.json，只存在本机。里面是一版一版的内容，只往后加，改坏了找得回来。
用户动手改过的稿子就锁上了：助手不能直接存，只能交一份改法（propose），用户点了同意（decide）才记成新的一版。
锁在这里，不在提示词里：大模型就算忘了规矩，也存不进来。

只有一种情况不加新版：用户在稿纸上接连改几个字，每停一下就存一次，都算他的同一版，不然翻旧版时全是只差一个字的。

稿子长什么样在 paper_shape.py，查毛病在 paper_checks.py，转成文字在 paper_text.py。外面用的名字都从这里拿。
"""

from __future__ import annotations

import re
import threading
import time
import uuid
from pathlib import Path

from app.assistant.paper_checks import check, facts
from app.assistant.paper_shape import PaperError, apply_changes, clean
from app.assistant.paper_text import changes_between, to_markdown, to_project_plan, to_text, what_changed
from app.evaluation.records import _when_free, read_json, write_json

__all__ = [
    "LockedPaper", "PaperError", "PaperStore", "StalePaper", "apply_changes", "check", "clean", "facts", "to_markdown", "to_project_plan", "to_text", "what_changed",
]


class StalePaper(ValueError):
    """他是照着旧的那版改的，这期间稿子又被改过。硬存下去会把新的盖掉。"""


class LockedPaper(ValueError):
    """用户动手改过的，助手不能直接改。"""


class PaperStore:
    """每个动作从读到写都锁着：用户在稿纸上改，助手在后台也在改，不锁会互相盖掉。"""

    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._lock = threading.RLock()

    def save(self, conversation_id: str, paper_type: str, content: dict, *, by: str, note: str = "", paper_id: str = "", base: int = 0) -> dict:
        """by 是 agent 或 user。paper_id 空就新开一份。和最后一版一个字不差的，不多记一版。

        base 是照着哪一次存的（revision）改的，这期间又被改过就不存，抛 StalePaper；0 是不查。
        不能只比第几版：人接连改几次算同一版，两个标签页都照着第 2 版改，后存的会把先存的盖掉，还找不回来。
        """
        content = clean(paper_type, content)
        with self._lock:
            paper = self._read(conversation_id, paper_id) if paper_id else self._blank(conversation_id, paper_type)
            if paper["type"] != paper_type:
                raise PaperError(f"{paper_id} 不是这一种稿子，存不进去。要新写一份就把稿子号留空")
            if base and base != _revision(paper):
                raise StalePaper("这份稿子刚被改过，先看最新的")
            versions = paper["versions"]
            if by == "agent" and _locked(paper):
                raise LockedPaper("这份稿子用户自己改过，要他点同意才能改")
            if versions and versions[-1]["content"] == content:
                return self._view(conversation_id, paper)
            paper.pop("proposal", None)  # 稿子变了，照着旧的写的改法就不算数了
            still_editing = by == "user" and versions and versions[-1]["by"] == "user"
            if still_editing:
                versions[-1] |= {"at": time.time(), "note": note or versions[-1]["note"], "content": content}
                self._write(conversation_id, paper)
            else:
                self._add(conversation_id, paper, content, by, note)
            return self._view(conversation_id, paper)

    def save_by_hand(self, conversation_id: str, paper_id: str, content: dict, base: int) -> dict:
        """用户在稿纸上改的。base 是他拿到的那份的 revision。"""
        with self._lock:
            paper = self._read(conversation_id, paper_id)
            return self.save(conversation_id, paper["type"], content, by="user", paper_id=paper_id, base=base or -1)

    def propose(self, conversation_id: str, paper_id: str, content: dict, *, note: str, base: int) -> dict:
        """助手想改用户改过的稿子：先放着，不动稿子。一份稿子只留最新的一个改法。"""
        with self._lock:
            paper = self._read(conversation_id, paper_id)
            if base != _revision(paper):
                raise StalePaper("这份稿子刚被改过，先看最新的")
            before, content = paper["versions"][-1]["content"], clean(paper["type"], content)
            if content == before:
                raise PaperError("和现在的稿子一个字不差，没有要改的")
            paper["proposal"] = {"id": uuid.uuid4().hex, "at": time.time(), "note": note, "content": content}
            write_json(self._path(conversation_id, paper_id), paper)  # 稿子没变，revision 不加
            return {
                "id": paper["proposal"]["id"], "paper_id": paper_id, "type": paper["type"], "title": before["title"], "note": note,
                "changes": changes_between(paper["type"], before, content),
            }

    def proposed(self, conversation_id: str, paper_id: str, proposal_id: str) -> dict:
        """照这个改法改完是什么样，给人先看全文。"""
        with self._lock:
            paper = self._read(conversation_id, paper_id)
            proposal = _proposal(paper, proposal_id)
            tried = {**paper, "versions": [*paper["versions"], {"n": len(paper["versions"]) + 1, "at": proposal["at"], "by": "agent", "note": proposal["note"], "content": proposal["content"]}]}
            return self._view(conversation_id, tried)

    def decide(self, conversation_id: str, paper_id: str, proposal_id: str, agreed: bool) -> dict:
        """用户点了同意或者不改。只有这一条路能把助手写的存进用户改过的稿子。"""
        with self._lock:
            paper = self._read(conversation_id, paper_id)
            proposal = _proposal(paper, proposal_id)
            del paper["proposal"]
            if agreed:
                self._add(conversation_id, paper, proposal["content"], "agent", proposal["note"])
            else:
                write_json(self._path(conversation_id, paper_id), paper)
            return self._view(conversation_id, paper)

    def get(self, conversation_id: str, paper_id: str, version: int = 0) -> dict:
        with self._lock:
            return self._view(conversation_id, self._read(conversation_id, paper_id), version)

    def list(self, conversation_id: str) -> list[dict]:
        with self._lock:
            papers = [read_json(path) for path in self._path(conversation_id).parent.glob(f"{conversation_id}_*.json")]
            papers.sort(key=lambda paper: paper["versions"][-1]["at"], reverse=True)
            views = [self._view(conversation_id, paper) for paper in papers]
        return [{name: value for name, value in view.items() if name != "content"} for view in views]

    def restore(self, conversation_id: str, paper_id: str, version: int, by: str) -> dict:
        """抄成新的一版，不退回去：退错了，刚才那版也还在。"""
        with self._lock:
            paper = self._read(conversation_id, paper_id)
            paper.pop("proposal", None)
            self._add(conversation_id, paper, _version(paper, version)["content"], by, f"换回第 {version} 版")
            return self._view(conversation_id, paper)

    def creation_files(self) -> list[Path]:
        """采纳统计只查本机留存的剧本和分镜，不读取便签、对话和附件。"""
        with self._lock:
            return [path for path in self._directory.glob("*.json")
                    if re.fullmatch(r"[0-9a-f]{32}_(script|storyboard)-[1-9][0-9]{0,4}", path.stem)]

    def delete_all(self, conversation_id: str) -> None:
        with self._lock:
            for left in self._path(conversation_id).parent.glob(f"{conversation_id}_*"):
                _when_free(left.unlink)

    def _path(self, conversation_id: str, paper_id: str = "note-1") -> Path:
        # 两个号都会从网址里来：只认自己起的那种写法，别的一律当成没有，免得被拿来拼出别处的路径
        if not re.fullmatch(r"[0-9a-f]{32}", conversation_id) or not re.fullmatch(r"(script|storyboard|note)-[1-9][0-9]{0,4}", paper_id):
            raise KeyError(paper_id)
        return self._directory / f"{conversation_id}_{paper_id}.json"

    def _read(self, conversation_id: str, paper_id: str) -> dict:
        path = self._path(conversation_id, paper_id)
        if not path.is_file():
            raise KeyError(paper_id)
        return read_json(path)

    def _blank(self, conversation_id: str, paper_type: str) -> dict:
        used = [int(path.stem.rpartition("-")[2]) for path in self._path(conversation_id).parent.glob(f"{conversation_id}_{paper_type}-*.json")]
        return {"id": f"{paper_type}-{max(used, default=0) + 1}", "type": paper_type, "versions": []}

    def _add(self, conversation_id: str, paper: dict, content: dict, by: str, note: str) -> None:
        paper["versions"].append({"n": len(paper["versions"]) + 1, "at": time.time(), "by": by, "note": note, "content": content})
        self._write(conversation_id, paper)

    def _write(self, conversation_id: str, paper: dict) -> None:
        paper["revision"] = paper.get("revision", max(len(paper["versions"]) - 1, 0)) + 1
        write_json(self._path(conversation_id, paper["id"]), paper)

    def _view(self, conversation_id: str, paper: dict, version: int = 0) -> dict:
        """毛病现查，不存：剧本改了，照着它写的分镜就可能对不上了。"""
        shown = _version(paper, version or len(paper["versions"]))
        content = shown["content"]
        return {
            "id": paper["id"], "type": paper["type"], "title": content["title"], "version": shown["n"], "revision": _revision(paper),
            "locked": _locked(paper), "proposal": (paper.get("proposal") or {}).get("id", ""),
            "versions": [{name: one[name] for name in ("n", "at", "by", "note")} for one in paper["versions"]],
            "content": content,
            "checks": check(paper["type"], content, self._script_of(conversation_id, content)),
            "facts": facts(paper["type"], content),
        }

    def _script_of(self, conversation_id: str, content: dict) -> dict | None:
        """分镜照着的那份剧本，最新的一版。没写照着哪份、或者那份不在，就不对着查。"""
        path = self._path(conversation_id, content["script_id"]) if content.get("script_id") else None
        return read_json(path)["versions"][-1]["content"] if path and path.is_file() else None


def _revision(paper: dict) -> int:
    """存过几次。每存一次加一，人接连改、没记成新版的也算。"""
    return paper.get("revision", len(paper["versions"]))


def _locked(paper: dict) -> bool:
    """用户动过手的。同意过一次助手的改法，下一次照样要问。"""
    return any(version["by"] == "user" for version in paper["versions"])


def _proposal(paper: dict, proposal_id: str) -> dict:
    proposal = paper.get("proposal")
    if not proposal or proposal["id"] != proposal_id:
        raise StalePaper("这个改法已经不算数了：稿子后来又改过，或者换了新的改法")
    return proposal


def _version(paper: dict, number: int) -> dict:
    if not 1 <= number <= len(paper["versions"]):
        raise KeyError(number)
    return paper["versions"][number - 1]
