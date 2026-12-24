"""LibTV 上的生视频型号：可灵 4.5、万相 3.0、HappyWan、MiniMax H3，按积分收。

平台后端自己去调 LibTV 的工具（连接和授权在 app/connect/libtv.py），人一直待在我们的页面上。
这里管三件事：把任务交上去，查它做到哪一步，把原片取回来。一条视频依次调这几个工具：

- 找项目：target_project 看记住的那个还在不在；没有就 list_projects 找，再没有才 create_project。
- 有首帧图：upload_ticket 拿地址，把原始字节 PUT 上去，upload_complete，再用 upload_media 放进项目。
- 提交：create_node（run=true），一分钟内回任务号。只有这一步扣积分。
- 查：task_status；做完了用 read_node 拿原片地址，原字节下载，不转码。

提交不用 generate_video：它要等到出片才回音（见过 11 分钟），中途断线就不知道交没交成。

同一条任务绝不扣两次：节点的名字和 idempotencyKey 都用平台的任务号，不管哪一层重来，LibTV 都认得是同一条。
断线、平台重启以后，也是凭这个名字去项目里把它找回来（look_again）。

三个参数每次都写明，不靠它的默认值：
- count：一次出几条，按条扣积分。只要 1 条。
- 万相和 HappyWan 的 enableSound：默认带声音。
- 万相的 extendPrompt：默认自动改写提示词，出来的东西就和你写的对不上了。
"""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from app.connect.libtv import CallUncertain, LibTV, NotConnected, NotSent, ToolFailed
from app.providers.base import (
    GenerationRequest,
    ParamField,
    ProviderError,
    QueryOutcome,
    RemoteState,
    SubmitOutcome,
    SubmitUncertainError,
)
from app.providers.http_support import (
    ASYNC_CALL_TIMEOUT_SECONDS,
    SYNC_IMAGE_TIMEOUT_SECONDS,
    DownloadFailed,
    download_bytes,
    error_preview,
    extension_from_url,
    new_client,
)
from app.tasks.models import Capability, ErrorKind

PROJECT_NAME = "泡泡片场"
CONNECT_FIRST = "先连接 LibTV"
DEFAULT_SECONDS = 5
REASON_CHARACTERS = 500  # 受限的时候，LibTV 的原话里会带处理的网址，别截断
MIN_PART_BYTES = 5 * 1024 * 1024  # LibTV 规定一个分片最少这么大
BUSY_WAITS_SECONDS = (3.0, 6.0, 12.0, 24.0)  # 它正忙，隔多久再来。写一次最长见过 57 秒
REVIEW_WAITS_SECONDS = (5.0, 10.0, 20.0, 30.0, 60.0)  # 首帧图在审核，隔多久再问
LOOK_WAITS_SECONDS = (5.0, 20.0, 40.0)  # 提交没回音，隔多久去项目里看一眼

# 同一个项目同时只能写一处，撞上了会整个退回来，什么都没做。请求太频繁（429）也是在门口就退回来
BUSY_CODES = ("PROJECT_WRITE_BUSY", "REVISION_CONFLICT", "REVISION_MISMATCH", "HTTP 429")
TIMED_OUT = (ErrorKind.PROVIDER, "LibTV 那边超时了")
REFUSED = (ErrorKind.PROGRAM, "LibTV 没接受这次请求")
# LibTV 的原话里有哪个词 →（失败大类，给人看的说明）。从上往下，先配上的算数。
# 工具报错写的是大写的错误码，生成失败多半是一句中文，所以两种都认
FAILURE_WORDS: tuple[tuple[tuple[str, ...], ErrorKind, str], ...] = (
    (("INSUFFICIENT_CREDITS", "积分不足", "积分不够", "余额不足"), ErrorKind.PROVIDER, "LibTV 的积分不够，没有生成"),
    (("COMMERCIAL_BLOCKED",), ErrorKind.PROVIDER, "LibTV 限制了这个账号，没有生成"),
    (("RUNTIME_ADMISSION_DISABLED",), ErrorKind.PROVIDER, "LibTV 现在不接新的生成"),
    (("REVIEW_REJECTED", "POLICY_VIOLATION", "审核", "版权"), ErrorKind.PROMPT, "没过 LibTV 的内容审核"),
    (BUSY_CODES, ErrorKind.PROVIDER, "LibTV 一直在忙，没轮到，没扣积分"),
    (("TIMEOUT", "超时"), *TIMED_OUT),
    (("VALIDATION_FAILED", "INVALID_ARGUMENT"), ErrorKind.PROGRAM, "LibTV 说这一条写得不对，没收，没扣积分"),
)
TOOL_ERROR_PREFIX = re.compile(r"^Error executing tool \w+:\s*")


@dataclass(frozen=True)
class LibTVModel:
    """LibTV 上的一个型号。除了价格，都是它的 get_model 返回的，清晰度的大小写也照它的写。"""

    name: str  # 本平台的型号编号
    title: str
    model: str  # LibTV 里的型号名
    credits_per_second: dict[str, int]  # 清晰度 → 每秒几积分。便宜的写前面，页面默认选第一个
    seconds: range  # 一次能出几秒
    ratios: tuple[str, ...]
    prompt_limit: int  # 提示词最多多少字
    sound: str  # 有没有声音、能不能关，给人看的
    ratio_name: str = "ratio"  # 文生时「画面比例」这个参数叫什么
    always: dict = field(default_factory=dict)  # 每次都写明的参数
    with_first_frame: dict = field(default_factory=dict)  # 有首帧图时多写的参数


# 价格：LibTV 的工具不返回价格，出片后也不说实际扣了多少。这是 2026-12-24 它网页上「生成」按钮的数，会跟着活动变。
# 可灵只接 4.5，别的可灵型号和 Vidu 不接
KLING_4_5 = LibTVModel(
    name="libtv-kling-4-5",
    title="可灵 4.5 Preview",
    model="kling-v4-5",
    credits_per_second={"480p": 12, "1080p": 40},
    seconds=range(3, 46),
    ratios=("16:9", "9:16", "1:1", "4:3", "3:4", "21:9"),
    prompt_limit=22_000,
    sound="自带声音，关不掉",
)
WAN_3 = LibTVModel(
    name="libtv-wan-3",
    title="万相 3.0",
    model="wanx3.0",
    credits_per_second={"480P": 4, "720P": 8, "1080P": 16},
    seconds=range(2, 31),
    ratios=("16:9", "9:16", "1:1", "4:3", "3:4"),
    prompt_limit=20_000,
    sound="不带声音",
    always={"enableSound": "off", "extendPrompt": 0},
    with_first_frame={"ratio": "adaptive"},
)
HAPPY_WAN = LibTVModel(
    name="libtv-happywan",
    title="HappyWan",
    model="happywan",
    credits_per_second={"480P": 9, "720P": 16, "1080P": 36},  # 720P 那天打折，每秒 15.8，进成整数
    seconds=range(2, 46),
    ratios=("16:9", "9:16", "1:1", "4:3", "3:4", "21:9"),
    prompt_limit=25_000,
    sound="不带声音",
    always={"enableSound": "off"},
    with_first_frame={"ratio": "adaptive"},
)
MINIMAX_H3 = LibTVModel(
    name="libtv-minimax-h3",
    title="MiniMax H3",
    model="MiniMax-Hailuo-H3",
    credits_per_second={"768P": 14, "2K": 22},
    seconds=range(5, 16),
    ratios=("16:9", "9:16", "1:1", "4:3", "3:4", "21:9"),
    prompt_limit=2_000,
    sound="自带声音，关不掉",
    ratio_name="ratio_t2v",
)
LIBTV_MODELS = (KLING_4_5, WAN_3, HAPPY_WAN, MINIMAX_H3)


def _sort_out(words: str, otherwise: tuple[ErrorKind, str] | None) -> tuple[ErrorKind, str] | None:
    return next(
        ((kind, meaning) for marks, kind, meaning in FAILURE_WORDS if any(mark in words for mark in marks)),
        otherwise,
    )


def _said_no(words: str) -> bool:
    """它明说没收。只认大写的错误码，不认中文：「等审核结果时断线了」里也有「审核」两个字，可那是说不准，不是没收。"""
    return any(
        mark.isascii() and mark in words
        for marks, kind, meaning in FAILURE_WORDS if (kind, meaning) != TIMED_OUT
        for mark in marks
    )


def _refused(words: str, *, retryable: bool = False) -> ProviderError:
    """LibTV 不肯做。原话一起带上，分类分错了也看得出来。"""
    words = TOOL_ERROR_PREFIX.sub("", words)
    kind, meaning = _sort_out(words, (ErrorKind.PROVIDER, "LibTV 出错了") if retryable else REFUSED)
    return ProviderError(kind, f"{meaning}：{words[:REASON_CHARACTERS]}", retryable=retryable)


def _explain(error: NotConnected | CallUncertain | ToolFailed) -> ProviderError:
    """连接那边抛出来的几种错，换成任务系统认得的。"""
    if isinstance(error, NotConnected):
        return ProviderError(ErrorKind.PROVIDER, f"{CONNECT_FIRST}：{error}", retryable=False)  # 要人去连一下，不是程序坏了
    if isinstance(error, CallUncertain):
        return ProviderError(ErrorKind.NETWORK, f"LibTV 没有回音：{error}", retryable=True)
    if isinstance(error, NotSent):
        return ProviderError(ErrorKind.NETWORK, str(error), retryable=True)
    return _refused(str(error), retryable=error.retryable)


def _part(reply: dict, *names: str) -> dict:
    """一层层往里取，取不到就回空字典。对方的返回不能默认可信。"""
    for name in names:
        reply = reply.get(name)
        if not isinstance(reply, dict):
            return {}
    return reply


def _dicts(value: object) -> list[dict]:
    """该是一列对象的地方。不是列表，或者里面混了别的，都不算。"""
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _is_address(value: object) -> bool:
    return isinstance(value, str) and value.startswith(("https://", "http://"))


def _must_have(reply: dict, name: str) -> str:
    """提交之前那几步要用的一项。缺了就没法往下走，这时候还没交，没扣积分。"""
    value = reply.get(name)
    if not isinstance(value, str) or not value or (name == "url" and not _is_address(value)):
        raise ProviderError(
            ErrorKind.PROVIDER,
            f"LibTV 的返回和以前不一样，找不到 {name}。没有提交，没扣积分。平台的程序要跟着改",
            retryable=False,
        )
    return value


class Studio:
    """LibTV 里名叫「泡泡片场」的项目。平台交上去的图和视频都放在它里面，不碰用户别的项目。

    几个型号共用一个 Studio：同一个项目同时只能写一处，写的时候要排队。
    """

    def __init__(
        self,
        libtv: LibTV | None,
        project_file: Path,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._libtv = libtv
        self._project_file = project_file  # 记着项目编号，重启以后接着用同一个
        self._transport = transport
        self._sleep = sleep
        self._writing = asyncio.Lock()
        self._finding_project = asyncio.Lock()

    @property
    def connected(self) -> bool:
        return self._libtv is not None and self._libtv.connected

    async def ask(self, tool: str, arguments: dict, *, writes: bool = False) -> dict:
        """不扣积分的调用。没回音、对方一时出错都算「可以重来」：任务系统会把整个提交从头走一遍。"""
        if not self.connected:
            raise ProviderError(ErrorKind.PROVIDER, CONNECT_FIRST, retryable=False)
        try:
            return await (self._write if writes else self._libtv.call)(tool, arguments)
        except (NotConnected, CallUncertain, ToolFailed) as error:
            raise _explain(error) from error

    async def _write(self, tool: str, arguments: dict) -> dict:
        """往项目里写，一次一件。它正忙、退回来的，等一等拿同样的内容、同一个 idempotencyKey 再来。

        退回来就是没做，LibTV 的说明也是让这样再来，所以不会多出一条。别的错一律不在这里重来。
        """
        async with self._writing:
            for wait_seconds in BUSY_WAITS_SECONDS:
                try:
                    return await self._libtv.call(tool, arguments)
                except ToolFailed as error:
                    if not any(code in str(error) for code in BUSY_CODES):
                        raise
                await self._sleep(wait_seconds)
            return await self._libtv.call(tool, arguments)

    async def project_id(self) -> str:
        """找到「泡泡片场」，没有就建一个。加锁是怕两条任务同时来，建出两个同名的。"""
        async with self._finding_project:
            remembered = self._remembered_project()
            if remembered and await self._still_ours(remembered):
                return remembered
            project_id = await self._find_project() or await self._create_project()
            self._project_file.parent.mkdir(parents=True, exist_ok=True)
            self._project_file.write_text(json.dumps({"project_id": project_id}), encoding="utf-8")
            return project_id

    def _remembered_project(self) -> str:
        try:
            return json.loads(self._project_file.read_text(encoding="utf-8"))["project_id"]
        except (OSError, ValueError, KeyError, TypeError):
            return ""  # 没记过，或者文件坏了：重新按名字找，不用报错

    async def _still_ours(self, project_id: str) -> bool:
        """用户可能在 LibTV 里删了它，也可能换了账号。"""
        try:
            return (await self.ask("target_project", {"projectId": project_id})).get("canEdit") is not False
        except ProviderError as error:
            if error.retryable:
                raise  # 一时没回音不等于项目没了，别急着再建一个
            return False

    async def _find_project(self) -> str:
        listed = await self.ask("list_projects", {"name": PROJECT_NAME, "pageSize": 100})
        projects = _dicts(_part(listed, "data").get("projectMetaList"))
        return next((uuid for item in projects if item.get("name") == PROJECT_NAME and isinstance(uuid := item.get("uuid"), str)), "")

    async def _create_project(self) -> str:
        created = await self.ask(
            "create_project",
            {
                "name": PROJECT_NAME,
                "description": "泡泡片场平台自动建的。在平台网页上生成的视频都放在这里",
                "idempotencyKey": f"paopao-project-{uuid.uuid4().hex}",
            },
        )
        return _must_have(created, "projectId")

    async def add_image(self, project_id: str, image_path: str) -> str:
        """把首帧图放进项目，回图片节点的编号。这几步都不扣积分，断在哪一步都能从头再传。"""
        path = Path(image_path)
        content = path.read_bytes()
        ticket = await self.ask(
            "upload_ticket",
            {
                "file_name": f"first_frame{path.suffix}",
                "file_size": len(content),
                "part_size": max(len(content), MIN_PART_BYTES),  # 不小于文件大小，就只有一个分片
                "projectId": project_id,
            },
        )
        parts = _dicts(ticket.get("parts")) or [{}]
        await self._put(_must_have(parts[0], "url"), content)
        uploaded = await self.ask(
            "upload_complete",
            {"path": _must_have(ticket, "path"), "upload_id": _must_have(ticket, "uploadId")},
        )
        arguments = {
            "projectId": project_id,
            "name": f"首帧图 {path.stem[:8]}",
            "mediaType": "image",
            "fileRef": _must_have(uploaded, "file_ref"),
            "idempotencyKey": f"paopao-image-{uuid.uuid4().hex}",
        }
        for wait_seconds in (*REVIEW_WAITS_SECONDS, None):
            media = await self.ask("upload_media", arguments, writes=True)
            if media.get("status") == "completed":
                return _must_have(media, "nodeId")
            if media.get("status") != "review_pending":
                raise _refused_image(media)
            if wait_seconds is not None:
                await self._sleep(wait_seconds)  # 还在审核：拿同样的内容再问，不用重传
        raise ProviderError(
            ErrorKind.PROVIDER, "首帧图还在等 LibTV 审核。没有提交，没扣积分，过几分钟再点一次", retryable=False
        )

    async def _put(self, url: str, content: bytes) -> None:
        """照签名地址传原始字节。不能带 Content-Type 之类的头，多一个头签名就对不上。"""
        async with new_client(self._transport, SYNC_IMAGE_TIMEOUT_SECONDS) as client:
            try:
                response = await client.put(url, content=content)
            except httpx.TransportError as error:
                raise ProviderError(ErrorKind.NETWORK, f"首帧图没传上去：{error!r}", retryable=True) from error
        if response.status_code != 200:
            raise ProviderError(
                ErrorKind.PROVIDER,
                f"首帧图没传上去（HTTP {response.status_code}）：{error_preview(response)}",
                retryable=response.status_code >= 500,
            )

    async def start(self, arguments: dict) -> tuple[str, str]:
        """交一条视频，回（视频节点，任务号）。只有这一步扣积分，所以除了连都没连上，都不让任务系统再交一次。"""
        try:
            reply = await self._write("create_node", arguments)
        except (NotConnected, NotSent) as error:
            raise _explain(error) from error  # 工具肯定没跑
        except CallUncertain as error:
            return await self._look_for(arguments, f"LibTV 没有回音：{error}")
        except ToolFailed as error:
            if _said_no(str(error)):
                raise _refused(str(error)) from error  # 说清了为什么不收，就是没交成
            # 只说超时、出错，或者是没见过的说法：不能当成没交成，先去看一眼
            unsure = error.retryable or _sort_out(str(error), None) == TIMED_OUT
            return await self._look_for(arguments, f"LibTV 出错了：{error}", None if unsure else _refused(str(error)))

        node_id = _part(reply, "operationResult").get("subjectNodeId")
        task_id = reply.get("task_id")
        if isinstance(task_id, str) and task_id and not task_id.startswith("cop_"):  # cop_ 只是「画布改好了」的回执
            return node_id if isinstance(node_id, str) and node_id else arguments["name"], task_id  # 没给节点编号，用名字也找得到
        if reply.get("ok") is False:  # 节点建好了，生成没被接下
            refusal = _part(reply, "generation") or _part(reply, "error")
            words = (refusal.get("code"), refusal.get("message"), refusal.get("actionUrl"))  # 积分不够时 LibTV 会给充值地址
            raise _refused("：".join(str(word) for word in words if word) or str(reply.get("status")))
        return await self._look_for(arguments, "LibTV 没说这一条排上了没有")

    async def _look_for(
        self, arguments: dict, reason: str, refusal: ProviderError | None = None
    ) -> tuple[str, str]:
        """不重发，去项目里按名字看那个节点排上了没有。只读，不会再扣一次。

        没有这一步的话，积分扣了、片子也出了，我们的页面却永远不知道。
        refusal：LibTV 其实说了不收，只是这种说法没见过。看到确实没排上，就照它报；一直看不成，才算结果不明。
        """
        for wait_seconds in LOOK_WAITS_SECONDS:
            await self._sleep(wait_seconds)
            try:
                clip = await self._find_clip(arguments["projectId"], arguments["name"])
            except ProviderError as error:
                if refusal and not error.retryable:
                    raise refusal from error  # 没有这个节点
                continue  # 还没建好，或者这一下也没连上：等会儿再看
            if clip:
                return clip
            if refusal:
                raise refusal
        raise SubmitUncertainError(f"{reason}。去 LibTV 的「{PROJECT_NAME}」里找过「{arguments['name']}」，没看到它排上")

    async def _find_clip(self, project_id: str, name: str) -> tuple[str, str] | None:
        """按名字找一条视频，回（视频节点，任务号）。节点在、可是没排上生成，也算没找到。"""
        found = await self.ask("read_node", {"node": name, "projectId": project_id})
        node_id, task_id = found.get("nodeId"), _part(found, "node", "data", "taskInfo").get("taskId")
        if not isinstance(task_id, (str, int)) or not task_id:
            return None
        return node_id if isinstance(node_id, str) and node_id else name, str(task_id)

    async def look_again(self, name: str) -> tuple[str, str, str]:
        """提交时断了的那一条，过后再按名字找一遍。只读，不扣积分。回（项目，视频节点，任务号）。"""
        project_id, clip = self._remembered_project(), None
        if project_id:  # 项目都还没建的话，肯定没交过
            try:
                clip = await self._find_clip(project_id, name)
            except ProviderError as error:
                if error.retryable or not self.connected:
                    raise  # 没连上、没问到，不能说没有
        if clip is None:
            raise ProviderError(
                ErrorKind.NETWORK,
                f"LibTV 的「{PROJECT_NAME}」里没有「{name}」，多半没交成。要的话重新点一次生成",
                retryable=False,
            )
        return project_id, *clip

    async def download(self, url: str) -> bytes:
        try:
            async with new_client(self._transport, ASYNC_CALL_TIMEOUT_SECONDS) as client:
                content = await download_bytes(client, url)
        except DownloadFailed as error:
            raise ProviderError(ErrorKind.NETWORK, f"片子做好了，还没下载下来：{error}", retryable=True) from error
        if content.lstrip()[:1] in (b"", b"<", b"{"):  # 视频不会这样开头。多半是代理拦了一下，回的是网页
            raise ProviderError(ErrorKind.NETWORK, f"片子做好了，可是从 {url} 下回来的不是视频", retryable=True)
        return content


def _refused_image(media: dict) -> ProviderError:
    review = _part(media, "resource", "review").get("state", "")
    words = " ".join(str(item) for item in (media.get("errorCode"), review, media.get("message")) if item)
    kind, meaning = _sort_out(words, (ErrorKind.PROMPT, "LibTV 没收下首帧图"))
    return ProviderError(kind, f"{meaning}：{words[:REASON_CHARACTERS]}", retryable=False)


class LibTVVideoProvider:
    capabilities = frozenset({Capability.TEXT_TO_VIDEO, Capability.IMAGE_TO_VIDEO})
    yuan_per_second: dict[str, float] = {}  # 按积分收，两个「元」都留空
    yuan_per_image = 0.0

    def __init__(self, model: LibTVModel, studio: Studio) -> None:
        self._model = model
        self._studio = studio
        prices = [f"{resolution} 每秒 {credits} 积分" for resolution, credits in model.credits_per_second.items()]
        self.name = model.name
        self.label = f"LibTV {model.title}（{prices[0]}）"
        self.cost_note = (
            f"{'，'.join(prices)}，从你的 LibTV 账号扣。{model.sound}。提示词最多 {model.prompt_limit:,} 字"
        )
        self.credits_per_second = model.credits_per_second
        self.prompt_limit = model.prompt_limit

    @property
    def not_ready(self) -> str:
        """还差哪一步才能用，好了是空的。每次现问，所以在页面上连好的那一刻就能选，不用重启。"""
        return "" if self._studio.connected else CONNECT_FIRST

    def supports_seed(self, capability: Capability) -> bool:
        return False

    def param_fields(self, capability: Capability) -> tuple[ParamField, ...]:
        resolutions = tuple(self._model.credits_per_second)
        fields = (
            ParamField("resolution", "清晰度", resolutions, resolutions[0]),
            ParamField("duration", "时长（秒）", tuple(self._model.seconds), DEFAULT_SECONDS),
        )
        if capability is Capability.IMAGE_TO_VIDEO:
            return fields  # 画面比例跟着首帧图走，不用选
        return fields + (ParamField("ratio", "画面比例", self._model.ratios, self._model.ratios[0]),)

    def _params(self, request: GenerationRequest) -> dict:
        params = {
            "resolution": request.params["resolution"],
            "duration": request.params["duration"],
            "count": 1,
            **self._model.always,
        }
        if request.input_image_path:
            return params | self._model.with_first_frame
        return params | {self._model.ratio_name: request.params["ratio"]}

    def _clip_name(self, task_id: str) -> str:
        """视频节点的名字。跟着平台的任务号走，断线、重启以后凭它找得回来。"""
        return f"{self._model.title} {task_id[:12]}"

    async def look_again(self, task_id: str) -> str:
        return "/".join(await self._studio.look_again(self._clip_name(task_id)))

    async def submit(self, request: GenerationRequest) -> SubmitOutcome:
        length = len(request.prompt)
        if length > self.prompt_limit:
            raise ProviderError(
                ErrorKind.PROMPT,
                f"提示词有 {length:,} 字，{self._model.title} 最多收 {self.prompt_limit:,} 字。"
                "没有提交，没扣积分，也没动你的字",
                retryable=False,
            )
        project_id = await self._studio.project_id()
        first_frame = {}
        if request.input_image_path:
            first_frame = {"startFrameNode": await self._studio.add_image(project_id, request.input_image_path)}
        ours = request.task_id or uuid.uuid4().hex
        arguments = {
            "projectId": project_id,
            "nodeType": "video",
            "name": self._clip_name(ours),
            "model": self._model.model,
            "intent": "generate",
            **first_frame,
            "prompt": request.prompt,
            "params": self._params(request),
            "run": True,
            "idempotencyKey": f"paopao-video-{ours}",
        }
        node_id, task_id = await self._studio.start(arguments)
        return SubmitOutcome(
            raw_request={"tool": "create_node", "arguments": arguments},
            raw_response={"node_id": node_id, "task_id": task_id},
            provider_task_id=f"{project_id}/{node_id}/{task_id}",
        )

    async def query(self, provider_task_id: str) -> QueryOutcome:
        project_id, node_id, task_id = provider_task_id.split("/", 2)
        try:
            # 轮询器挨个问所有没做完的任务。LibTV 不回话时最多等这么久，别把别家的任务也拖住
            async with asyncio.timeout(ASYNC_CALL_TIMEOUT_SECONDS):
                task = await self._studio.ask("task_status", {"task_id": task_id, "project_id": project_id})
                record = {name: task.get(name) for name in ("readiness", "outcome", "error")}
                if record["readiness"] == "PROCESSING":
                    return QueryOutcome(RemoteState.RUNNING, record)  # 它只说在处理，不分排队和生成
                if not record["readiness"] and not record["outcome"]:
                    raise ProviderError(ErrorKind.PROVIDER, f"看不懂 LibTV 返回的状态：{str(task)[:100]}", retryable=True)
                # 别的说法都去节点上看：成没成，以那里有没有片子为准。它哪天换了词，出好的片子也不会被写成没生成出来
                made = [item["node_key"] for item in _dicts(task.get("artifacts")) if isinstance(item.get("node_key"), str)]
                place = {"node": (made or [node_id])[0], "projectId": project_id}
                try:
                    node = await self._studio.ask("read_node", place)
                except ProviderError:
                    if record["outcome"] != "FAILED":
                        raise
                    node = {}
        except TimeoutError as error:
            raise ProviderError(ErrorKind.NETWORK, "LibTV 太久没回话，下一轮再问", retryable=True) from error

        data = _part(node, "node", "data")
        urls = data["url"] if isinstance(data.get("url"), list) else [data.get("url")]
        url = next((item for item in urls if _is_address(item)), "")
        over = record["readiness"] == "TERMINAL_READY" or bool(record["outcome"])
        why_not = _part(data, "taskInfo").get("failedReason") or (over and record["error"])
        if record["outcome"] == "FAILED" or (not url and why_not):
            return self._failed_outcome(record, data)
        if not url and not over:
            return QueryOutcome(RemoteState.RUNNING, record)  # 没见过的说法，也没说做完了：当它还在做
        if not url:
            raise ProviderError(
                ErrorKind.PROVIDER,
                f"LibTV 说做完了（{record['outcome'] or record['readiness']}），可是没给片子的地址。"
                f"一直这样，就去 LibTV 的「{PROJECT_NAME}」里拿",
                retryable=True,
            )
        return QueryOutcome(
            RemoteState.SUCCEEDED,
            record,
            result_bytes=await self._studio.download(url),
            result_extension=extension_from_url(url, default="mp4"),
        )

    def _failed_outcome(self, record: dict, data: dict) -> QueryOutcome:
        """没生成出来。节点上有一句中文原话，会写积分退不退，读得到就用它；读不到就用错误码后面的英文。"""
        error = record["error"] if isinstance(record["error"], dict) else {"summary": record["error"]}
        code, summary = (str(error.get(name) or "") for name in ("code", "summary"))
        reason = str(_part(data, "taskInfo").get("failedReason") or summary or "LibTV 没给原因")
        words = f"{code} {summary} {reason}"
        kind, meaning = _sort_out(words, (ErrorKind.MODEL_LIMIT, "模型没生成出来"))
        return QueryOutcome(
            RemoteState.FAILED,
            record,
            error_kind=kind,
            error_message=f"{meaning}：{reason[:REASON_CHARACTERS]}",
        )
