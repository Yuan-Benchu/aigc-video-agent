"""分镜工作流的规则：一个分镜项目有几个镜头，每个镜头先出几张候选分镜图，人挑一张，再拿它出视频。

关键的设计：工作流自己不生成任何东西，也不记任何生成状态。
每张候选分镜图、每段视频，都是任务系统里的一条普通任务（文生图 / 图生图 / 图生视频）。
这里只记「哪个镜头用了哪几条任务、挑中了哪一条」。好处：
- 排队、失败重试、超时、重启恢复、防重复提交，任务系统已经做好了，不用再写一遍；
- 分镜图和视频在「创作台」的生成记录里照样看得到、照样能评测；
- 一个镜头重出，不会动到别的镜头。

一个项目存成一个 JSON 文件，文件名就是项目号。
"""

from __future__ import annotations

import random
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from app.evaluation.records import read_folder, read_json, write_json
from app.intent.outline import title_of
from app.storyboard.film import assemble
from app.storyboard.lossless import FilmError, NeedsRewrite, Piece
from app.storyboard.planner import image_prompt, portrait_prompt, video_prompt
from app.tasks.models import Capability, Task, TaskStatus
from app.tasks.service import MAX_SEED, TaskService
from app.tasks.store import TaskStore

MAX_CANDIDATES_PER_REQUEST = 4
FIRST_FRAME_EXTENSIONS = ("png", "jpg", "jpeg", "webp")
TITLE_LENGTH = 24


class WorkflowError(ValueError):
    """这一步现在做不了，原因写给页面上的人看。"""


class StoryboardStore:
    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def save(self, project: dict) -> None:
        write_json(self._directory / f"{project['id']}.json", project)

    def get(self, project_id: str) -> dict | None:
        path = self._directory / f"{project_id}.json"
        # 项目号是自己生成的一串十六进制字母数字，别的写法一律当成没有，免得被拿来读别的文件
        if not project_id.isalnum() or not path.is_file():
            return None
        return read_json(path)

    def list(self) -> list[dict]:
        return sorted(read_folder(self._directory).values(), key=lambda project: project["created_at"], reverse=True)


class StoryboardWorkflow:
    def __init__(
        self,
        store: StoryboardStore,
        tasks: TaskService,
        task_store: TaskStore,
        files_dir: Path,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._store = store
        self._tasks = tasks
        self._task_store = task_store
        self._files_dir = files_dir
        self._clock = clock

    # ---- 第一步：建项目（镜头已经拆好了，拆法见 planner.py） ----

    def create_project(
        self,
        *,
        brief: str,
        plan: dict,
        material_image: tuple[bytes, str] | None,
        kind: str = "",
        scene: str = "",
        plan_id: str = "",
        models: dict | None = None,
        film_params: dict | None = None,
        title: str = "",
        paper: dict | None = None,
    ) -> dict:
        """kind 是哪一类成片，scene 是业务场景，plan_id 是从对话框的哪个方案来的，models 是方案推荐的出图、出视频型号，
        film_params 是用户对整条片子要的比例和总长。
        自己打开「新建分镜」写的，这几样都是空的。
        title 和 paper 是助手写好的分镜送过来时才有：片名，和它是哪次对话的哪份稿子、第几版。"""
        if not brief.strip():
            raise WorkflowError("大纲不能为空")
        project_id = uuid.uuid4().hex
        material_path = None
        if material_image is not None:
            image_bytes, extension = material_image
            material_path = self._files_dir / f"storyboard_{project_id}_material.{extension}"
            material_path.write_bytes(image_bytes)
        project = {
            "id": project_id,
            "title": (title or title_of(brief) or brief.strip())[:TITLE_LENGTH],
            "paper": paper,
            "brief": brief.strip(),
            "kind": kind,
            "scene": scene,
            "plan_id": plan_id,
            "split_key": plan.get("split_key", ""),  # 让模型拆的，记下拆的是哪一份、拆成几镜：同一份不拆第二遍
            "models": models or {},
            "film_params": film_params or {},
            "named": plan.get("named", []),  # 用户点名要拍的。每一镜拍了其中哪几样，记在那一镜的 named 里
            "checked": plan.get("checked", False),  # 上面这些有没有另请一家对着原文核过
            "subject": plan.get("subject", ""),
            "style": plan.get("style", ""),
            "planned_by": plan.get("model", "自己写的"),
            "plan_tokens": plan.get("tokens_in", 0) + plan.get("tokens_out", 0),
            "material_image_path": str(material_path) if material_path else None,
            "portraits": [], "portrait": None,  # 定妆照：出过哪几张，挑中了哪一张
            "created_at": self._clock(),
            "shots": [
                {
                    **shot, "index": index, "candidates": [], "selected": None, "videos": [],
                    "batches": [],  # 候选图是分几批出的：看第一批里有没有挑中，就知道要不要重出
                    # 刚拆出来的那一版原样留一份。人改完以后两边一比，就知道拆得好不好
                    "draft": {"scene": shot["scene"], "motion": shot["motion"]},
                }
                for index, shot in enumerate(plan["shots"], start=1)
            ],
        }
        self._store.save(project)
        return project

    # ---- 第二步：改文字。模型拆的只是草稿，出图前人可以改 ----

    def edit_look(self, project_id: str, *, subject: str, style: str) -> dict:
        project = self.require(project_id)
        project["subject"], project["style"] = subject.strip(), style.strip()
        self._store.save(project)
        return project

    def edit_shot(self, project_id: str, index: int, *, scene: str, motion: str, speech: str | None = None) -> dict:
        project = self.require(project_id)
        shot = _shot(project, index)
        if not scene.strip():
            raise WorkflowError("画面不能为空")
        shot["scene"], shot["motion"] = scene.strip(), motion.strip()
        if speech is not None:  # 台词和声音。自己拆的、早先的项目没有这一格
            shot["speech"] = speech.strip()
        self._store.save(project)
        return project

    # ---- 可以跳过的一步：先定主角。出几张定妆照，挑一张当素材图，后面每一镜都照着它出 ----

    def add_portraits(self, project_id: str, *, model: str, count: int, params: dict, request_id: str) -> tuple[dict, list[str]]:
        """返回（项目，这次新建、需要提交的任务号）。"""
        project = self.require(project_id)
        self._not_uploaded(project)
        if not project["subject"]:
            raise WorkflowError("先在「主体外观」里写上主角长什么样，定妆照照着它画")
        task_ids, new_task_ids = self._make_images(
            project, model=model, capability=Capability.TEXT_TO_IMAGE, prompt=portrait_prompt(project),
            count=count, seed=None, params=params, material=None, request_id=request_id,
        )
        made = project.setdefault("portraits", [])
        made += [task_id for task_id in task_ids if task_id not in made]
        self._store.save(project)
        return project, new_task_ids

    def choose_portrait(self, project_id: str, task_id: str) -> dict:
        """挑一张当素材图。挑错了再挑别的；task_id 留空，就是不用定妆照了。"""
        project = self.require(project_id)
        self._not_uploaded(project)
        if task_id and task_id not in project.get("portraits", []):
            raise WorkflowError("这张图不是这个项目的定妆照")
        task = self._task_store.get(task_id) if task_id else None
        if task_id and (task is None or task.status is not TaskStatus.SUCCEEDED):
            raise WorkflowError("这张定妆照还没生成好，不能选")
        # 直接指到那条任务的图上，不另存一份：任务的文件不会改也不会删
        project["portrait"], project["material_image_path"] = (task.id, task.result_path) if task else (None, None)
        self._store.save(project)
        return project

    def _not_uploaded(self, project: dict) -> None:
        if project["material_image_path"] and not project.get("portrait"):
            raise WorkflowError("这个项目传过素材图，每一镜都照着它出，不用再定主角")

    # ---- 第三步：给一个镜头出几张候选分镜图 ----

    def add_candidates(
        self,
        project_id: str,
        index: int,
        *,
        model: str,
        count: int,
        seed: int | None,
        use_material: bool,
        params: dict,
        request_id: str,
    ) -> tuple[dict, list[str]]:
        """返回（项目，这次新建、需要提交的任务号）。同一个 request_id 再来一次不会多建。"""
        project = self.require(project_id)
        shot = _shot(project, index)
        material, portrait = None, project.get("portrait") if use_material else None
        if use_material:
            if not project["material_image_path"]:
                raise WorkflowError("这个项目没有上传素材图，也没有定妆照，不能照着图出")
            material_path = Path(project["material_image_path"])
            material = (material_path.read_bytes(), material_path.suffix.lstrip("."))
        task_ids, new_task_ids = self._make_images(
            project, model=model, capability=Capability.IMAGE_TO_IMAGE if use_material else Capability.TEXT_TO_IMAGE,
            prompt=image_prompt(project, shot, like_portrait=bool(portrait)),
            count=count, seed=seed, params=params, material=material, request_id=request_id,
        )
        shot["candidates"] += [task_id for task_id in task_ids if task_id not in shot["candidates"]]
        if new_task_ids:
            shot.setdefault("batches", []).append(new_task_ids)
            if portrait:  # 换了定妆照以后，看得出哪一镜的图还是照旧的出的
                shot.setdefault("drawn_from", {}).update(dict.fromkeys(new_task_ids, portrait))
        self._store.save(project)
        return project, new_task_ids

    def _make_images(
        self, project: dict, *, model: str, capability: Capability, prompt: str, count: int, seed: int | None,
        params: dict, material: tuple[bytes, str] | None, request_id: str,
    ) -> tuple[list[str], list[str]]:
        """建几条出图的任务。返回（这几张的任务号，其中这次新建的）。"""
        if not 1 <= count <= MAX_CANDIDATES_PER_REQUEST:
            raise WorkflowError(f"一次出 1 到 {MAX_CANDIDATES_PER_REQUEST} 张")
        # 每张候选用不同的 seed（挨着的几个数），这样几张图不一样，又都能照 seed 再出一次
        first_seed = seed if seed is not None else random.randrange(0, MAX_SEED + 1 - count)
        # 同一次点击因为断网又发了一遍：沿用上次抽到的 seed，任务系统才认得出这是同一个请求
        sent_before = self._task_store.get_by_request_id(f"{request_id}:0")
        if sent_before is not None and seed is None:
            first_seed = sent_before.seed
        task_ids, new_task_ids = [], []
        for offset in range(count):
            task, created = self._tasks.create_task(
                model=model,
                capability=capability,
                prompt=prompt,
                seed=first_seed + offset,
                params=params,
                input_image=material,
                request_id=f"{request_id}:{offset}",
                scene=project.get("scene", ""),
            )
            task_ids.append(task.id)
            if created:
                new_task_ids.append(task.id)
        return task_ids, new_task_ids

    # ---- 挑之前可以先问问看图模型（只是参考意见，存下来给页面显示） ----

    def candidates_to_advise(self, project_id: str, index: int) -> list[Task]:
        """这个镜头里已经生成好、还没问过意见的候选图。"""
        shot = _shot(self.require(project_id), index)
        tasks = (self._task_store.get(task_id) for task_id in shot["candidates"] if task_id not in shot.get("advice", {}))
        return [task for task in tasks if task is not None and task.status is TaskStatus.SUCCEEDED]

    def save_advice(self, project_id: str, index: int, advice_by_task: dict[str, dict]) -> dict:
        project = self.require(project_id)
        _shot(project, index).setdefault("advice", {}).update(advice_by_task)
        self._store.save(project)
        return project

    # ---- 第四步：挑一张 ----

    def select(self, project_id: str, index: int, task_id: str) -> dict:
        project = self.require(project_id)
        shot = _shot(project, index)
        if task_id not in shot["candidates"]:
            raise WorkflowError("这张图不是这个镜头的候选图")
        task = self._task_store.get(task_id)
        if task is None or task.status is not TaskStatus.SUCCEEDED:
            raise WorkflowError("这张图还没生成好，不能选")
        shot["selected"] = task_id
        self._store.save(project)
        return project

    # ---- 第五步：拿挑中的那张当首帧，出视频。视频最贵，所以一定要先挑图 ----

    def start_video(
        self, project_id: str, index: int, *, model: str, params: dict, seed: int | None, request_id: str
    ) -> tuple[dict, str | None]:
        """返回（项目，新建的任务号；重复请求时是 None）。"""
        project = self.require(project_id)
        shot = _shot(project, index)
        if not shot["selected"]:
            raise WorkflowError("先挑一张分镜图，再生成视频")
        first_frame = self._first_frame_of(shot["selected"])
        task, created = self._tasks.create_task(
            model=model,
            capability=Capability.IMAGE_TO_VIDEO,
            prompt=video_prompt(shot),
            seed=seed,
            params=params,
            input_image=first_frame,
            request_id=request_id,
            scene=project.get("scene", ""),
        )
        if task.id not in shot["videos"]:
            shot["videos"].append(task.id)
        self._store.save(project)
        return project, task.id if created else None

    def _first_frame_of(self, task_id: str) -> tuple[bytes, str]:
        task = self._task_store.get(task_id)
        path = Path(task.result_path) if task and task.result_path else None
        if path is None or not path.is_file():
            raise WorkflowError("挑中的那张分镜图文件找不到了，换一张或重出")
        extension = path.suffix.lstrip(".").lower()
        if extension not in FIRST_FRAME_EXTENSIONS:
            raise WorkflowError(f"挑中的分镜图是 {extension} 格式，图生视频接口不收")
        return path.read_bytes(), extension

    # ---- 第六步：把每一镜最新的那段视频按顺序接成一条 ----

    def make_film(self, project_id: str, rewrite: bool = False) -> dict:
        """有几帧非重新编码不可、又没人点头（rewrite）时不接，原样抛出 NeedsRewrite，让页面去问。"""
        project = self.require(project_id)
        clips = latest_videos(project, self.tasks_of(project))
        if len(clips) < 2:
            raise WorkflowError("至少要有两镜出了视频，才用得着接成一条")
        output = self._files_dir / f"storyboard_{project_id}_film.mp4"
        try:
            film = assemble([Piece(Path(task.result_path), name=f"镜头 {index}") for index, task in clips], output, rewrite=rewrite)
        except NeedsRewrite:
            raise
        except FilmError as error:
            raise WorkflowError(str(error)) from error
        project = self.require(project_id)  # 接的那几秒里项目可能被改过，重新读一次再记
        project["film"] = {
            **film,
            "path": str(output),
            "made_at": self._clock(),
            "shot_indexes": [index for index, _ in clips],
            "from_videos": [task.id for _, task in clips],  # 用的是哪几段；哪一镜重出过，就知道这条是旧的
        }
        self._store.save(project)
        return project

    # ---- 读 ----

    def require(self, project_id: str) -> dict:
        project = self._store.get(project_id)
        if project is None:
            raise KeyError(project_id)
        return project

    def list_projects(self) -> list[dict]:
        return self._store.list()

    def tasks_of(self, project: dict) -> dict[str, Task]:
        """项目里用到的所有任务，按任务号查。状态都从任务表现读，这里不存第二份。"""
        task_ids = [task_id for shot in project["shots"] for task_id in shot["candidates"] + shot["videos"]] + project.get("portraits", [])
        found = (self._task_store.get(task_id) for task_id in task_ids)
        return {task.id: task for task in found if task is not None}


def latest_videos(project: dict, tasks: dict[str, Task]) -> list[tuple[int, Task]]:
    """每一镜最新出好的那段视频，按镜头顺序。重出过的用新的；还没出视频的镜头跳过。"""
    clips = []
    for shot in project["shots"]:
        done = [tasks[task_id] for task_id in shot["videos"] if task_id in tasks and tasks[task_id].status is TaskStatus.SUCCEEDED]
        if done and done[-1].result_path:
            clips.append((shot["index"], done[-1]))
    return clips


def _shot(project: dict, index: int) -> dict:
    for shot in project["shots"]:
        if shot["index"] == index:
            return shot
    raise WorkflowError(f"没有第 {index} 个镜头")
