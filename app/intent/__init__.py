"""意图识别：对话框里来一句话，判断该交给平台的哪一条流程。

分成几块：
- catalog.py、scenes.py   平台能办的事，一件一行；事情加用途合成业务场景
- claude.py、gpt.py、gemini.py   把能办的事写进提示词，让大模型来判；brains.py 管现在能用哪几家
- offline.py、baseline.py   不联网的做法：本机规则、和例句比字面像不像；最早的关键词表冻结在 baseline.py 当对照
- choose.py、market.py   认出来以后替用户选型号：先看场景评测，再看公开资料
- outline.py、rewrite.py、skills.py   成片写大纲，别的改写提示词；写法卡片放在 skills.py
评分在 scoring.py，考卷和成绩在 docs/intent/。
"""
