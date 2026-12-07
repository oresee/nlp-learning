# dotclaude —— 全局 Claude 配置的备份

这里的文件**不是给本项目用的**，是 `~/.claude/` 的备份，用 Git 带到另一台机器上。

| 文件 | 装到哪 | 作用 |
|---|---|---|
| `CLAUDE.md` | `~/.claude/CLAUDE.md` | 全局排版规则（数学公式写法）+ 指向学习者画像的一行，对你**所有项目**生效 |
| `learner-profile.md` | `~/.claude/learner-profile.md` | **学习者画像**：你的基础、作答方式、提过的要求、有效讲法、薄弱点（12-07 从 skill 里拆出来） |
| `skills/math-rendering/SKILL.md` | `~/.claude/skills/math-rendering/SKILL.md` | 换客户端后重新探测公式渲染的方法 |
| `skills/tutoring/`（`SKILL.md` + `references/`） | `~/.claude/skills/tutoring/` | **通用辅导方法 + 档案协议**，不含个人信息（2026-11-26 建，12-07 改成通用版）。**本项目 `CLAUDE.md` 依赖它** |

⚠️ **`tutoring` skill 和 `learner-profile.md` 必须装**：2026-12-07 起本项目 `CLAUDE.md` 不再自带辅导规则和画像，全部指向它们。
排版规则（`CLAUDE.md`）和 `math-rendering` 也建议装，别的项目同样受益。

**在新机器上安装：** 开 Claude Code 说「把 dotclaude 装到全局」即可。
Claude 会先检查那台机器上有没有已存在的 `~/.claude/CLAUDE.md`，**有的话合并而不是覆盖**。

2026-09-18 在笔记本上建立，12-07 加入 `tutoring`。**改了全局文件后记得同步回这里**，否则两台机器会不一致。
台式机上已有 `~/.claude/skills/tutoring/` 的话，先比较两边哪个新，别直接覆盖 —— 旧版 skill 里还带着画像，要拆的话以这里为准。
