# 第三方来源与许可证

本仓库用于 Go2 EDU 方法迁移研究，不是 SuperMimic 作者的官方代码仓库。第三方内容保留各自许可证和来源；论文不因收录在本仓库中而变成 MIT 许可内容。

| 内容 | 来源与许可记录 |
| --- | --- |
| `go2-lab/` 社区实现与基线权重 | [Zhengtianjin/go2-supermimic](https://github.com/Zhengtianjin/go2-supermimic)，固定提交 `d9eee9b3f248e5300e636c433255db2c1c3e086a`；保留其 [MIT LICENSE](go2-lab/LICENSE) |
| Go2 机器人模型与网格 | 上游基于 MuJoCo Menagerie；保留 [模型许可](go2-lab/go2_supermimic/robot/LICENSE_menagerie_go2) |
| `references/code/go2-supermimic-source/` | 同一固定提交的未修改文本快照，含上游许可证；逐文件来源见 [manifest](references/code/go2-supermimic-source.manifest.json) |
| SuperMimic 论文 PDF 与提取文本 | [arXiv 2610.28480v1](https://arxiv.org/abs/2610.28480)，作者署名与下载校验见 [来源记录](references/papers/SuperMimic_2610.28480v1.source.json)；论文权利归原权利人 |

本地运行副本的修改见 [runtime/local-changes.md](runtime/local-changes.md)。使用或再分发第三方资源时应保留对应许可和归属说明。
