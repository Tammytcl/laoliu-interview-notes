# infra-checkpoint-formats 来源观察记录

自动检测时间：2026-12-07T11:32:17.615Z

这是来源变化的候选账本。正文核对日期、固定版本和结论不会由检测脚本覆盖。仓库 commit 更新可能与本文无关；需要阅读差异后再判断。

观察 2 个来源条目；待核对 2 项；本轮失败 0 项。未观察的网页仍需在整理任务中核查。

## 待核对变化

- [固定格式说明](https://github.com/safetensors/safetensors/compare/e246a2560645b7525f5775669ed816eb57c5bcc8...615b0d146c2a9265f7fc62dc75393e2d47a1957f)：与正文核对基线有差异；核查受影响段落、支持组合、源码入口和示例。
- [Lightning固定checkpoint教程](https://github.com/Lightning-AI/pytorch-lightning/compare/84df182f50ab34301aabb3c0eb4031815bfb413d...45d4dcc62346c83f8184cfc11e5c83001447fc99)：与正文核对基线有差异；核查受影响段落、支持组合、源码入口和示例。

## 抓取失败

本轮观察请求均成功。

## 完成核对的方法

按 docs/topic-workflow.md 读取来源差异，修订正文、引用、图解与题目，人工核对后更新 manifest 的 reviewedAt / revision / reviewedSha256。运行 topics:quality、测试、构建和浏览器验收，再提交推送；候选状态将在下一次观察中重新计算。
