# 开发交接入口

先读README.md与docs/latest_left_audit/审查结论与修改建议.md，再从R1_Experiment_UI/工作。

- 继续OpenSpec `r1-road-follow-and-junctions`，当前真实左转未验收，不归档。
- 最新问题：入口参考为0，检测到的候选没有被TURN采用；请核对记录，不混用旧试次结论。
- baseline为运行依赖源码，保持冻结；不提交.venv、缓存、大规模历史采集和凭据。
- 实车只允许唯一USB服务，操作者亲自点击开始/停止；不能自动启动车辆或加载RAM。保留现有保护。
- 日常开发先离线测试 `python -B tools/run_tests.py`。修复只针对证据支持的问题，不扩展直道、通信和其他路口研究。
- 原始证据不可修改；由原图重算的结果写outputs，不覆盖evidence。
- 检索优先rg，报告区分软件夹具、历史记录重算和实际新运动。
