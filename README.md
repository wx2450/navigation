# navigation — R1 实车视觉导航交接

交接日期：2026-12-02。此仓库是现有项目的精简开发副本，目标是让共同开发者在新电脑上运行离线测试、复查真实左转失败记录，并继续当前 OpenSpec Change：`r1-road-follow-and-junctions`。原工作目录不变，未归档 Change。

**当前状态：直道双黑线中心跟随已实车使用；APPROACH和指示牌退出后进入TURN已有真实记录；完整左转进入北侧、双线重获、恢复TRACK尚未成功验收。最新黑边问题尚未修复，请先读下文。**

## 目录与启动

| 路径 | 用途 |
| --- | --- |
| `R1_Experiment_UI/` | 当前主程序、原生桌面、USB、V10_REAL和测试 |
| `R1_Experiment_UI/baseline/` | 启动时确实依赖的冻结Python源码、模板、地图及小型测试图片；不是可删除的历史冗余 |
| `R1_Experiment_UI/openspec/` | 活动Change、设计、待办及实验规范 |
| `evidence/latest_left/` | 最近失败试次418张连续活动原图、配套日志、14张关键叠加图 |
| `docs/latest_left_audit/` | 最新时序、检测拒因和修改建议；阅读入口为`审查结论与修改建议.md` |
| `docs/last_validation/` | 上一次238项通过的回归记录、保护参数、最后实施差异 |
| `tools/` | 本交接包的离线测试和数据验证入口 |
| `SOURCE_MANIFEST.json` | 从原项目复制文件的来源及SHA256；校验文件另见`SHA256SUMS.txt` |

使用 **Windows x64、标准CPython 3.13.x**。原生Win32桌面及硬件所有权测试依赖Windows；USB设备只在实车操作时需要。无需MuJoCo，也不包含大体积Python环境、离线wheel或可执行工具。

```powershell
# 在仓库根目录，安装标准Python后运行；默认仅安装依赖，不连接车辆
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B tools\verify_package.py
.\.venv\Scripts\python.exe -B tools\run_tests.py
```

`requirements.txt`固定为原机器已验证环境中的版本。首次安装需要联网。如Python索引无法提供这些版本，不应擅自降级并声称复现成功；记录新环境版本和测试结果后再评估兼容性。

只检查CLI与导入、不连接USB：

```powershell
.\.venv\Scripts\python.exe -B R1_Experiment_UI\main.py --help
```

现场由具备设备和监护条件的操作者运行：

```powershell
# 打开原生桌面、连接唯一USB视频；默认LEFT进入北侧。
# 打开窗口不会加载RAM、开始录制或自动启动车辆。
.\start_desktop.ps1
```

“开始”由操作者点击，确认当次起点、供电、净空、线缆、监护与物理停止条件；“停止”停车并撤权。不要由代理代点开始。板端必须已经运行匹配的USB图控RAM；本脚本不自动加载，加载操作仍按现有手册执行。失败时先看桌面连接错误及记录，不并开第二个串口程序。

## 接手必须知道的当前问题

最新真实试次为北京时间2026-11-29 23:16:52开始的 `bcd2ea8651d94a4d90da38b2761dbcf0`，不是前一次有85帧视觉采用的d2d7试次。

- TRACK F1743–1823，APPROACH F1824–2007，TURN F2008–2160。
- 153帧TURN中，67帧检测到黑带候选，**0帧实际采用黑边控制**。
- 前12帧等待转向上下文，后141帧被`CONFIRMED_HORIZON_REQUIRED`挡住；入口参考全程0。
- 81张TRACK中80张已看到入口横臂；`turn_edge._pair_reference()`遇到任意横臂即放弃采集参考。仅绕过这一项作数值对照，同批图像64帧能计算参考，但物理线身份仍需核验，不能直接删条件就启动运动。
- 本次153次TURN回执均为固定搜索 `[0.02, 0, 0.1733333333]`，不是图像动态调速。最终是操作者暂停，有STOP回执；未进入REACQUIRE或转后TRACK。
- 候选`side=left/right`是图像几何标签，不等于北/南支路身份；图像内换侧也不等于换了一条物理边。
- 部分无候选关键帧只剩画面上缘的暗结构，未获得完整亮肩；不能凭此全面降低胶带厚度或亮肩阈值。

下一步建议仍为**待实施**：修复参考采集的横臂一票否决，同时保留入口纵边质量检查；核对目标北侧边界并连续关联；把“检出候选／确定目标／实际采用”分清；必要条件缺失时不能让整段固定搜索被误认为视觉引导。先用本仓库真实记录验证，再由现场操作者开始实车试验。暂不引入米制Pure Pursuit：当前`road_follow`是原始像素模式，没有接入地面标定。

## 代码阅读顺序

1. `main.py`、`desktop_view.py`：命令入口、原生界面和操作者开始/停止。
2. `lab_service.py`：唯一USB服务、最新帧调度、运动授权和记录。
3. `V10_REAL/vision.py`、`image_plane.py`：图像入口、双边线检测、路口及胶带候选。
4. `V10_REAL/road_follow.py`：TRACK → APPROACH → TURN → REACQUIRE → TRACK。
5. `V10_REAL/turn_edge.py`：胶带像素支撑、候选、参考采集、连续关联和双速度建议。
6. `sign_exit.py`、`approach_handoff.py`、`junction_visual.py`：指示牌退出、入口衔接、出口及双线重获。
7. `motion.py`、`usb_video.py`、`usb_motion_board.py`：指令上限、租期、USB协议与停止保护。

以上路径均相对于`R1_Experiment_UI/`。直道跟随不在当前修改重点。

## 必须保留的边界

- 默认LEFT：西入口朝东→北侧；RIGHT是南侧，左右共用逻辑。横移为0。
- TRACK前进0.02m/s；APPROACH0.012m/s；APPROACH预算20秒。
- TURN前进上限0.04m/s、旋转上限0.173333rad/s；当前源码搜索前进0.02m/s，视觉策略按误差/质量在0.02–0.04内调整，**最新试次未接管成功**。
- 图龄和USB分片等待均300ms，指令租期240ms；TURN15秒、REACQUIRE2秒、总试次55秒及其他原保护保留。
- 单边只能引导TURN，不能确认转向完成。恢复TRACK仍需方向、入口排除、双线质量和连续3张有效新图。
- 只保留一个USB所有者；故障、断连、过期图像先停车，重连不恢复运动。
- `baseline/`为冻结运行依赖，不在其上继续开发；本包不自动运动、不扩权限。

## 证据、测试与共同开发

`evidence/latest_left/SUBSET.json`准确说明筛选规则。418张原图是同一试次F1743–2160的连续活动段，没有拼接不同工位；原始时间、帧号和所选JSONL行不改。`metadata.json`、`metrics.json`和control/events/wheels保留原完整记录，**metrics中的833是原整段数量**。只保留14张叠加图，其余叠加与视频故意省略；需要时用源码从原图重算。叠加图不作为检测真值。

原项目最近一次软件回归是238项通过，真实转弯失败不能被软件测试通过替代。交接副本的实测结果另见`docs/PACKAGE_VALIDATION.md`。完整历史回放工具依赖未打包的旧轮次数据，未纳入本包测试入口。

建议双方从此Git仓库建立独立分支，例如`fix/turn-edge-reference`，小范围提交、通过PR审查；提交代码时附失败帧号、检测/采用理由和测试结果，避免把不同试次混为成功证据。修改当前OpenSpec，不新建研究项目、不提前归档。需要邀请共同开发者时，由仓库所有者在GitHub Settings → Collaborators添加其账号。

未打包：完整历史outputs、所有旧版本和发布ZIP、Python解释器/环境/wheels、OpenSpec可执行工具、IDE/个人配置、GitHub凭据及本机缓存。OpenSpec文件已保留；如需CLI校验，请另外安装兼容的OpenSpec2.2.0。历史文档中的原workspace outputs链接可能不可用，以本README和随包证据为准。
