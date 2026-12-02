# Codex 程序化操作

以下示例在 R1.5 目录下运行。`call` 默认访问本机运行的 8765 端口。`--port` 可选。同一个服务拥有图传、串口、识别和录制。Python 调用使用 `lab_api.Client`。

```powershell
$py = '.\baseline\runtime\env\python.exe'
& $py -B .\main.py call status
& $py -B .\main.py call devices
& $py -B .\main.py call observe --json '{"count":3,"failures":true,"stages":true,"crop":[24,32,220,176]}'
& $py -B .\main.py run .\configs\offline_smoke.json
& $py -B .\main.py replay <录制目录或原图目录> <新报告目录> --target GS
```

先核对来源、会话号和帧龄，再把 `files.raw` 和 `files.overlay` 的绝对路径交给 Codex `view_image`。`observe` 输出同帧原图、叠加、结构化视觉、导航诊断、原始图像哈希和接收时间。可请求最近 1–30 帧、失败帧、裁剪和掩膜。输出的图像路径按批次不可变，指针在成功保存后原子替换。`call events` 获取近期事件。`status` 还可读控制权、轮速、异常和上次录制结果。没有曝光时标用 `null`。

`pre_rotation_deg` 说明叠加及处理阶段相对原始图的朝向。`crop` 使用原图坐标，`vision.image_plane` 使用处理后的像素坐标。录制回放恢复记录的朝向，旧采集可传 `main.py replay ... --rotation 180`。导航规划只使用标定后的道路几何字段。

`run` 读取 JSON 实验方案。可用动作是 `wait`、`note`、`observe`、`pause`、`resume` 和有独立授权的 `motion`。用 `requires_source`、时长预算和最少帧、最长连续段、轮速回执阈值表达完成条件。每次结果写到实验目录，默认工程用途。若要复现冻结完整路线的历史仿真，复用 `baseline` 的历史归档重放（T11/T12）。通用图片回放只运行静态视觉比较，不制造编码器或位置。

使用含 `motion` 的采景配方时，先开始录像、提交本次授权，再用 `run` 接续当前录制。`motion` 的 `speeds` 填本次获准的 `[vx, vy, omega]`，前进、左移和逆时针为正，单位为 m/s、m/s、rad/s。`seconds` 填动作时长上限。每段自动取动作前帧、匹配 `DRIVE_XY` 与 `STOP` 回执，并取主机在停车回执之后收到的新帧。`motion_recipe_*.json` 保存配对证据。无匹配回执、授权变化、图传中断或人工接管会结束配方。录制由启动者继续或调用 `record-stop` 结测；全程录像指标从结测结果核验。

实车运动权在服务外由现场和聊天明确批准，软件不会为实验自动授予。`call authorize-motion --file <独立现场授权记录>` 用于提交现场证据。授权记录字段为 `phase`、`scope_seconds`、`max_action_seconds`、`max_si`、`axis_signs`、`area`、`evidence`、`monitor_present`、`physical_stop_verified`、`clearance_verified`、`explicit_approval`、`direction_mapping_reviewed`，地面阶段另填 `measured_calibration_and_stopping`。随后程序才能 `claim`、提交有时限的 `motion`、`release` 或 `stop`。这组接口不改变当前阶段授权。V10_REAL 的导航控制计划仅可离线观察。

MCP 观察适配器使用 stdio，提供状态、事件和同帧两个图像内容。在支持自定义 MCP 的客户端按 `configs/mcp.example.toml` 配置路径和端口。它只转发现有本地服务调用，无需再打开图传。当前聊天优先复用原生读图和 CLI，避免启动额外 Codex 模型进程。
