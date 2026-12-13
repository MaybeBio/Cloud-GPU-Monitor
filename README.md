# Cloud GPU Monitor

<div align="center">

**六平台 GPU 空闲监控 · Linux CLI / TUI / Web · Windows 桌面**

[![PyPI](https://img.shields.io/pypi/v/cloudgpu.svg?logo=pypi&logoColor=white)](https://pypi.org/project/cloudgpu/)
[![Python](https://img.shields.io/badge/python-3.9%2B-3776ab.svg?logo=python&logoColor=white)](https://pypi.org/project/cloudgpu/)
[![Platforms](https://img.shields.io/badge/platforms-AutoDL%20%7C%20GpuShare%20%7C%20MornAI%20%7C%20Gongji%20%7C%20Matpool%20%7C%20GPUGeek-0b6e8a)](#平台)

**监控为主，人肉下单。** 只读库存、边沿告警、逐 target 健康状态；不做支付、不自动充值、不扩展多平台自动购买。

[安装](#安装) · [快速上手](#快速上手) · [配置](#配置) · [命令](#命令) · [界面](#界面) · [安全](#安全)

<img src="figs/image.png" alt="cloudgpu TUI" width="860" />

</div>

## 功能

- **六平台库存**：AutoDL、恒源云、晨涧云、共绩算力、矩池云、GPUGeek
- **统一 target**：多型号、地区、同机空闲数、价格/显存/内存/CUDA 上限、指定机器
- **边沿告警**：无卡到有卡只通知一次，状态落盘，重启不重复
- **失败关闭**：认证失败、分页不完整、解析异常不会当成“无库存”
- **逐 target 健康状态**：最后成功时间、错误次数、数据过期
- **Linux TUI / Web**：价格方案、BMS 月价、平台特有字段、详情面板
- **Windows 桌面**：只读监控，支持 PyInstaller 打包 exe
- **AutoDL 生命周期**：停止/开机/余额/到期查询，默认 dry-run
- **AutoDL 受控抢卡**：实验功能，默认 plan/shadow，`--execute` 才下单

## 安装

推荐用 pipx 或 uv 安装为全局命令：

```bash
pipx install cloudgpu
# 或
uv tool install cloudgpu
# 或
pip install cloudgpu
```

从 GitHub 安装：

```bash
pipx install "git+https://github.com/MaybeBio/Cloud-GPU-Monitor.git"
```

本地开发：

```bash
git clone https://github.com/MaybeBio/Cloud-GPU-Monitor.git
cd Cloud-GPU-Monitor
pip install -e .
```

不安装也可以直接运行：

```bash
python3 -m cloudgpu tui --config ~/.cloudgpu/config.json
```

## 快速上手

```bash
mkdir -p ~/.cloudgpu
chmod 700 ~/.cloudgpu
cp config.example.json ~/.cloudgpu/config.json

cloudgpu doctor --config ~/.cloudgpu/config.json
cloudgpu find   --config ~/.cloudgpu/config.json
cloudgpu watch  --config ~/.cloudgpu/config.json
```

打开可视化面板：

```bash
cloudgpu tui --config ~/.cloudgpu/config.json
cloudgpu web --config ~/.cloudgpu/config.json
```

`web` 默认只监听 `127.0.0.1:8787`。远程服务器建议用 SSH 隧道：

```bash
ssh -L 8787:127.0.0.1:8787 用户@服务器
```

## 平台

| 平台 | 库存 | 明细 | 价格方案 | 单机链接 | 写入能力 |
|---|---|---|---|---|---|
| AutoDL | ✅ | ✅ | ✅ 按量/日/周/月/年 | ✅ `create/地区/机器` | 下单、停止/开机、余额 |
| 恒源云 | ✅ | ✅ | ✅ | ✅ `store/hire/create` | 只读 |
| 晨涧云 | ✅ 仅空闲数 | — | — | ◐ 型号详情页 | 只读 |
| 共绩算力 | ✅ 区域库存 | — | ✅ 按量 | — | 弹性部署、停止、TTL |
| 矩池云 | ✅ | ✅ | ✅ 按量/日/周/月 | — 仅市场页 | 只读 |
| GPUGeek | ✅ cloud + BMS | ◐ | ✅ 时价 / 月价 | ◐ BMS 创建页 | 只读 |

AutoDL、恒源云的单机链接直接打开对应机器；晨涧云打开型号详情页；GPUGeek BMS 打开带 `gpuName`/`dcId` 的创建页。矩池云和共绩的接口没有可用的单机页面，只能打开市场页，不会伪造链接。

Web 和桌面详情使用同一套字段格式化：内存/磁盘统一为 `GB`，带宽为 `Mbps`，CPU 为 `核`，价格带 `/时` 或 `/月`，状态码转成“正常/可用/在线”等可读值；原始响应、重复字段和敏感字段不展示。

AutoDL 地区级接口只返回空闲/总数，不返回价格和机器详情。要看价格和机器信息，AutoDL target 用 `scope: "machine"`。

GPUGeek BMS 是整机月租：`total` 为空，`HOUR/DAY/WEEK` 显示 `-`，`MONTH` 显示整机月价。BMS 价格筛选按整机月价解释。

## 配置

最小配置：

```json
{
  "interval": 30,
  "jitter": 5,
  "state_file": "~/.cloudgpu/state.json",
  "notify": ["terminal"],
  "targets": [
    {"name": "mornai-4090", "platform": "mornai", "gpu": ["4090"]},
    {"name": "matpool-4090", "platform": "matpool", "gpu": ["4090", "A100"]},
    {"name": "gpugeek-bms", "platform": "gpugeek", "kind": "bms", "gpu": "RTX-4090-24G"}
  ]
}
```

需要登录的平台加 token 文件：

```json
{
  "platforms": {
    "autodl": {"token_file": "~/.cloudgpu/autodl.token"},
    "gpushare": {"token_file": "~/.cloudgpu/gpushare.token"},
    "gongji": {"token_file": "~/.cloudgpu/gongji.token"}
  }
}
```

token 只放在本机，权限 600：

```bash
# ~/.cloudgpu/autodl.token
chmod 600 ~/.cloudgpu/autodl.token
```

### Token 获取

| 平台 | 获取方式 |
|---|---|
| AutoDL | 登录 `autodl.com`，浏览器 DevTools Console 执行 `localStorage.getItem('token')`，复制结果 |
| 恒源云 | 登录 `gpushare.com`，DevTools → Application → Cookies，复制 `gpu_share_token` |
| 共绩算力 | 登录 `gongjiyun.com` → 头像 → API 密钥 → 快速模式 → 新建，复制 token |
| 晨涧云 / 矩池云 / GPUGeek | 只读监控不需要 token |

写入文件：

```bash
echo -n '你的token' > ~/.cloudgpu/autodl.token
echo -n '你的token' > ~/.cloudgpu/gpushare.token
echo -n '你的token' > ~/.cloudgpu/gongji.token
chmod 600 ~/.cloudgpu/autodl.token ~/.cloudgpu/gpushare.token ~/.cloudgpu/gongji.token
```

也可以不落文件，改用环境变量：

```bash
export CLOUDGPU_AUTODL_TOKEN='...'
export CLOUDGPU_GPUSHARE_TOKEN='...'
export CLOUDGPU_GONGJI_TOKEN='...'
```

Windows PowerShell 写文件：

```powershell
New-Item -ItemType Directory -Force "$env:USERPROFILE\.cloudgpu" | Out-Null
Set-Content -NoNewline "$env:USERPROFILE\.cloudgpu\autodl.token" "你的token"
```

### 按型号的示例配置

完整示例见 [`config.gpu.example.json`](config.gpu.example.json)。下面是 2026-12-06 用六个平台实时接口实测的型号对应。平台库存会变，名称以 `cloudgpu <platform> models` 输出为准。

| 目标型号 | AutoDL | 矩池云 | 晨涧云 | GPUGeek BMS | 恒源云 | 共绩 |
|---|---|---|---|---|---|---|
| 3090Ti | 未找到 | 未找到 | 未找到 | 未找到 | 未找到 | 未找到 |
| 3090 | `RTX 3090` | `NVIDIA GeForce RTX 3090` | `RTX3090` | `RTX-3090-24G` | `NVIDIA GeForce RTX 3090` | 当前无 |
| A100-32G | 无 32G；有 `A100-PCIE-40GB` | `NVIDIA A100-PCIE-40GB` | `A100_40` | 无 | `NVIDIA A100-PCIE-40GB` | 当前无 |
| A6000-48G | 未找到 | `NVIDIA RTX A6000` | 未找到 | 未找到 | 当前无 | 当前无 |
| 5090-32G | `RTX 5090` | `NVIDIA GeForce RTX 5090` | 未找到 | `RTX-5090-32G` | `NVIDIA GeForce RTX 5090` | `5090 x...` |
| 5090D-32G | `RTX 5090 D` | 未找到 | 未找到 | 未找到 | 未找到 | 未找到 |
| 4090-24G | `RTX 4090` | `NVIDIA GeForce RTX 4090` | `RTX4090` | `RTX-4090-24G` | `NVIDIA GeForce RTX 4090` | `4090 x...` |
| 4090S-48G | 无精确名称 | 未找到 | `RTX4090_48` | `RTX-4090-48G` | `NVIDIA RTX 4090`（48G） | `4090-48G x...` |
| 4080S-32G | 未找到 | 未找到 | `RTX4080S` | 未找到 | `NVIDIA GeForce RTX 4080 SUPER` | 当前无 |
| 4090D | `RTX 4090D` | 未找到 | 未找到 | 未找到 | 未找到 | 未找到 |

完整示例使用多个 target，每个平台按上表填型号：

```bash
cp config.gpu.example.json ~/.cloudgpu/config.json
cloudgpu doctor --config ~/.cloudgpu/config.json
cloudgpu watch  --config ~/.cloudgpu/config.json
cloudgpu tui    --config ~/.cloudgpu/config.json
```

常用组合：

```bash
# 只看 4090 和 5090
cloudgpu find --config ~/.cloudgpu/config.json --gpu 4090 --gpu 5090

# 只看 AutoDL 的 4090
cloudgpu watch --platform autodl --gpu "RTX 4090" --region 西北B区

# 只看恒源云的 4090（24G/48G 两个精确名称）
cloudgpu watch --platform gpushare --gpu "NVIDIA GeForce RTX 4090"
cloudgpu watch --platform gpushare --gpu "NVIDIA RTX 4090"

# 只看 GPUGeek BMS 的 4090
cloudgpu watch --platform gpugeek --kind bms --gpu RTX-4090-24G
```

实测说明：

- 恒源云的 `NVIDIA GeForce RTX 4090` 是 24G，`NVIDIA RTX 4090` 是 48G；A6000 当前没有在售。
- 共绩当前只有 4090 / 4090-48G / 5090 / 910B3；用 `4090 x` 匹配 24G 4090，避免和 `4090-48G` 重复。
- 3090Ti、A100-32G、5090D 在六个平台当前都没有精确匹配；A100 是 40G/64G/80G。

### 浏览模式：宽 target + Web 多选

默认只抓取配置里的 target，不会隐式抓全市场。如果只想浏览全市场，用 [`config.broad.example.json`](config.broad.example.json)：

```bash
cloudgpu web --config config.broad.example.json
```

这份配置为每个平台放了一个宽 target：

- `gpu: []`：不按型号过滤，抓取该平台当前可见型号
- `alert: false`：只用于展示，不发送有卡通知

Web 顶部新增两个多选筛选：

- **平台**：AutoDL / 恒源云 / 晨涧云 / 共绩 / 矩池云 / GPUGeek
- **型号**：把同型号同显存合并成一类，例如 `RTX 4090 24G`、`RTX 4090 48G`、`RTX 4090D 24G`

多选之间是“同类 OR、跨类 AND”：例如平台选 AutoDL + 矩池云，型号选 `RTX 4090 24G`，表示这两家的 24G 4090。TUI 保持原有单条件筛选，不做多选。

Web 表格保留两列：

- **型号**：平台原始名称，方便核对和复制
- **归一化**：按“基础型号 + 显存”合并后的名称，例如 `RTX 4090 24G`

筛选下拉只基于归一化列；选一次 `RTX 4090 24G` 就能覆盖所有平台的 24G 4090 写法。地区用搜索框过滤，不再单独占一个下拉。

Target 健康状态只在有异常时显示；全部正常时头部不再列出七行 target。

宽 target 会抓取更多数据，请求量比精确 target 高；如果只是等特定型号，继续用 `config.gpu.example.json` 这种精确 target。

常用字段：

| 字段 | 说明 |
|---|---|
| `interval` / `jitter` | 轮询间隔与随机抖动，默认 30 / 5 秒 |
| `notify` | `terminal`、`desktop`、`serverchan`、`pushplus`、`wxpusher`、`wecom` |
| `gpu` | 字符串或数组；多型号会分别查询后合并 |
| `kind` | 晨涧云 `cloud/container/both`；GPUGeek `cloud/bms/both` |
| `scope` | AutoDL `region/machine`；机器级支持价格/显存/内存/CUDA 过滤 |
| `max_price` | 最高价；cloud 为单卡时价，BMS 为整机月价 |
| `machine` | 指定机器 ID，精确匹配 |

AutoDL 机器级多型号示例：

```json
{
  "name": "autodl-4090",
  "platform": "autodl",
  "scope": "machine",
  "region": "西北B区",
  "gpu": ["RTX 4090", "RTX 4090D"],
  "max_price": 3.0
}
```

### 余额与到期提醒（可选）

默认关闭：不查账户、不查实例、界面不变。

买了 AutoDL 实例后，显式开启：

```json
{
  "platforms": {
    "autodl": {
      "token_file": "~/.cloudgpu/autodl.token",
      "show_balance": true,
      "min_balance": 20,
      "expiry_days": 3
    }
  }
}
```

开启后 TUI/Web 每 5 分钟查一次，最多影响余额卡片，不阻塞库存轮询；查询失败显示“余额未知”，不影响有卡提醒。绑定非 loopback 的 Web 不返回余额和到期信息。

## 命令

```bash
# 统一配置
cloudgpu doctor --config ~/.cloudgpu/config.json
cloudgpu find   --config ~/.cloudgpu/config.json
cloudgpu watch  --config ~/.cloudgpu/config.json
cloudgpu tui    --config ~/.cloudgpu/config.json
cloudgpu web    --config ~/.cloudgpu/config.json

# 单平台 watch
cloudgpu watch --platform autodl --gpu "RTX 4090" --region 西北B区
cloudgpu watch --platform gpushare --gpu 4090 --max-price 3
cloudgpu watch --platform gongji --gpu 4090
cloudgpu watch --platform matpool --gpu 4090
cloudgpu watch --platform gpugeek --gpu A100
cloudgpu watch --platform gpugeek --kind bms --gpu RTX-4090-24G

# AutoDL 实例
cloudgpu autodl instances
cloudgpu autodl instances --expiring 3
cloudgpu autodl balance
cloudgpu autodl balance --min 20
cloudgpu autodl stop  <实例UUID>              # dry-run
cloudgpu autodl stop  <实例UUID> --execute    # 真正关机
cloudgpu autodl start <实例UUID>
cloudgpu autodl start <实例UUID> --execute
```

AutoDL 停止/开机默认 dry-run，执行前会检查实例 UUID；不提供释放命令，不自动充值。余额低于阈值时 `balance --min` 返回 3，适合 cron。

### AutoDL 受控抢卡（实验）

默认只做计划，`--shadow` 持续观察，`--execute` 才真实下单。必须给价格上限，并给尝试次数或截止时间。

```bash
# 只检查一次，不写订单
cloudgpu grab --config ~/.cloudgpu/config.json --target autodl-grab

# 持续观察，不消耗下单次数
cloudgpu grab --config ~/.cloudgpu/config.json --target autodl-grab --shadow

# 受控实单
cloudgpu grab --config ~/.cloudgpu/config.json --target autodl-grab \
  --execute --max-hourly 3.0 --max-attempts 10
```

结果不明进入 `review`，不自动重试；先运行 `cloudgpu autodl orders --reconcile`。`success` 是终态，重跑不会再次下单。清理本地状态：

```bash
cloudgpu grab reset --config ~/.cloudgpu/config.json --target autodl-grab
```

存在同名/同订单号记录时 reset 会拒绝，绝不删除订单。

## 界面

### Linux TUI

```bash
cloudgpu tui --config ~/.cloudgpu/config.json
```

| 按键 | 功能 |
|---|---|
| `q` | 退出 |
| `r` | 立即刷新 |
| `p` | 暂停/恢复 |
| `s` | 切换排序 |
| `1` `2` `3` `4` | 按按量/包日/包周/包月升序 |
| `/` | 搜索型号或地区 |
| `f` / `t` / `c` | 平台筛选 / target 筛选 / 清空 |
| `↑` `↓` / `j` `k` | 移动选中 |
| `PgUp` `PgDn` | 翻页 |
| `Home` `End` / `g` `G` | 顶部/底部 |
| `Enter` / `o` | 打开市场链接 |
| `?` | 帮助 |

宽终端显示右侧详情：价格方案、显存、机器、CPU、内存、磁盘、驱动、CUDA、BMS 整机字段。

### Linux Web

```bash
cloudgpu web --config ~/.cloudgpu/config.json --no-open
```

默认 `127.0.0.1:8787`。局域网访问：

```bash
cloudgpu web --config ~/.cloudgpu/config.json --host 0.0.0.0 --allow-lan
```

局域网模式没有登录鉴权，只应在可信网络使用；绑定非 loopback 时不返回余额和到期信息。

<img src="figs/image-2.png" alt="cloudgpu Web" width="860" />

### Windows 桌面

**下载与安装**

1. 从 GitHub Releases 下载 `cloudgpu-desktop.exe`，放到任意目录。
2. 双击运行，不需要安装 Python，也不需要命令行。
3. 如果自己打包，见下方“打包 exe”。

**加载配置**

1. 从仓库复制一份示例配置到本机，例如 `config.example.json` 或 `config.gpu.example.json`，按需修改 target 和平台 token 文件路径。
2. token 文件放在 `%USERPROFILE%\.cloudgpu\`，例如 `autodl.token`、`gpushare.token`、`gongji.token`，并设为仅本人可读。
3. 首次启动点“打开配置文件…”选择这份 JSON；之后启动会自动打开上次使用的配置。
4. 主界面“文件”菜单可以随时打开其他配置、重新加载或退出。

开发时仍可直接运行：

```powershell
cloudgpu desktop
# 或指定配置
cloudgpu desktop --config $env:USERPROFILE\.cloudgpu\config.json
```

桌面端支持平台、原始型号、归一化型号三组多选下拉（下拉内可搜索），以及关键词搜索、最高时价、点击表头排序；表格保留“型号”和“归一化”两列，直接显示按量/包日/包周/包月价格。选中任意行会从右侧弹出整高详情抽屉，列出平台字段、价格方案和监控状态；AutoDL 地区行可点“查询机器明细”下钻到具体机器，机器窗口左侧列表、右侧显示完整属性和价格方案，双击机器打开该机器的租用页。

“健康状态”页用表格展示每个 target 的状态、最后成功时间、错误次数和最近错误，最近错误列可横向滚动，双击行可查看完整错误。窗口大小和列宽保存在 `~\.cloudgpu\desktop.json`。

打包 exe：

```powershell
pip install pyinstaller
powershell -ExecutionPolicy Bypass -File scripts/build_windows.ps1
dist\cloudgpu-desktop.exe
```

## 安全

- 监控、TUI、Web、桌面默认只读，不调用下单、停止、pause 等写接口。
- 写操作必须显式 `--execute`；AutoDL 抢卡还必须给价格上限和尝试次数/截止时间。
- 结果不明记 `unknown`，不自动重试；未知订单会阻止新单，先对账。
- token、Cookie、私钥只从环境变量或 `~/.cloudgpu/` 下 600 权限文件读取。
- 认证失败、分页不完整、解析异常显示为错误，不会当成“无库存”。
- 超过 `max(2 × interval, 30s)` 没有成功刷新时，界面提示数据已过期。
- 不做支付、充值、自动释放；工具不保存银行卡或支付密码。

## 开发

```bash
python3 -m unittest discover -s tests -v
```

```text
cloudgpu/            CLI、adapter、watch、grab、TUI/Web/桌面
tests/               单元测试和夹具
scripts/             Windows 打包入口
config.example.json  示例配置
figs/                界面截图
```

平台接口来自各平台网页使用的接口，改版后可能失效。库存是查询时的快照，不保证租用瞬间仍有货。
