# Cloud GPU Monitor

监控国内云 GPU 平台的空闲卡，支持 AutoDL、恒源云、晨涧云、共绩算力、矩池云和 GPUGeek。

提供 Linux 命令行、Linux 终端面板、Linux 网页面板和 Windows 桌面程序。

主要能力：

- 六平台只读库存监控：AutoDL、恒源云、晨涧云、共绩算力、矩池云、GPUGeek
- 统一 target 配置：多型号、地区、同机空闲数、价格/显存/内存/CUDA 上限、指定机器
- 边沿触发告警：无卡到有卡通知一次，状态落盘，失败关闭
- 逐 target 健康状态：最后成功时间、错误次数、数据过期
- Linux TUI / Web 详情：按量、包日、包周、包月价格和平台特有字段
- GPUGeek BMS 整机月租库存，月价只在 MONTH 列和详情展示
- AutoDL 实验性受控抢卡，默认 plan/shadow；AutoDL 停止/开机/余额命令，默认 dry-run

## 安装

从 PyPI 安装：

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
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

不安装也可以直接在仓库根目录运行：

```bash
python3 -m cloudgpu tui --config ~/.cloudgpu/config.json
```

## 配置

创建配置目录：

```bash
mkdir -p ~/.cloudgpu
chmod 700 ~/.cloudgpu
cp config.example.json ~/.cloudgpu/config.json
```

`config.example.json` 只包含匿名平台。需要 AutoDL、恒源云或共绩时，在配置里加 token 文件：

```json
{
  "interval": 30,
  "jitter": 5,
  "state_file": "~/.cloudgpu/state.json",
  "notify": ["terminal"],
  "platforms": {
    "autodl": {"token_file": "~/.cloudgpu/autodl.token"},
    "gpushare": {"token_file": "~/.cloudgpu/gpushare.token"},
    "gongji": {"token_file": "~/.cloudgpu/gongji.token"}
  },
  "targets": [
    {"name": "mornai-4090", "platform": "mornai", "gpu": ["4090"]},
    {"name": "autodl-4090", "platform": "autodl", "scope": "machine", "region": "西北B区", "gpu": ["RTX 4090", "RTX 4090D"]},
    {"name": "gpushare-4090", "platform": "gpushare", "gpu": ["4090", "A100"]},
    {"name": "gongji-4090", "platform": "gongji", "gpu": "4090"},
    {"name": "matpool-4090", "platform": "matpool", "gpu": "4090"},
    {"name": "gpugeek-cloud", "platform": "gpugeek", "gpu": "A100", "region": "西北"},
    {"name": "gpugeek-bms", "platform": "gpugeek", "kind": "bms", "gpu": "RTX-4090-24G"}
  ]
}
```

`gpu` 可以写字符串或数组。AutoDL 地区级接口只返回空闲/总数，不返回价格和机器详情；要看价格、包日/包周/包月方案和完整机器信息，AutoDL target 用 `scope: "machine"`，指定一个地区，可以写多个型号。其他平台同样支持多型号，watch 会按型号分别查询后合并。

GPUGeek 的 `kind` 可选 `cloud`（默认）、`bms`、`both`。BMS 是整机月租库存，接口只返回可用数和整机月价，因此 `total` 为空、`HOUR/DAY/WEEK` 显示 `-`，`MONTH` 显示整机月价。BMS 价格筛选按整机月价解释。

AutoDL 抢卡配置要求恰好一个 region 和一个 gpu 型号：

```json
{
  "name": "autodl-grab",
  "platform": "autodl",
  "scope": "machine",
  "region": "西北B区",
  "gpu": "RTX 4090",
  "grab": {
    "image": "base-image-...",
    "count": 1,
    "max_hourly": 3.0,
    "max_attempts": 10
  }
}
```

token 只放在本机，文件权限设为 600：

```bash
printf '%s' '你的token' > ~/.cloudgpu/autodl.token
chmod 600 ~/.cloudgpu/autodl.token
```

不要把 token 写进配置、日志或提交记录。

## 使用

先检查配置和凭据：

```bash
cloudgpu doctor --config ~/.cloudgpu/config.json
```

只检查本地配置、token、权限和台账。要顺便检查平台接口：

```bash
cloudgpu doctor --config ~/.cloudgpu/config.json --check-api
```

### Linux 终端面板

```bash
cloudgpu tui --config ~/.cloudgpu/config.json
```

启动时可以直接筛选：

```bash
cloudgpu tui --config ~/.cloudgpu/config.json \
  --gpu 4090 --min-free 1 --max-price 3 --sort price-asc
```

按键：

| 按键 | 功能 |
|---|---|
| `q` | 退出 |
| `r` | 立即刷新 |
| `p` | 暂停/恢复自动刷新 |
| `s` | 切换排序 |
| `1` `2` `3` `4` | 按按量/包日/包周/包月升序排序 |
| `/` | 搜索型号或地区 |
| `f` | 切换平台筛选 |
| `t` | 切换 target 筛选 |
| `c` | 清空筛选 |
| `↑` `↓` / `j` `k` | 移动选中 |
| `PgUp` `PgDn` | 翻页 |
| `Home` `End` / `g` `G` | 跳到顶部/底部 |
| `Enter` / `o` | 打开选中资源的链接 |
| 鼠标左键 | 点击选中行 |
| `?` | 帮助 |

宽终端会显示右侧详情面板，包括按量/包日/包周/包月/包年价格、显存、机器、CPU、内存、磁盘、驱动、CUDA 和链接；窄终端自动只显示列表。

TUI 需要在交互终端里运行。SSH 登录服务器后直接执行，不要通过管道、`nohup` 或 CI 运行。

### Linux 网页面板

```bash
cloudgpu web --config ~/.cloudgpu/config.json --no-open
```

默认监听 `127.0.0.1:8787`。如果服务在远程服务器，推荐用 SSH 隧道：

```bash
ssh -L 8787:127.0.0.1:8787 用户@服务器
```

然后在本机浏览器打开 `http://127.0.0.1:8787/`。

需要在局域网直接访问时：

```bash
cloudgpu web --config ~/.cloudgpu/config.json --host 0.0.0.0 --allow-lan
```

局域网模式没有登录鉴权，只应在可信网络使用。绑定非 loopback 时，Web 面板不会返回 AutoDL 余额和到期实例信息；需要这些信息请在服务器本机用 loopback 打开。

### Windows 桌面程序

开发环境直接运行：

```powershell
cloudgpu desktop --config $env:USERPROFILE\.cloudgpu\config.json
```

打包 exe：

```powershell
pip install pyinstaller
powershell -ExecutionPolicy Bypass -File scripts/build_windows.ps1
```

生成 `dist\cloudgpu-desktop.exe`，双击或带配置运行：

```powershell
dist\cloudgpu-desktop.exe --config $env:USERPROFILE\.cloudgpu\config.json
```

### 查询和监控

```bash
cloudgpu find --config ~/.cloudgpu/config.json
cloudgpu watch --config ~/.cloudgpu/config.json

cloudgpu autodl offers --region 西北B区 --gpu "RTX 4090"
cloudgpu matpool machines --gpu 4090
cloudgpu gpugeek offers --min-free 0
```

### AutoDL 抢卡实验功能

AutoDL 抢卡默认只做计划，`--shadow` 持续观察，`--execute` 才会真实下单。必须给价格上限，并给尝试次数或截止时间。

```bash
# 只检查一次候选，不写订单
cloudgpu grab --config ~/.cloudgpu/config.json --target autodl-grab

# 持续观察，不消耗下单次数
cloudgpu grab --config ~/.cloudgpu/config.json --target autodl-grab --shadow

# 受控实单
cloudgpu grab --config ~/.cloudgpu/config.json --target autodl-grab \
  --execute --max-hourly 3.0 --max-attempts 10
```

结果不明时进入 `review`，不会自动重试；先运行 `cloudgpu autodl orders --reconcile`。`success` 是终态，重跑不会再次下单。确实需要清理本地抢卡状态时用：

```bash
cloudgpu grab reset --config ~/.cloudgpu/config.json --target autodl-grab
```

只要存在同名/同订单号的订单记录，reset 就会拒绝，绝不删除订单。

### AutoDL 实例管理

停止和开机默认 dry-run，必须显式 `--execute`。不提供释放命令，释放仍在控制台手工操作。

```bash
cloudgpu autodl stop <实例UUID>
cloudgpu autodl stop <实例UUID> --execute
cloudgpu autodl start <实例UUID>
cloudgpu autodl start <实例UUID> --execute
cloudgpu autodl instances
cloudgpu autodl balance
cloudgpu autodl balance --min 20
```

`balance` 显示现金余额和代金券；`--min` 低于阈值返回 3，适合 cron。工具不充值、不保存支付信息。`instances` 在平台返回到期时间时显示，否则为 `-`。

`instances --expiring 3` 只列出 3 天内到期的实例，适合做到期提醒。

TUI/Web 默认不显示余额和到期，也不会查询账户。买了实例后，在 AutoDL 平台配置里显式开启：

```json
"platforms": {
  "autodl": {
    "token_file": "~/.cloudgpu/autodl.token",
    "show_balance": true,
    "min_balance": 20,
    "expiry_days": 3
  }
}
```

开启后 TUI/Web 每 5 分钟查一次：没有实例时隐藏余额/到期信息；有实例时显示余额和即将到期数量，余额低于阈值显示提醒。余额接口失败只显示“余额未知”，不影响库存监控。默认关闭时零请求、界面不变。

### 下单和实例

AutoDL 和共绩默认只做 dry-run，加 `--execute` 才会真实创建。执行时必须给价格上限。

```bash
# AutoDL：查看候选和报价
cloudgpu autodl buy --gpu "RTX 4090" --image <镜像ID> --max-hourly 5

# 真实下单
cloudgpu autodl buy --gpu "RTX 4090" --image <镜像ID> --max-hourly 5 --execute
cloudgpu autodl instances
cloudgpu autodl orders --reconcile

# 共绩
cloudgpu gongji deploy --gpu "RTX 4090" --image <镜像> --max-hourly 5
cloudgpu gongji deploy --gpu "RTX 4090" --image <镜像> --max-hourly 5 --execute
cloudgpu gongji tasks --reconcile
cloudgpu gongji ttl sweep --execute
```

## 安全

- 监控、TUI、Web、Windows 桌面都只读，不会下单或停止实例。
- AutoDL 抢卡是实验功能，默认不用；只在 AutoDL、已有余额、显式 `--execute` 时工作。不充值、不保存支付信息、不自动释放。
- 下单默认 dry-run，执行需要 `--execute` 和 `--max-hourly`。
- 提交前会重新检查库存、价格和镜像兼容性。结果不明会记 `unknown`，不自动重试。
- 有未解决订单或 pending 时，新的下单会被拒绝，先运行 `--reconcile`。
- token、Cookie、私钥只从本机环境变量或 `~/.cloudgpu/` 下 600 权限文件读取。
- 认证失败、分页不完整、解析错误会显示为错误，不会当成“无库存”。
- 超过 `max(2 × interval, 30s)` 没有成功刷新时，界面会提示数据已过期。

## 开发

```bash
python3 -m unittest discover -s tests -v
```

主要目录：

```text
cloudgpu/            CLI、平台 adapter、watch、下单、TUI/Web/桌面
tests/               单元测试和夹具
scripts/             Windows 打包入口
config.example.json  示例配置
```

平台接口来自各平台网页使用的接口，改版后可能失效。库存是查询时的快照，不保证租用瞬间仍有货。


# 示例展示

![alt text](image.png)

对照

![alt text](image-1.png)

![alt text](image-2.png)

![alt text](image-3.png)