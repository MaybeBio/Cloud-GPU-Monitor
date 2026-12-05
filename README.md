# Cloud GPU Monitor

监控国内云 GPU 平台的空闲卡，支持 AutoDL、恒源云、晨涧云、共绩算力、矩池云和 GPUGeek。

提供 Linux 命令行、Linux 终端面板、Linux 网页面板和 Windows 桌面程序。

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
    {"name": "autodl-4090", "platform": "autodl", "scope": "machine", "region": "西北B区", "gpu": "RTX 4090"},
    {"name": "gpushare-4090", "platform": "gpushare", "gpu": "4090"},
    {"name": "gongji-4090", "platform": "gongji", "gpu": "4090"},
    {"name": "matpool-4090", "platform": "matpool", "gpu": "4090"},
    {"name": "gpugeek-a100", "platform": "gpugeek", "gpu": "A100", "region": "西北"}
  ]
}
```

AutoDL 的地区级接口只返回空闲/总数，不返回价格和机器详情。要看价格、包日/包周/包月方案和完整机器信息，AutoDL target 用 `scope: "machine"`，并指定一个地区和精确型号；多个型号/地区就配多个 target。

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

局域网模式没有登录鉴权，只应在可信网络使用。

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