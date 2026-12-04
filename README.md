# Cloud GPU Monitor

统一的国内云 GPU 算力平台空闲监控工具。支持 AutoDL、恒源云（GpuShare）、晨涧云（MornAI）、共绩算力、矩池云（Matpool）、GPUGeek，提供 CLI、Linux TUI、Linux Web 和 Windows 桌面程序。

目标：实时看到“哪个平台、哪个地区、哪种型号的卡有空闲”，并可在显式确认下安全下单/管理实例。

## 形态

- **Python/Linux CLI**：`cloudgpu` 命令，查询、统一配置 watch、下单/实例管理。
- **Linux TUI**：`cloudgpu tui`，curses 终端面板，适用于 ubuntu-server 等无桌面环境。
- **Linux Web**：`cloudgpu web`，本机端口提供浏览器面板，默认只监听 loopback。
- **Windows GUI**：Tkinter 桌面程序，可用 PyInstaller 打包为 `cloudgpu-desktop.exe`。

## 环境要求

- Python 3.9+
- 无第三方运行时依赖
- Linux TUI 需要可用的 `curses` 终端；Windows 桌面需要 Tkinter（官方 Python 自带）
- Windows 打包需要 PyInstaller

## 安装

发布到 PyPI 后，推荐用 pipx 或 uv 安装 CLI：

```bash
pipx install cloudgpu
# 或
uv tool install cloudgpu
# 或安装到当前 Python 环境
pip install cloudgpu
```

当前仓库版本可以直接从 GitHub 安装：

```bash
pipx install "git+https://github.com/MaybeBio/Cloud-GPU-Monitor.git"
# 或
pip install "git+https://github.com/MaybeBio/Cloud-GPU-Monitor.git"
```

本地开发用可编辑安装：

```bash
git clone https://github.com/MaybeBio/Cloud-GPU-Monitor.git
cd Cloud-GPU-Monitor
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

不安装也能在仓库根目录直接运行：

```bash
python3 -m cloudgpu tui --config ~/.cloudgpu/config.json
```

如果系统缺少 venv：

```bash
sudo apt install python3-venv
```

安装后可用 `cloudgpu` 和 `cloudgpu-desktop` 命令。

## 配置

复制示例配置：

```bash
mkdir -p ~/.cloudgpu
chmod 700 ~/.cloudgpu
cp config.example.json ~/.cloudgpu/config.json
```

编辑 `~/.cloudgpu/config.json`，按需增加 target。示例只使用匿名平台；AutoDL、恒源云、共绩需要额外配置 token。

带 token 平台的配置示例：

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
    {"name": "autodl-4090", "platform": "autodl", "scope": "region", "gpu": ["4090"]},
    {"name": "gpushare-4090", "platform": "gpushare", "gpu": "4090"},
    {"name": "gongji-4090", "platform": "gongji", "gpu": "4090"},
    {"name": "matpool-4090", "platform": "matpool", "gpu": "4090"},
    {"name": "gpugeek-a100", "platform": "gpugeek", "gpu": "A100", "region": "西北"}
  ]
}
```

token 文件只放在本机，权限 600：

```bash
printf '%s' '你的token' > ~/.cloudgpu/autodl.token
chmod 600 ~/.cloudgpu/autodl.token
```

不要把 token 写进配置、README、issue、日志或提交。

## 使用

### 安全检查

```bash
cloudgpu doctor --config ~/.cloudgpu/config.json
cloudgpu doctor --config ~/.cloudgpu/config.json --check-api
```

检查配置、凭据、文件权限、未解决订单/pending、TTL 台账和只读接口可达性。

### Linux TUI

```bash
cloudgpu tui --config ~/.cloudgpu/config.json
```

可选启动筛选：

```bash
cloudgpu tui --config ~/.cloudgpu/config.json \
  --gpu 4090 --min-free 1 --max-price 3 --sort price-asc
```

键位：

- `q` 退出，`r` 立即刷新，`p` 暂停/恢复
- `s` 切换排序
- `/` 搜索型号/地区
- `f` 平台筛选，`t` target 筛选，`c` 清空
- `↑/↓` 滚动，`PgUp/PgDn` 翻页，`Home/End` 顶部/底部
- `?` 帮助

必须在真实交互终端中运行；SSH 登录服务器后直接执行。不要通过 pipe、`nohup` 或 CI 运行。

### Linux Web

```bash
cloudgpu web --config ~/.cloudgpu/config.json --no-open
```

默认监听 `127.0.0.1:8787`。如果浏览器在本地电脑、服务在远程服务器，推荐 SSH 隧道：

```bash
ssh -L 8787:127.0.0.1:8787 用户@服务器
```

然后打开 `http://127.0.0.1:8787/`。

局域网访问需要显式开启：

```bash
cloudgpu web --config ~/.cloudgpu/config.json --host 0.0.0.0 --allow-lan
```

当前局域网模式没有鉴权，只应在可信网络使用。

### Windows GUI

开发环境直接运行：

```powershell
cloudgpu desktop --config $env:USERPROFILE\.cloudgpu\config.json
```

打包 exe（在 Windows 上）：

```powershell
pip install pyinstaller
powershell -ExecutionPolicy Bypass -File scripts/build_windows.ps1
```

产物为 `dist\cloudgpu-desktop.exe`。本项目不使用 GitHub Actions，exe 在 Windows 本机构建。

### CLI 查询与监控

```bash
cloudgpu find --config ~/.cloudgpu/config.json
cloudgpu watch --config ~/.cloudgpu/config.json

cloudgpu autodl offers --region 西北B区 --gpu "RTX 4090"
cloudgpu matpool machines --gpu 4090
cloudgpu gpugeek offers --min-free 0
```

### 下单与实例

AutoDL 与共绩的写操作默认 dry-run，只有显式 `--execute` 才会真实创建；执行必须给价格上限。

```bash
# AutoDL：默认只打印候选和报价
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

## 安全约定

- 监控默认只读；展示层不提供下单/停止按钮。
- 下单默认 dry-run；`--execute` + `--max-hourly` 才真实创建。
- 提交前重新核对库存、价格、镜像兼容性；结果不明记 `unknown`，绝不自动重试。
- 有未解决订单/pending 时拒绝新单，需先 `--reconcile`。
- token、Cookie、私钥只从环境变量或 `~/.cloudgpu/` 下 600 权限文件读取，绝不写入日志/状态/通知/提交。
- 失败关闭：认证失败、分页不完整、解析异常不得当成“无库存”。
- 数据过期会在 TUI/Web/GUI 中提示；超过 `max(2×interval, 30s)` 未成功刷新即标记过期。

## 发布到 PyPI

首次发布前确认版本号、README 和依赖：

```bash
python -m pip install -e ".[dev]"
python -m build
python -m twine check dist/*
```

上传（需要 PyPI API token，按提示输入用户名 `__token__`）：

```bash
python -m twine upload dist/*
# 或
uv publish
```

发布后打 tag：

```bash
git tag v0.1.0
git push origin main --tags
```

用户安装：

```bash
pipx install cloudgpu
uv tool install cloudgpu
```

更新版本时修改 `pyproject.toml` 的 `version`，重新 build/upload；源码更新仍走 GitHub。

## 测试

```bash
python3 -m unittest discover -s tests -v
```

## 目录

```text
cloudgpu/            # CLI、adapter、watch、下单、TUI/Web/桌面
tests/               # 单元测试与夹具
scripts/             # Windows 构建入口
config.example.json  # 示例配置
```

## 说明

- 平台接口来自网页自用接口，可能随平台改版失效；失败会明确报错，不会伪装成空库存。
- 库存是快照，不保证租用瞬间仍有货。
- 本项目不包含任何凭据；请自行申请平台 token 并本地保存。
