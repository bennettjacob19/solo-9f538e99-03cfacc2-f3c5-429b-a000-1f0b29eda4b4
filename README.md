# 训练批次加载服务（Training Batch Loader）

图像训练在检查点写完前中断后，续训必须拿回**同一批增强图**。本服务用
FastAPI + Pillow 提供确定性的批次加载：训练端提交随机种子和批大小，服务
按种子打乱图序并随机裁切；批次按批号确认，确认状态写入 SQLite，重启后从
首个未确认批继续，且重取的图序、裁切坐标和图像字节完全一致。

在原有会话之上，训练端还可以**回报每批损失**，并按损失最高的一组图
**新开加练会话**：加练会话沿用原种子与批大小，只针对挑选出的原图名单，
走同一套取批/确认接口，重启后按名单与确认进度续取。

## 目录结构

```
.
├── app/
│   ├── batching.py      # 确定性引擎：种子→图序/裁切框/PNG 字节（纯函数）
│   ├── db.py            # SQLite 进度、确认、损失回报、加练名单（WAL，事务）
│   ├── addon.py         # 损失校验、按损失挑 K 张图、加练会话 id
│   ├── prefetch.py      # 2 线程池 + 每会话两槽预取 + 顺序交付门；损失/加练入口
│   └── main.py          # FastAPI 路由（/docs 可直接试）
├── samples/             # 固定样例图（10 张，确定性生成，尺寸 256~512）
├── scripts/
│   ├── generate_samples.py  # 重新生成样例图（带种子，可复现）
│   └── smoke_e2e.py         # 真实 uvicorn 进程的端到端冒烟
├── tests/               # pytest：引擎、管理器、HTTP、损失与加练
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## 快速开始（Docker Compose）

```bash
docker compose up --build
# 打开交互文档并在页面上直接发请求：
#   http://localhost:8000/docs
```

不使用 Docker 时：

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
IMAGE_DIR=./samples DB_PATH=./data/progress.db \
  uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## API（均在 /docs 可见可试）

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/sessions` | 提交 `{"seed": 42, "batch_size": 3}`，返回会话（同参数幂等，返回同一 `session_id`） |
| GET  | `/sessions` | 列出所有会话及进度（含 `kind`: `original`/`addon`） |
| GET  | `/sessions/{id}` | 会话详情（`next_batch` 即首个未确认批；加练会话另给 `source_session_id`、`selected_images`） |
| GET  | `/sessions/{id}/batches/next` | 取当前批（阻塞到备好；后批先备好也不提前交付）。原会话与加练会话都用它 |
| POST | `/sessions/{id}/confirm` | 检查点写完后确认 `{"batch_idx": n}` |
| POST | `/sessions/{id}/losses` | 回报一整个已确认批的损失 `{"batch_idx": n, "losses": [...]}` |
| GET  | `/sessions/{id}/losses/{batch_idx}` | 查看某批已存的损失与其对应的出图顺序文件名 |
| POST | `/sessions/{id}/addon` | 按损失从高到低挑 K 张原图，**新开**加练会话 `{"k": K}` |
| GET  | `/sessions/{id}/debug` | 查看两个工作槽的 queued/running/ready/error 状态 |
| GET  | `/health` | 存活探针（Compose/容器 HEALTHCHECK 用） |

批次响应中每张图给出文件名、原图尺寸、裁切左上角、224×224 PNG 的
base64 字节与 sha256，批次另有汇总 `batch_sha256`，方便训练端比对。

### 确认语义（不可跳批）

* 只允许确认 `next_batch` 指向的批号；确认未来批号返回 `409 gap`，游标不动。
* 重复确认已确认批号返回 `409 duplicate`，游标保持不变——**重复确认不会跳批**。
* 全部批确认后再取批返回 `409`。

### 损失回报（加练的数据来源）

`POST /sessions/{id}/losses` 的语义：

* **只收已确认批次**：未确认批返回 `409 {"code": "batch_not_confirmed"}`，
  不存在的批号返回 `404 batch_not_found`。
* `losses` 数组**按出图顺序**填（与批次响应 `items` 的顺序一致；响应里
  `images` 会回显这组文件名，可用 `GET .../losses/{batch_idx}` 复查）。
* 每个值必须是**有限且非负**的数字：负数、`NaN`、`Infinity`、布尔或字符串
  都返回 `422 invalid_loss`（超大整数同样拒绝）。
* 数量必须与实际出图数**完全一致**，否则 `422 loss_count_mismatch`。
* **整批回报成功才替换该批旧分数**：校验全部通过后，在单个
  `BEGIN IMMEDIATE` 事务里整行覆盖（`ON CONFLICT ... DO UPDATE`）；任何一项
  不通过都不会改动旧值，因此不存在“改了一半”的中间状态。
* 加练会话本身不再接受损失回报（`403 addon_session`），也不能再作为加练来源。

### 加练会话

`POST /sessions/{id}/addon {"k": K}`：

* 从**原会话**已回报损失的图里，按损失**从高到低**挑 K 张；**同分按文件名
  升序**。
* 已报损失的图**少于 K 张**时返回 `422 insufficient_losses`（K ≤ 0 由 schema 拒绝）。
* **挑图期间原会话照常可用**：取批、确认、更正损失都不受影响；挑图本身
  不写原会话任何状态。
* **快照语义**：每次挑图只读一次同一时刻的完整快照（单条 SQL 在库锁内
  执行 `batch_losses JOIN confirmations`，行只在整批回报提交后才存在），
  之后的选图**只依赖这份快照**，不会二次读取或增量合并。并发请求即使
  在快照之后又发生更正/确认，也不会改变这次挑图结果。
* **每次都另开会话**：同一来源、同一 K、同一名单再调一次也会得到新的
  `session_id`（带随机后缀），`next_batch` 从 0 开始，从首批开始。
* 加练会话**沿用原种子和批大小**，名单是挑出的原图文件名；取批/确认仍用
  原接口 `/sessions/{addon_id}/batches/next` 与 `.../confirm`。
* 加练会话**创建时固定原图名单**并落库：`sessions.selected_images` 保存名单，
  `sessions.manifest` 存该名单的指纹（文件名+大小）；重启后按该名单和确认
  进度续取，批次字节与重启前逐字节一致。名单内的文件若被删改，按坏图
  （`422`）处理，不会悄悄换图或改变批次划分。
* 加练会话的 `batch_size` 与原会话相同，因此 K 张图按原批大小重新分批，
  末批可能不足一批（例如 K=4、批大小 3 → 2 批，3 + 1）。

### 坏图处理

* 批次内任何图像无法解码（或短于 224px），返回 `422`，`bad_images` 列出
  全部问题文件名（basename），**游标不推进、不返回半成品**。
* 修好文件后再次调用 `.../batches/next` 即重试同一批（构建任务自动重新入队）。
* 注意：原会话基于建会话时的图像清单（文件名+大小的哈希）。中途增删文件会
  改变清单，修复坏图请**原地替换同名文件**；需要换数据集时请新建会话。
  加练会话只校验其固定名单，目录里其他文件的增删不影响它。

## 确定性是怎么保证的

1. 文件名按字典序排序，消除目录读取顺序的不确定性；
2. 打乱顺序 = `random.Random(seed).shuffle(indices)`，只依赖种子与文件数；
3. 每张图的裁切流独立派生：`Random("crop:{seed}:{batch_idx}:{index}")`，
   其他批次增删不影响本批裁切框；
4. Pillow 固定 `convert("RGB")`、固定 224×224、固定 PNG 保存参数
   （`compress_level=6`），输出字节跨进程/重启一致；
5. 增强字节不入库，SQLite 只存会话与确认状态，重启后按同样参数重建即得
   同样字节。测试已对“重启前后逐字节 sha256 一致”做了实测。
6. 加练会话把挑出的名单当作“图像集合”参与同一套派生（名单按文件名排序后
   用原种子打乱、批号/槽位派生裁切），因此其批次字节同样可跨重启复现。

## 并发模型（2 线程 + 预取 + 顺序门）

* 进程级 `ThreadPoolExecutor(max_workers=2)`，全局限流，任何时刻最多两个
  批次在构建。
* 每个会话最多占两个槽：当前批 `next_batch` 与紧接的 `next_batch+1`，
  建会话/确认后立即补槽，两个线程可同时准备当前批和后批。
* **交付门**：取批接口只交付 `next_batch` 对应 future；后批即使先 ready
  也留在槽里等待，当前批确认、游标前进后才会被交付。
* 构建失败的 future 会被摘除并在下次请求时重新提交（同一确定性批次）。

## SQLite 与重启

* `sessions(next_batch, source_session_id, selected_images, ...)` +
  `confirmations` + `batch_losses(session_id, batch_idx, losses, images)` 表，
  WAL 模式、`synchronous=FULL`；确认在 `BEGIN IMMEDIATE` 短事务内同时写确认
  记录和推进游标；损失回报同样整行事务覆盖。
* 旧库升级：启动时 `ALTER TABLE` 补加 `source_session_id` /
  `selected_images` 两列（幂等），无需手工迁移；`batch_losses` 表
  `CREATE TABLE IF NOT EXISTS` 自动建好。
* 启动时 `restore()` 读取所有会话，按各自 `next_batch` 重新预取两槽。
  原会话按全目录清单校验；加练会话按**创建时固定的名单指纹**校验，
  目录里增删无关文件不影响它。
* 数据库与样例挂载于独立路径（`/data/db/progress.db`、`/data/samples`），
  避免卷嵌套遮蔽。

## 实测结果

### 单元/集成测试（pytest，24 项全部通过）

```
python -m pytest tests/ -q
# 24 passed in ~2.6s
```

覆盖：种子确定性、跨构建字节一致、不同种子产生不同顺序/裁切、短末批、
坏图文件名上报、gap/duplicate 确认语义、管理器重启续训与字节一致、
两槽预取与顺序门、坏图修复后同批重试、HTTP 422/409/404、全量完成；
以及损失回报（仅已确认批、出图顺序、有限非负、数量一致、整批原子替换、
失败不改旧值）、K 挑图（损失降序、同分按文件名升序、不足 K 拒绝）、
加练会话（每次新建、首批开始、沿用种子/批大小、原接口续跑、名单固定、
重启续取）、以及**挑图进行中**原会话仍可取批/确认/更正损失的并发测试。

### 端到端冒烟（真实 uvicorn 子进程，`scripts/smoke_e2e.py`，全 PASS）

原有场景（预取顺序门、重复/跳批确认、未确认批重启逐字节一致、坏图 422
与修复重试）保持全部通过，新增：

* 未确认批回报损失 → `409 batch_not_confirmed`；确认后按出图顺序回报成功，
  响应 `images` 与批次 `items` 文件名一致；
* 数量不符 / 负数 → `422`，且旧分数保持不变（整批原子性）；
* K 超过已报损失张数 → `422 insufficient_losses`；
* **更正前**开加练：按当时的损失（2.0/1.0 优先）；挑图期间原会话仍能取
  下一批并确认；随后**更正两批损失**再开加练：新会话按更正后的分数
  （9/8/7 优先）重新挑图，与上一次是**不同**的 `session_id`；
* 加练会话首批为 3 张、末批 1 张，只包含名单内的图；加练会话拒绝损失回报；
* **加练会话确认到一半后重启**：名单、`next_batch` 与批次字节/文件名/
  裁切/哈希与重启前完全一致，续确认到 409；原会话的损失分数重启后仍在。

### 并发压力（两会话同时预取）

包装构建函数计数实际并发，断言峰值不超过 2；两会话各自槽位均为
`{0,1}`，且跨会话交付仍严格按批 0→批 1 顺序。结果：
`CONCURRENCY OK (max simultaneous workers never exceeded 2)`。

复现（本环境未装 Docker，以下为本地直跑）：

```bash
python -m pytest tests/ -q
python -I scripts/smoke_e2e.py
```

## 待补项 / 已知边界

1. **本机未装 Docker**，`docker compose up --build` 未在本环境实跑；
   Compose 已通过 YAML 结构核对，挂载点与环境变量与本地冒烟一致，
   需在有 Docker 的机器上做一次容器内验收。
2. 批次图像以 base64 内嵌 JSON，单机样例集足够；超大批/高分辨率场景应
   改为二进制下载端点（如 `/batches/{idx}/items/{n}`）并加压缩。
3. 取批接口在线程池 future 上同步阻塞（FastAPI 线程池承载），当前两线程
   模型下没问题；多会话高并发时应换成 `asyncio` + `run_in_executor` 并
   增加请求级超时/取消。
4. 目前无认证与多租户隔离；训练端与服务默认部署在可信内网。
5. 加练会话按创建时名单固定；若名单内文件被删除或改坏，取批会按坏图
   返回 `422`（游标不动，修复同名文件后重试），而不会悄悄换图。
6. 加练会话不接收损失回报（其损失对“再挑图”没有定义）；如需二级加练，
   需要另行设计来源语义。
7. 样例清单变更（增删/替换文件导致大小变化）会改变原会话的 `manifest`
   与派生 `session_id`；已持久化会话仍按旧清单重建，若文件被删会在构建期
   报坏图。数据集轮换建议显式新建会话，后续可加清单版本校验接口。
8. 裁切固定 224×224；若需要可配置裁切尺寸，应纳入会话参数并参与
   `session_id` 派生，避免同种子下参数漂移。
