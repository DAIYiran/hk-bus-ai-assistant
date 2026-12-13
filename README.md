# 香港巴士 AI 助手 · Hong Kong Bus AI Assistant

A conversational web app for Hong Kong bus routes, stops, and estimated arrivals.
It combines KMB/LWB and Citybus open data, supports Chinese and English stop
search, and runs in local mode without an LLM API key.

## 项目亮点

- **官方开放数据**：接入香港特区政府 DATA.GOV.HK 发布的九巴及龙运（KMB/LWB）与城巴（CTB）数据，查询路线、站点及预计到站时间（ETA）。
- **双源路线查询**：跨 KMB/LWB 和 CTB 查询同一路线编号。当两边都有匹配时，界面标记联营并列出各营办商的路线方向。
- **模糊站名检索**：支持繁简转换、中英文站名匹配及常见异写，例如「尖沙嘴」与「尖沙咀」。
- **AI Tool Calling 与零密钥本地模式**：配置密钥后，模型通过工具查询巴士数据。未配置密钥或模型调用失败时，由本地规则解析问句并查询同一数据层。
- **对话式 Web 界面**：用自然语言提问，查看路线、候选站点和到站结果，并通过结果卡片继续查询。
- **定位附近车站**：点击「定位附近車站」并授权浏览器获取位置，或选择尖沙咀、旺角、中环示例。附近卡片显示直线距离，点选车站即可查实时班次。聊天也可问「附近有什麼車快到」或「1A 離我最近的站還有幾分鐘」。定位需要 HTTPS 或 localhost，清除定位后发送的新消息不再携带坐标。附近搜索覆盖九巴及龙运全部站点，以及缓存中仍有效的城巴站点。

## 系统架构

```mermaid
flowchart LR
    UI["对话式 Web UI"] --> API["FastAPI"]
    API --> AI["AI Tool Calling"]
    API --> Local["本地规则引擎"]
    AI -->|调用失败时降级| Local
    AI --> Registry["BusRegistry"]
    Local --> Registry
    API -->|REST 数据查询| Registry
    Registry --> KMB["KMB / LWB API"]
    Registry --> CTB["Citybus API"]
    KMB <--> Cache["本地 JSON TTL 缓存"]
    CTB <--> Cache
```

## 三步快速启动

在仓库根目录执行以下命令。需要 Python 3.9 或更新版本。留空 `LLM_API_KEY` 即可演示，巴士数据查询需要联网。

1. 创建并激活虚拟环境（macOS / Linux）。

   ```sh
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. 安装依赖。

   ```sh
   python -m pip install -r requirements.txt
   ```

3. 启动服务并访问 [本地演示](http://127.0.0.1:8000)。

   ```sh
   uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```

   也可直接运行 `./run.sh`。它优先使用 `.venv/bin/uvicorn`，也支持通过 `HOST` 和 `PORT` 调整监听地址。

### 五条实测问法

以下问法在无 LLM 密钥的本地服务上使用上游开放数据实测。ETA 随班次及查询时间变化。

| 问法 | 实测结果 |
| --- | --- |
| 1A 到尖沙咀碼頭還有幾分鐘？ | 返回九巴 1A 在尖沙咀码头一带的双向到站预测 |
| 查城巴 720 路線 | 返回城巴 720 往中环及嘉亨湾的路线与站序 |
| 101 聯營路線 | 标记联营，并列出九巴及城巴的 101 路线 |
| 旺角站有什麼車快到 | 匹配旺角站，显示多条路线的预计到站时间 |
| A21 去機場 | 返回城巴 A21 机场方向及沿途站点 |

## 可选环境变量

| 变量 | 默认值 | 用途 |
| --- | --- | --- |
| `LLM_API_KEY` | 空 | 设置后启用模型 Tool Calling。留空即使用本地模式 |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | 支持 Tool Calling 的 OpenAI 兼容 API 根地址 |
| `LLM_MODEL` | `gpt-4o-mini` | 服务商提供的模型 ID |
| `CACHE_TTL_SECONDS` | `300` | 本地 JSON 缓存的有效秒数，接受非负整数。ETA 由上游接口查询 |

应用读取进程环境变量。可参考 [`.env.example`](.env.example) 创建 `.env`，在本地启动前执行 `set -a; . ./.env; set +a`。Docker 可使用 `--env-file .env`，Render 可在服务的 **Environment** 设置中直接配置。

## REST API

启动后可在 [Swagger UI](http://127.0.0.1:8000/docs) 交互试用。

| 方法 | 路径 | 输入和返回内容 |
| --- | --- | --- |
| GET | `/api/health` | 服务状态、配置模式及营办商代码 |
| POST | `/api/chat` | JSON 请求体必填 `message`，可同时提供 `latitude` 和 `longitude` 查询当前位置。返回回答、模式及相关结构化结果 |
| GET | `/api/routes/{route_no}` | 路线详情、站序和联营标记。可选 `operator`、`direction`、`service_type` |
| GET | `/api/stops/search` | 必填 `q`，可选 `operator`。返回按匹配度排序的站点 |
| GET | `/api/stops/nearby` | 必填 `lat`、`lng`，可选 `radius_m`（默认 800）、`limit`（默认 8）、`operator`。返回按距离排序的 `nearby_stops`（每项含 `stop`、`distance_m`）及 `warnings` |
| GET | `/api/eta` | 必填 `operator`、`direction`、`route`、`stop_id`，可选 `service_type`。返回对应路线和站点的 ETA |
| GET | `/api/stop-eta/{operator}/{stop_id}` | 返回该营办商在指定站点的各路线预计到站时间 |

`operator` 可取 `KMB` 或 `CTB`，龙运数据包含在 KMB 数据源内。`direction` 可取 `outbound` / `inbound`，也接受 `O` / `I`。

## 验收测试

```sh
python3 scripts/verify.py
```

脚本优先使用 `.venv` 的 Python，运行单元及端到端集成测试。集成测试使用模拟上游数据验证五条界面示例，实时结果可在本地页面复查。

## 部署

### Docker

```sh
docker build -t hk-bus-ai-assistant .
docker run --rm -p 127.0.0.1:8000:8000 hk-bus-ai-assistant
```

打开 [本地容器演示](http://127.0.0.1:8000)。容器监听 `0.0.0.0`，端口由 `PORT` 指定，默认 8000。修改容器端口时，端口映射也要指向新的容器端口。

### Render 免费部署

1. 仓库发布后，在 Render Dashboard 选择 **New → Blueprint**，连接仓库并采用根目录的 [`render.yaml`](render.yaml)。
2. 部署 Blueprint。Render 会从 Dockerfile 构建免费 Web Service，注入 `PORT`，并访问 `/api/health` 检查服务状态。
3. 部署成功后打开 Render 提供的 `onrender.com` 地址。免费实例闲置后会休眠，唤醒需等待，磁盘缓存也可能随重启清空。 [Render 免费实例说明](https://render.com/docs/free) · [Blueprint 配置参考](https://render.com/docs/blueprint-spec)

## 数据来源与许可

- 香港特别行政区政府运输署通过 DATA.GOV.HK 发布九巴及龙运路线、站点及 ETA。原始数据由九龙巴士（一九三三）有限公司及龙运巴士有限公司提供。 [KMB/LWB 数据集](https://data.gov.hk/en-data/dataset/hk-td-tis_21-etakmb)
- 城巴有限公司在 DATA.GOV.HK 发布路线、站点及实时到站数据。 [Citybus 数据集](https://data.gov.hk/en-data/dataset/ctb-eta-transport-realtime-eta)
- 开放数据的知识产权归香港特别行政区政府及相关数据提供机构所有，数据使用遵循 DATA.GOV.HK 条款。 [开放数据使用条款](https://data.gov.hk/tc/terms-and-conditions)
- 本项目代码以 MIT License 发布，版权所有 © 2026 DAIYiran。 [MIT License](LICENSE)
