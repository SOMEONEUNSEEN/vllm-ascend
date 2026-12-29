# 分布式部署专项

适用于 PD、DP/EP/PP、多节点、launcher、KV connector、proxy，以及带部署脚本的配方。不要把“前端能显示两个角色”当作完整 PD，也不要因为 renderer 暂缺表示就推断 vLLM 缺少 runtime 能力。

## 拓扑与运行时 checklist

- [ ] PD01 明确 Prefill/Decode 的角色、独立 group、节点、每节点设备、TP/PP、global/local DP 和 EP。两个独立 DP2 group 不自动等于一个 global DP4 group。
- [ ] PD02 拓扑值经统一解析后为有效数值；metadata、CLI、connector peer 数和 proxy 使用同一结果。检查 hardware map 的未命中回退，不让对象或 NaN 漏进命令。
- [ ] PD03 区分 launcher 的本地进程个数与每个子进程的 runtime local-size。按所用 vLLM 版本验证 external rank 合同，不把两个不同层次的 DP 值机械互传。
- [ ] PD04 在每个独立服务内核对 global rank、start rank、rendezvous/master、RPC 与 HTTP 端口、设备切片，无重叠、越界或漏 rank。跨机通信地址可路由，端口冲突按同一主机、网络命名空间和实际监听地址判断。
- [ ] PD05 根据模型和版本检查 dense/MoE、TP/PP/EP 整除、MP/Ray、headless、internal/external/hybrid LB 的约束。不要将 MoE external-DP 配置自动推广到 dense 模型。
- [ ] PD06 connector 类名、模块注册、角色、engine ID、额外参数和软件版本匹配；core Mooncake 与 Ascend 的具体 connector 不是同一名字即可互换。
- [ ] PD07 区分 launch backend、KV connector、request router；不能仅按 Huawei brand 默认强制一种外部 launcher。内部 DP、D2RH 和多 group 需按真实 profile 处理。

## 完整执行合同 checklist

- [ ] PD08 launcher、模板及其参数位置/数量/类型有对应实现。生成可用模板，不把 rank 0 的具体命令冒充通用模板；七参数等约定按实际脚本核实，不硬编码历史合同。
- [ ] PD09 配置文件、镜像/依赖、模板和脚本均在消费者启动前准备，主机/容器执行位置、挂载路径和权限清楚；下载 launcher 不等于生成所有必要材料。
- [ ] PD10 readiness、proxy 后端列表、请求路由和停止/失败说明对应真实进程；只提供 P 或 D 一侧不能宣称完整 PD。
- [ ] PD11 UI、Copy、JSON、Markdown 与 URL round-trip 保留全部角色、artifact、env、启动次序及 connector/router 选择，不因 export parser 不认识新值而静默回退。
- [ ] PD12 按声明核对 NPU 配置证据。记录进程/rank/设备、所有后端健康、经 proxy 的请求、KV 传输与完成。没有该证据时标未验证，性能结论另需实际测量。

## 从教程还原全部启动组

先从原教程、脚本和作者实测分别列出每个角色的独立服务、物理主机、进程、rank 与 HTTP 监听，再对照最终 argv、env 和 Router。查目标版本的 `command-synthesis.js`、`instance-topology.js`、`pd-instances.js` 和 `ascend-pool-launch.js`，只对实际支持的路径应用下表。

| 启动方式 | 复核重点 |
| --- | --- |
| 普通 PD，每角色一组 | 展开 `node_commands[]`。核对角色的 nodes、模式、并行宽度、LB 及可见设备。切换 shared/dedicated、非连续 devices、point，检查分配和卡序。 |
| 独立多实例 `roles.<role>.instances` | 每组各自使用角色的 nodes 和 DP，重置 rank，核对 engine ID、组首、peer 拓扑。检查全部 `instances[].node_commands[]`，角色级命令可能仅对应选中组。测 point 替换整表、切共享主机以及 URL 的实例和节点索引。 |
| 固定池化部署 `pd_launch` | 按 `hosts` 和角色 `processes` 展开 `node_commands[].processes[]`。同一角色的进程共同组成一个服务。跨机 MP 的同一 group 共享 DP 段，只计一次。核对 `dp_start`、`local_dp`、`node_rank` 和物理主机，共机 P/D 按 host 和进程设备分配。 |

查教程里“在另一组机器重复”“另起一个服务”等手工步骤。若两组各用两台主机、每组只有组首提供 HTTP，Router 应覆盖两个组首。仅生成第一组，或把两组合成四节点单组，均需说明少了哪些后端。若配方明确只覆盖子集，按其实际声明评价。

## 并行宽度和实际监听

- **四轴**。每组需求为 DP × PP × PCP × TP。DCP 复用已有 rank，EP 另查分组。显式 `dp` 包括 `dp: 1`，可只用部分卡。查独立部署与 PD 对缺省 TP 的不同推导。按 MP 放置规则核对每机完整副本数或每副本所跨主机数、均匀分片和 dense 限制。仅推导式 DEP 在 PP1 铺满时用每机分配卡数 ÷ (TP × PCP) 验 local DP。数字 `--device-ids` 按有序可见设备索引还原物理卡。
- **HTTP 后端**。按角色、实例逐机列出服务地址和端口，与 Router 的主机/端口配对列表或动态注册结果比对总数、漏项和重复项。internal DP 常仅组首对外，headless 节点不注册为 HTTP 后端。external 核对每个 rank 或跨机副本首节点。多端口 supervisor 可能一条命令启动 N 个 local size 为 1 的子进程，逐个检查设备切片和 `base_port + local_rank`。查镜像内 `dp_supervisor` 及 Ascend 补丁是否生效。不要按 API 进程数推算后端数，也别把 DP RPC 或健康检查端口注册为推理服务。
- **地址和冲突**。区分本机 `--host`、`HCCL_IF_IP`、`VLLM_HOST_IP`、KV 广播地址和组首 master/DP 地址。核对 `$PREFILL_NODE_1` 与 `${PREFILL_NODE_1}` 在各组和各节点的展开，避免误改 NODE_10。按最终 connector 和传输方向展开 `kv_port` 派生的 worker/scheduler 监听，与同机 HTTP、RPC、master、supervisor、Router 比对。相同端口基值可在不同主机复用。离线只能推导应有监听，实测再用各主机日志、监听记录和代理请求核实。

## 可变拓扑与预设

1. 对照严格构建和用户入口。测默认、Baseline、point、角色模式、Router/connector、DCP 默认/显式/关闭。用步进按钮双向跨过不可用节点数，手输越界值并重放旧 URL。记录拒绝、`selection.adjusted`、实际命令和刷新后的状态，确认各实例索引与 rank 同步。能分配所需设备仍需检查模型约束。
2. **每次改节点或模式都重新验算**。按最终参数复核 TP、attention heads、PP 分层、PCP/DCP、draft TP、EP 组及 connector。启用 EPLB 时，查目标模型每种路由专家数、`--eplb-config` 与点号参数、冗余专家的显式值或自动推导。若该版要求均分，逐组验证 `(逻辑专家数 + 冗余专家数) % EP 组大小 == 0`。主模型与 draft 分开算。手写 PCP、固定 peer 数和默认点位的冗余数尤其容易随节点变化失效。
3. 若只改 Ascend，先验证现版 overlay 的结构化字段、精确硬件策略和占位符。确认哪些不支持组合仍可达。若需收窄交互入口，联动核对依赖的 preset/point、旧链接、教程与支持声明。不要把候选分支的节点限制当作现版能力。

## KV 连接和开关

- 查 `strategies/pd_cluster.yaml` 与有效 preset/point 的 Router、connector 资格。对照页面、JSON 的 `pd_connector` 与两端最终 `--kv-transfer-config`。递归展开 MultiConnector，对齐父子角色、方向、顺序、engine ID、两端 peer 的 DP/PP/PCP/TP/DCP 和端口。按目标版确认哪些字段自动补齐。普通 Ascend PCP 路径可查 `validateAscendPcp` 对 V2 首子项、Decode 附加 PreemptOffload、直连 Hybrid 的不同约束。
- 若 feature 通过 `kv_connector` 加入 HiSparse 等能力，分别切换 feature 与同一行的 KV Offload。检查硬件覆盖、`pd_roles`、传输与 offload 子项是否保留。按每副本的 host pool 及本机副本数核对内存。UI 显示 Off 时也查配置中固定的 connector。

## KV Pool 和多步部署

- **存取与传输**。核对 `single_engine_pool` 的 Store、`kv_both` 和直连请求。池化 PD 对每个进程区分实时 Mooncake 与 Store，允许仅 P 使用池。按最终实时 V2 layerwise push 核对 Decode-first proxy、回调地址与启动顺序，不能由 Store 的 layerwise 推断。非 layerwise Store 按主机、运行目录、lookup ID 与 DP index 查 IPC 冲突。
- **逐机执行**。沿容器、配置、池服务、`stages` 中的并发或顺序启动、就绪条件和代理逐项追踪。核对 `MOONCAKE_CONFIG_PATH` 或 `MMC_LOCAL_CONFIG_PATH` 指向该主机准备的文件。对比页面、Copy、Markdown、JSON 的配置正文、模板差异、警告和执行命令。单独复制 worker 时也要保留必要检查，`serve_argv` 仅供核对引擎参数。
- **Memcache**。区分新建和复用，逐台检查嵌入式客户端及独立 provider 的实际 INI。对照目标 SDK 和生成的保护逻辑。复用 SSD 查每份文件是否仅有一个显式 `ubsio.standalone.force_new_disk=false`。新建查初始化默认值、拒绝覆盖、清盘警告及重启复用步骤。DRAM 先查 `ock.mmc.local_service.storage.enabled` 是否启用 SSD，不能凭未生效的初始化键判定会清盘。只用临时样本和 stub，不操作真实盘。
- **模板与作用域**。对照 SDK 版本、schema、`validatePoolPreset`、模板加载器和生成文件。分别试单一 `mmc.conf`、拆分的 `mmc-meta.conf` / `mmc-local.conf` 及禁用值，以目标版本支持情况为准。模板名与输出角色分开核对。检查 `pool_config`、`pool_service` 的 host 存在、匹配角色且在 point 覆盖后仍生效。主机专用配置不能被同角色其他实例复用。注释示例另做隔离验证。
- **状态与证据**。切普通 PD、多实例、同 backend 不同池预设与 Off，重放 `pool_mode`，核对旧 rank 被清理、站点私有输入未入分享链接。分开记录启动、代理请求、跨角色传输、池命中、SSD 回读和性能。命中需排除本地缓存或重算。

## 离线验证如何有意义

对一组不对称角色和多节点 rank 做确定性检查。例如，用合成数据测试 P 的一台 16 设备 TP8/DP2，以及 D 的两台 16 设备 TP1/global DP32、每台 16 rank、起点 0/16。这个例子只验证算术和输出，不表示任何模型已能在该拓扑运行，也不涵盖 PP/EP 的全部约束。

- 捕获 launcher 调用 stub 的 argv、env、cwd、设备切片和模板参数，不启动模型服务。
- 校验文件引用先准备、同一文件内容与引用一致、同机监听不冲突、placeholder 明确。
- 检查不支持配置产生明确原因，而不是生成零 worker、缺角色命令或另一种部署。
- 共享逻辑修改必须加入 GPU/旧 scalar profile 对照；仅 Ascend fixture 通过不足以排除非 Ascend 回归。

## 归属与依赖判断

| 症状 | 应检查的边界 |
| --- | --- |
| YAML 已合法但 topology 未反映角色 TP/local DP | preset mounting、schema 与 resolver；raw args 不自动修改其他 metadata |
| 页面有脚本但 JSON/Markdown 没有 | shared render 的字段传递、序列化及消费者，不先改模型内容掩盖 |
| 单独读 PR 内 YAML 测试通过，预览仍旧配置 | source precedence、source lock 与 assembly provenance |
| generator 不会输出已有 runtime flag | recipes 的表示/生成能力 |
| 当前镜像没有所需 connector 或模型 runtime | Ascend 版本/镜像或模型级 runtime 前置 |
| 公共 CLI/connector 扩展确实不能表达需求 | 固定版本最小复现，判断普通修复还是另行 vLLM 架构讨论 |

vLLM 的 DP supervisor、外部模块 connector 等能力要查目标版本，不写死“存在就必须替换 Ascend launcher”或“永远没有”。提出新的 core RFC 需要已经证明的接口缺口，而不是 renderer 字段缺失。
