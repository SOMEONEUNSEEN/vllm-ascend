# Ascend 配方命名与 RunBook 检视

本页按《Recipe 命名与 RunBook 内容规范》v2.17 第 2 章整理，保留原条款编号和跳号，包含 DP-7、D-12、D-13。仓库或用户提供可信规范来源时，联网检视每批核对一次版本和文件摘要，变更时读新正文及版本历史，注明适用版本。离线或缺少可核实来源时，按本页检查并注明基准为 v2.17。目录计数或示例与正文不一致时引用具体条款并说明差异，未能裁定之处交维护者确认。

## 范围和判定

- 对 `vllm-ascend/recipes/overlays/**/*.yaml` 的新增或修改对象启用。五个文本字段为 Variant 和 Preset 的 `label`、`description`，以及 Preset 的 `runbook`。改动结构化字段时也查相应文案是否失真。先看原始 overlay 的所有权，再看组装结果。仅给 owner 变体添加硬件覆盖时，不要求在 overlay 越权补写 owner 文本。其他仓库、完整 `models/` 与 points 的文本默认仅参照。
- 适用条款均为规范要求。新增和修改对象须按规范机检，未动的存量偏差单列整改。分别记录规范符合性、命令影响、仓库 CI 和真实验证证据。不能从规范推定 GitHub 已配置对应必需检查，也不能凭“只是文案”忽略违规。
- 确认有同版本、经检查的 `label_lint.py`、`desc_lint.py`、`runbook_lint.py` 或 CI 报告时核对其输入和结果。[本地预检](../scripts/check-overlay-text.py) 辅助定位可判定的子集。没有完整机检证据时标明缺口，继续逐项审查。规范示例自检不覆盖待审 PR。

先按 [定位脚本](../SKILL.md#定位脚本) 设置 `$scripts`。

~~~~bash
python -X utf8 "$scripts/check-overlay-text.py" HEAD.yaml --base BASE.yaml
~~~~

需要 Python 3.9+ 和 PyYAML。新增文件省略 `--base`。预检只读取文件，按 YAML 解析后的标量计字符。检查结果给出对象、字段起始行与规则号，长块内的具体行仍须按原文核对。退出 0 仅表示这个子集没有提示，1 表示有候选项（含存量），2 表示参数或输入错误。`also_in_base` 只按路径、规则和原因匹配，不能据此豁免变动的对象。先排除重复键、非法类型和组装失败。预检只对简单显式值估算主机数和上下文。精度、日期来源、真实 URL、角色分配、文字含义和实测一律追加人工取证。

## Variant 描述哪份权重

| 规则 | 检查与处理 |
| --- | --- |
| V-1、V-2、V-6、V-8、V-9 | 除 `default` 可省略外，展示名依次放精度、可选 MMDD、可选平台，用单个 ASCII 空格。确认基于 Ascend 量化时平台段只写 `(Ascend)`，原生 BF16/FP16 省略平台。去掉硬件代际、来源后缀、上下文、MTP、QuaRot、拓扑等文字。保留 YAML key 与旧链接。 |
| V-4、V-11 | 用 checkpoint、声明的 `precision` 和实际两侧权重验证。不要把 KV dtype 或计算 dtype 当权重。P/D 同精度写一组，异精度才写 `P W8A8 D W4A8 (Ascend)` 这样的两组。 |
| V-7 | 文件内按忽略大小写的 `model_id` 与相同 `precision` 分组，一份权重保留一条 Variant。规范要求硬件或参数差异由 Preset 承载。合并建议须核对 hub、revision、各硬件默认、覆盖、所有引用、旧 query 和独立导出。即使新版 renderer 能聚合共享 ID，规范仍单独判定。 |
| V-10 | 同文件、同精度有多个不同权重 ID 时，各自标明权重文件名或 checkpoint 版本自带的四位月日。只有一份可省略。禁止拿仓库创建、提交、模型发布或测试日期代填。确认权重未带日期时记 V-10，请发布方补齐。未取得来源时标待核。 |
| DV-1、DV-2、DV-6 | 描述最多 300 字符。交代发布方或量化来源、方法与精度，可补适用硬件、限制和选型提示。不复写平台括号。 |
| DV-3、DV-4、DV-5 | 测试环境、验证状态、覆盖、端口与依赖归 Runbook。去掉相对时间、命令、参数、代码块、教程和 issue 链接。 |
| DV-7 | 有 `model_id` 时，实际打开发布方的模型页，核对权重身份与权限，把唯一一条 ModelScope 或 Hugging Face 模型详情页原始 URL 放在末尾。不得按 hub 和 ID 拼接，下载页、文件页和组织页均不能代替。无 `model_id` 不写地址，DV-7 机检跳过，Runbook 不重复写权重页。 |

精度词限 `BF16 FP16 FP8 INT8 INT4 W8A8 W8A8C8 W4A8 W4A8C8 W4A4 W4A4C8 MXFP8 MXFP4 NVFP4 MXFP`。每组一至两词，激活精度在前，权重精度在后。`MXFP` 只与 `W8A8`、`W4A8` 或 `W4A8C8` 搭配。§2.1.3 有与 §2.1.1 相反的 MXFP 词序示例，预检只判搭配。检查 MMDD 月日范围和原始标记。

## Preset 描述哪个部署

形如 `Coding LowLatency 4 nodes PD Memcache 128K`。只写有依据的可选项。

| 规则 | 从配置复算 |
| --- | --- |
| P-1、P-6、P-7、P-8、P-9 | 顺序为可选场景、可选 SLA、节点数、模式、启用时的池后端、上下文。单空格、固定大小写、段不重复、最多 80 字符。不加硬件、精度、拓扑或版本。场景限 `AgentX Chat Coding RAG`，SLA 限 `LowLatency HighThroughput LongContext`，不能确认就省略。 |
| P-2 | `1 node` 或 `n nodes`。按物理主机数验证。`shared_node: true` 计一台。独占主机的角色按 `nodes × 实例数`，再合计两侧。同机分卡的实例不乘。没有角色节点数时查 `processes[].host` 去重，再查 `select.nodes`，最后回退 1。用真实主机分组排除重复。 |
| P-3 | `pd_cluster` 或含独立的 Prefill、Decode 两个角色用 `PD`。其余混部用 `Colocated`。同机分离也可能是 PD。 |
| P-4 | `ascend_store_memcache` 对应 `Memcache`，`ascend_store_mooncake` 对应 `MooncakeStore`。缺省、off 或 false 时还要查 `pd_launch.pool_config`、`pool_service` 和实际 Store。仅实时传输 Mooncake 不加池名。未列出的新后端不自造名称。 |
| P-5 | 按 base、variant 的 `extra_args`、策略覆盖、Preset、角色覆盖逐层取默认档的 `--max-model-len`，缺失再看 `model.context_length`。用有效整数 token 数除以 1024 四舍五入，正整数可算 `(tokens + 512) // 1024`。例如 133120 写 `130K`，1048576 写 `1024K`。不把 long_context 等 point 值写成主档标签。若两侧不一致或依赖动态值，列出证据再确认，勿猜。 |
| DP-1、DP-2、DP-6 | 描述最多 300 字符，说明几台、每台卡数、分工、切分和池化规模。只有同文件、同硬件、同 label、同 variants 集合才算撞名，允许保留同名，描述必须写出区别，不加新标签段，不点名其他 Preset。 |
| DP-3、DP-4、DP-5 | 不写成绩、排名、验证状态、命令、参数、链接、代码块或相对时间。可给使用限制，数据与口径移到配置解释。 |
| DP-7 | 对同时有 P/D 两角色的 Preset，用下面的拓扑写法。 |

## Runbook 逐项验收

- D-1、D-7 首行之后仅有两个二级标题，依次为 `## Deployment`、`## Config rationale`。无长度上限，去掉相对时间。比较 YAML 换行、页面和独立 Markdown，导出时标题可能降级。
- D-2、D-3、D-4 检查 YAML 解析后首行 `Measured on <硬件> with <镜像:tag>`。硬件写 910B、910C、950DT、950PR 等具体型号。完整整机名保留 Atlas 800 或 800I 的 A2/A3 后缀。镜像可带反引号，核对完整仓库、版本和硬件后缀，仅写 `latest` 不够。

没有匹配实测、换了镜像或只做过静态校验时，明确报告证据缺口，请补证或收窄声明。不能为了满足格式代写未经验证的 `Measured on`。首行格式合规和实测可信度分别判断。

**Deployment**

- D-9 核对依赖版本、准备、网络、端口、启动条件与就绪判据，至少有可定位的反引号参数、命令引用或端口。按 renderer 编写约定把可执行启动命令留在结构化生成流程，Runbook 写必需的现场条件和检查，避免重复一套会漂移的脚本。
- D-10 分离部署逐主机列谁监听、谁 headless、启动代理前哪些 HTTP 端口要就绪、在哪个 shell 清除代理环境。无 headless 时按条款明确写全部对外服务及端口，另查环境是否需清代理。按实际 Router 后端和进程表核实，DP rank、RPC、KV 端口都不能代替 HTTP。多网卡、同机分卡和多端口另查 [分布式专项](distributed.md)。
- D-11 有池化时核对软件门槛、参与节点与职责、元数据服务、端口、配置文件、启动前变量和每个 worker 的 DRAM/SSD 预留。核实新建与复用方式，配置解释部分还要说明池化取舍。非池化不要求补这些信息。

**Config rationale**

- X-0、X-1 必须有正文，至少两处反引号标记的实际参数或环境变量。解释切分、量化、KV dtype 及作用层、池化介质与取舍。不用别的 Preset 名称代替说明。给出实测数字的环境和口径，未测项标 `(待实测填写)`，与限制放在末尾。核对 Deployment 中的来源、启动和端口说明与 `source`、镜像、`router_port`、`env` 和 `args` 同步。
- D-12 与 DP-7 都要求先 Prefill 后 Decode，注明各侧物理 host 数和切分，禁用 `2P1D` 一类缩写。按 TP → DP → PCP → PP 排序，以 ` × ` 分隔。只列角色有依据的轴，无轴则省略 topo。同机多实例的 host 数仍为 1，括号写实例数。Runbook 补主机编号，有多个 point 逐点说明差异。正文条款顺序优先于顺序相反的示例。

~~~~text
Prefill: 2 hosts, topo TP1 × DP2 × PCP8; Decode: 1 host, topo TP2 × DP4.
Prefill: 2 hosts (P0-P1), topo TP1 × DP2 × PCP8; Decode: 1 host (D0), topo TP2 × DP4.
~~~~

**D-13 与改写回归**。同一 Runbook 全文去反引号、强调符和句末标点，折叠空白、忽略大小写后，比对至少六个词的句子，合并重复。按 base 逐句核对保留、迁移或有证据的纠错。旧段未被覆盖的有效句子原样迁入相应章节，不能靠同义改写或删段丢掉限定条件。重点查每台主机、逐 rank、默认关闭、图片上限、MTP 数、ReplaySSM 等限制。只改文案也要抽查默认、Baseline、命名 preset 与 point，确认命令没变且新文字描述正确。

## 报告

按 `文件:行号 → 对象和字段 → 规则号 → 原文/实际值 → 建议替换 → 依据或待补证` 给出意见。区分新违规、既有项、改写丢失信息和需要证据的事项。给英文原文的可粘贴替换句前先核实端口、拓扑、权重与版本。报告预检结果时说明适用范围和未覆盖条款。
