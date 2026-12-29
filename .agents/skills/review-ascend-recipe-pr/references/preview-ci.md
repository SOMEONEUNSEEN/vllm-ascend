# CI、派发、预览与发布专项

普通复查先核实相关部署、检查与门禁。只有 workflow 变更或需要定位异常时才深入分段 checklist。

确定 PR 和版本后并行查两站的身份与可访问性、检查摘要和审批。每个 run/attempt 的 artifact 或日志只保留一份。固定版本的原文直接按行检索。对动态状态先取初始快照，交付前集中刷新。发生新提交、重跑、状态矛盾或失败才提前重查。若 connector 缺少必要字段、超时或只返回部分数据，直接用相应只读 API 补齐，避免重复下载整个 PR。

## 部署与门禁快查

### 预览究竟部署了什么

1. 从实际 PR、部署和 receiver 找出预览地址及最终重定向。Ascend 来源预览若由 `scripts/preview-prs.mjs` 生成，取线上 `/preview.json`，比对 repo、pr、sha、tree_sha 与目标 PR、`git rev-parse <HEAD>:recipes`。查对应 preview branch、renderer 部署提交及锁里的其他来源。直接改 recipes 的 PR 查它自身的 deployment SHA，不套用来源 PR 的 marker。
2. 分别记录“精确 head”“配方树相同、全仓 SHA 不同”“内容不同”“无法核实”。同树时检查 receiver 是否按 tree 跳过重建，另核 renderer 和 owner 变化。域名别名可能仍指向旧构建，必要时对照不可变部署链接。marker 匹配也要访问这次实际改变的配置。
3. 把原始 query 放在扩展名后，抽查 `/<org>/<model>.json?hardware=…`、`.md?hardware=…` 与页面。检查响应内容、选中的硬件/变体/preset、关键命令或 Guide 锚点。裸 `.json`、`/hw/<id>.json`、`/presets/<key>.json` 是其他出口。保护页、404、422、静默调整与构建失败分别描述。无法访问页面时只报告已核实的部署层级。
4. 正式站独立查主线 lock、内容 provenance 和同入口结果。若 PR 已合入或 preview 已清理，检查合入提交或后继树是否包含目标改动。PR 评论、页面部署、正式发布和 NPU 推理分别给结论。
5. 可用站点 Changelog 回溯上游来源提交。核对对应 source、模型 ID、锁定范围与隐藏条目。变更日志收录某提交不能证明线上已部署，缺条目也不能单独证明改动丢失。

超时、登录墙或旧别名时查 GitHub deployment/status 和可访问的 Vercel 记录，核对目标提交和不可变 URL。部署成功但入口未能访问时分别记录。对比页面/JSON 的节点元数据和实际逐机命令，缺失 `nodes` 可能只影响显示。教程的固定行号要检查链接首尾是否完整，优先给出匹配提交的锚点。

### 批量核对容器命令

`fetch-sites.py` 遇到临时连接错误时按站点各自动补试一轮，先用一条失败请求探测，恢复后再补其余缺口。成功请求不重发。`attempts` 保留原始和重试结果。证书错误、HTTP 返回及永久解析失败不盲重试。明确只取第一次结果时传 `--no-retry`。若仍不可达，直接查部署记录和其他已核实的访问途径。

同站完整读取后复用 HTTPS 连接，记录 `reused`。遇到 `parent-to-check` 时保留 JSON。部分版本会将独立权重的 URL 规范化到父模型，必须按请求的权重 ID、原始 query 对照本地解析出的 parent、实际权重、选择和渲染字段，不能把返回父模型或 HTTP 200 当作命中目标。

同一站点合并完全相同的请求，保留原路径、原始 query、时间、响应码和实际返回。已确认的页面、JSON、Markdown 等不同出口分开查。发送前确定请求清单，失败或没有响应的项也保留。不要用登录页、替代域名或其他请求的文件填缺口。

优先用 [fetch-sites.py](../scripts/fetch-sites.py) 处理已核实的公开 Recipes 部署，命令见 [快速取证](validation.md#快速取证)。仅发送已核实可公开的模型和参数。按本次线上覆盖计划构造清单，或用 `--pick 1,3,5` 指定当前矩阵跨模型顺序的序号（从 1 开始，勿复用旧编号）。默认请求预览 marker 与两站 JSON，按需加 `--markdown --html`。直接改 renderer 且无来源 marker 时用 `--no-marker`。

先读 `status.json`。脚本用独立并发队列直接访问 HTTPS，不带登录信息，不跟随重定向。连续连接失败或长时间收不到内容时只暂停该站。`attempted=false` 代表尚未访问，不能判为失败。对受阻站点并查部署记录及不可变地址，正常站点缺项按原路径分批补齐。调整、拒绝、静态 JSON、其他域名、代理、重定向及脚本不支持的 query 都要按原始预期单独核实。禁止以放宽 TLS 校验换取成功。访问成功仍要核对版本、实际选择和内容。

检查 `status.json` 中公开同站路径的 `redirect`，比较重定向前后的硬件和权重选择。可见目标路径不代表已访问目标。`manifest.json` 保留动态 JSON 的计划项，可直接制表。全是静态入口时改核静态产物。已有离线响应或其他抓取途径也能使用下列 UTF-8 格式，文件名相对于清单目录。

新清单加 `--by-request`，按原始模型路径、原始 query 和实际选择三者配对。表中的请求编号为动态清单去重后的首次出现顺序，从 1 开始。`--expect-pairs` 填预计动态请求对数，拒绝、调整、缺失和不同站点的选择偏移须逐条核对。无原始 URL 的旧清单省略 `--by-request`，此时只按实际选择，预期数也改为不同选择数。

对带原始 URL 的清单，组合命令同时写入 `fields.json`。单独制表可加 `--by-request --details fields.json`。按原始模型路径和精确 query 对照父模型、完整 selection 与本地 rendering 中各字段，按清单序号（从 1 开始）列出差异。`adjusted` 与未核项独立列出，检查共同错误和选择变化。此项不证明 HTML、Markdown 或其他未比对字段一致。

及早比较生产锁、merge-base 和 head 的目标文件。发现版本差异时，在隔离目录对照生产锁原树及叠加 PR 的结果，保留独立 PR 对照。已有按生产来源验证的本地探针时，可追加 `--production-probe <生产基线 JSON>`，仅改变 `--details` 中生产站的对照基线，主表仍以 PR 为准。禁止用预览文件补生产响应或反向替代。

~~~~json
[
  {"site":"pre","f":"preview-01.json"},
  {"site":"prod","f":"production-01.json"}
]
~~~~

有多项容器命令对照时，用 [deployment-table.py](../scripts/deployment-table.py) 直接生成可引用的 Markdown。按计划替换预期不同选择数。若需核对特定字面量，追加 `--contains <文本>`。

先按 [定位脚本](../SKILL.md#定位脚本) 设置 `$scripts`。

~~~~bash
python -X utf8 "$scripts/deployment-table.py" new-results/probe-head.json responses.json --expect-pairs 1 > deployment.md
~~~~

按模型和实际选择对齐各主机、角色、实例和 rank 的 Docker 命令原文。退出 0 表示所列项可比较（允许有差异），1 表示缺失、调整、冲突、数量不符或不可比，2 表示输入异常。部分缺失仍保留另一站独立比对和计数，无需另写程序。检查预期入口与实际选择集合，不能只看总数。相同选择的不同原始链接、未被两站返回的选择、工具不支持的命令形态均另行核对。

“命中”按含指定字面量的命令条数统计，匹配渲染后的引号和变量。用 `--contains /dev/…` 时附每条命令中 `--device` 的文本计数，各机不同则逐条列出。计数不能证明只有这一处差异，仍核对有效设备、argv、Router、配置文件、页面文字与部署身份。附表只引用可核实的公开链接，分享前检查脱敏。

### CI 失败与合入条件

- 分列 Recipes 校验、Ascend 配置报告、renderer 专项、`ci-basic`、最终 gate 和审批。按实际版本核对何时需要维护者触发 `/ci run`。已有触发评论要查对应 run 是否覆盖新 head，不能当成通过记录，也不代发触发命令。

- 把当前 head、合成 merge 的父提交、run ID、attempt、job ID 和触发事件对齐。重跑只覆盖失败 job 时保留原先通过的证据，不混用旧 head 的失败、审批或日志。先看 [两层校验](validation.md#在独立环境复现两层校验)，再看 `ci-gate` 和实际分支规则。
- 从第一个失败步骤读日志。区分 select-tests 内部 rebase 冲突、CODEOWNERS 路径检查、审批缺口、GitHub API 503/限流、lint/DCO 与真实用例失败。汇总 bot 的“缺少审批”可能来自判断前的 API 失败，GitHub 显示 MERGEABLE 也不保证 CI 的重放成功。给出匹配的处置建议，不在只读检视中触发重跑。
- 核对目标分支规则和实际 gate 实现。逐文件检查 owner 覆盖、有效批准与反对、审批是否跨提交保留、是否要求关闭全部讨论。检查通过、冲突状态、reviewDecision、未解决线程和最终是否可合入独立记录。已反证的 bot 意见可能仍需按规则关闭讨论，说明证据与流程待办，避免要求无效改码。
- NPU 作业失败时按主机、角色、rank 和时间线查最早异常，区分镜像、设备分配、缓存共享、内存与下游连锁超时。用入参、日志和有控制变量的对照判断因果。镜像不同、最后一个 traceback 或一条告警都不能单独定位根因。

## 分段核验 checklist

- [ ] CI01 读取实际 YAML 解析后的 on/paths/branches/types/if/permissions/concurrency；区分 PR 事件、workflow_run、repository_dispatch、schedule 和 workflow_dispatch，不把标签条件假定为所有路径共用。
- [ ] CI02 sender 构造的 event_type、source、PR 编号、head/仓库等字段与 receiver 的实际消费一致；不同 source 的同编号 PR 不串线。
- [ ] CI03 检查启用开关的读取层级、job/container/runtime、工具版本和网络边界。代理、Node/action HTTP、apt、gh 不是同一条路径，不沿用旧修复猜测新错误。
- [ ] CI04 gh/API 请求体和类型与安装版本兼容；容器内 gh 版本由实际镜像/包源决定，不假定 host 工具可用或总是最新版。payload 可用离线 stub 检验，不调用真实 dispatch。
- [ ] CI05 特权 pull_request_target/workflow_run 路径不检出并执行未信任 PR 代码；若会消费 artifact/内容，追踪来源校验和执行边界。PR 数据进入 shell 前不得成为命令插值。
- [ ] CI06 token 权限、仓库安装范围、branch 更新/删除范围及 secret 使用满足所需最小能力；不输出 token，无法访问管理员配置时写不可确认，不能凭 job 文案断言配置正确。
- [ ] CI07 receiver 选择正确 source，并把 PR head/内容身份写入 preview 来源；检查 assembly 真正消费该来源，branch 存在不是构建证明。
- [ ] CI08 build、Vercel deployment、实际页面/preview metadata 分别确认。HTTP 200 可能是登录、保护或错误页；页面链接和 dispatch 204 都不是部署成功证明。
- [ ] CI09 preview 是否陈旧优先比较相关 recipes tree 和 renderer/owner 依赖；旧全仓 SHA、无关 rebase 或 unchanged no-op 不自动意味着旧配方。主线 renderer/依赖变化若会改变输出则另核对。
- [ ] CI10 评论的资格、bot 所有权/hidden marker、内容一致性、分页、幂等与 per-PR 并发有效；工作流只成功维护链接时，不描述为已确认部署完成。
- [ ] CI11 对短暂网络/5xx/限流的重试有上限并尊重 Retry-After；创建评论等写请求避免不确定成功后的重复提交。永久权限/语法错误不靠无限重试解决。
- [ ] CI12 schedule 调查列出 cron 时区、default branch、启停状态与最新真实 event 时间；区分事件未出现、queued、failed、skipped 与成功 no-op。没有 run 不能仅凭 YAML 正确就断言 GitHub 内部调度根因。
- [ ] CI13 按变更范围核对 open/synchronize/label change/close/reopen/merge 以及无配方变化更新；条件不一致时解释实际行为，不把评论生命周期等同于 branch 生命周期。
- [ ] CI14 source bump 与生产发布核对官方 source/lock、recipes 子树、部署 metadata 和关键导出；预览成功、依赖 merged、source-lock 更新和正式发布是不同阶段。

## 结论形式

按实际工作流记录 sender → receiver → branch/source lock → build → deployment → 页面内容身份。评论维护和主线 source bump/production 各自核实，二者可独立发生。

每段填“成功/失败/未触发/运行中/未核实/不适用”，附 run/部署链接与时间。找到最早的失败边界后再分析日志根因，不将后续缺产物重复报成独立 bug。

正常 model PR 可只报告相关验证结果和可用预览链接；不能声称“预览可用”仅因拼出了确定性 URL。

## 操作边界

读取 run、部署和页面属只读；rerun、dispatch、加标签、改开关、创建/更新评论都产生外部影响，须属于用户已授权范围。不要为检视顺手触发一个真实部署。已获明确恢复授权时，完成最小诊断后使用已存在的恢复入口，并观察结果，不额外发明调度系统。
