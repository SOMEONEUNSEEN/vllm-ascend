# 取证与验证

## 快速取证

下例使用 PowerShell。先按 [定位脚本](../SKILL.md#定位脚本) 设置 `$scripts`。`$repo` 为本地 Ascend Git 仓库，`$base`、`$head` 为本轮 GitHub 完整 SHA，`$n` 为编号。`$tmp` 为本轮新建的私有临时目录，`$work`、`$sites` 和 `pair` 须尚不存在。按依赖分别启动，已有结果跳过对应命令。

~~~~powershell
$work = "$tmp/source"
$sites = "$tmp/sites"
python -X utf8 "$scripts/pr-status.py" $n --save "$tmp/start.json"
python -X utf8 "$scripts/prepare-review.py" $repo $base $head $work
~~~~

**Ascend overlay 常用路径**。从检查详情或状态摘要 `actions` 取 Ascend configuration 对应的 run ID（数组内是检查名和 job ID）。确认 run 归属后立即与上面的源码提取并行运行第一条。已有同版产物用其路径。核实可信 renderer 的版本、锁、依赖和已同步来源，独立确定 `$rendererSha`。把本次要上网验证的所有公开入口写入 `$publicMatrix`，格式与 `matrix.json` 相同，核实 `$preview` 为该 PR 的公开 origin。不要把本地或私有查询发上网。

~~~~powershell
python -X utf8 "$scripts/ci-artifact.py" $runId "$tmp/ci"
python -X utf8 "$scripts/verify-review.py" $work $renderer --report "$tmp/ci/report.json" --renderer-sha $rendererSha --public $publicMatrix --preview $preview --expect-pairs $expected
~~~~

`$expected` 是计划中的不同动态 JSON 请求数，含拒绝和调整用例，裸静态 JSON 另核。没有报告时去掉 `--report` 和 `--renderer-sha`，线上材料另取时去掉最后三个选项。已有响应清单可换用 `--responses <清单>`。复查在 `prepare-review.py` 追加 `--previous <上次 source 目录>`。若已具备同版受信组装或只有一项缺证，直接按后文单项命令补齐。不要把失效证据当缓存。

组合命令只把显式公开清单发往两站，并将这些原始请求及 CI 目标场景补入本地矩阵。全部结果在 `$work/verification` 或指定的新 `--out` 目录。先读 `summary.json` 的变化方向、调整、缺口和耗时，再查 `pair/diff.json`、原始两侧 JSON、`coverage.json`、`sites/status.json`、`fields.json` 及 `deployment.md`。各阶段独立保存日志。退出 1 表示需要分辨预期拒绝、实际异常、输入差异或未完成项，退出 2 查调用条件。未指定的阶段未执行。勿把 0 当通过。下方命令只用于单独执行、排查或补缺。

- **状态**。connector 已齐全时沿用原结果。补取用 `--only threads,checks` 等，支持 `body,comments,reviews,threads,checks` 或单独 `core`。默认 Ascend，另一仓传 `--repo vllm-project/recipes`。原文在快照 `response.data.repository.pullRequest`。核对 `needs_followup`，分页、UNKNOWN、查不到和缺字段须补，保留未决。仅本次请求范围可比，检查详情、部署、必需规则和真实运行版本另核。
- **源码**。先核本地仓库身份，缺对象只拉所需 refs。工具离线从 merge-base 和 head 提取原始 recipes，保存 `review.json`、`pr.diff`、`text.json` 和 `matrix.json`。对照文件总数、重命名及未覆盖路径。复查追加 `--previous <旧的 source 目录>`，自动带入旧矩阵并生成 `delta.diff`。只有旧 SHA 时用 `--previous <完整旧 SHA> --include <旧矩阵>`。核对同仓同 PR、旧 SHA 和原始依据。不能只看 delta，基线、来源或依赖漂移按下表重核。没有标准 Ascend overlay、对象缺失或布局不支持时用常规 Git/connector 路径。
- **矩阵**。预检和 [plan-queries.py](../scripts/plan-queries.py) 需要 PyYAML。已有两份 recipes 可直接运行 `python -X utf8 "$scripts/plan-queries.py" $baseRecipes $headRecipes org/model --include $oldMatrix`，首次省略 `--include`。只起草显式关联，含旧请求和对照。对照 [入口矩阵](deployment-contract.md#1-先查用户会走到哪些配置) 补继承、旧链接、约束、开关、拒绝和用户指定用例。以原始 ID 和 query 关联，新增用例会改变后续编号。不要把自动候选数当成变更数量或线上请求列表。

若已有这次实际运行的 v1 报告，给 `prepare-review.py` 或 `plan-queries.py` 加 `--report <report.json>` 自动纳入 CI 明确列出的目标场景。报告后到时复用已组装目录，只补缺项。CI 枚举不替代原始用户路径，尤其是多个变体共享同一权重时，必须比较独立权重路径在各硬件上显式指定 `variant=default` 和省略它的结果。

确认好本地矩阵和公开入口后并行启动以下两项。`$preview` 是已核实的公开预览 origin，`$publicMatrix` 是本次要线上核对的全部公开入口，格式同 `matrix.json`。先审查 renderer、锁和运行环境，Node 命令在该受信目录执行。不同渠道、跨仓验证或已有组装见 [成对重放](#成对重放)。

~~~~powershell
python -X utf8 "$scripts/fetch-sites.py" $publicMatrix $sites --preview $preview --markdown --html
node "$scripts/replay-pair.mjs" --source vllm-ascend --markdown "$work/matrix.json" "$work/base/recipes" "$work/head/recipes" "$work/pair"
~~~~

两侧材料就绪后运行 [部署附表](preview-ci.md#批量核对容器命令)。交付前用同仓同组选项比较实时状态，复查开头也可用上次终态作为 `--previous`。只重读变化项和缺口。新检查、评论编辑、线程状态和来源锁独立于 head。

~~~~powershell
python -X utf8 "$scripts/deployment-table.py" "$work/pair/probe-head.json" "$sites/manifest.json" --by-request --expect-pairs $expected > "$tmp/deployment.md"
python -X utf8 "$scripts/pr-status.py" $n --save "$tmp/end.json" --previous "$tmp/start.json"
~~~~

检查每个退出码和原始结果。`pr-status.py`、`prepare-review.py`、`fetch-sites.py` 返回 1 时有缺口或待核项，2 时检查参数、输入或执行环境。各自返回 0 也不能证明通过审查。原始快照含讨论正文，仅供本地复核，禁止直接发布。仅在相应工具支持的范围内使用，失败后接续补缺，保留已经成功的其他结果。

## 复用判据

将已验证的版本、输入、输出位置与覆盖用例记在本次审查记录中。复查先用原记录定位证据。无需常驻缓存，拿不到原始依据或条件不明时补查。

| 证据 | 可复用的条件 | 何时重新核验 |
| --- | --- | --- |
| 规范、源码、模板、解析器、镜像配置 | 同一来源和不可变 blob、提交或目标平台 digest | 每批核实一次可变引用、镜像 tag、发布状态和规范版本。引用移动时查实际改动 |
| CI 组装、schema/API 与 Ascend 报告 | 实际测试对象或等价树、renderer、workflow/检查器、所有来源锁与覆盖范围匹配。确认 job 真的执行且目标行存在 | 新 run、合成 merge 父提交或依赖改变时重核。缺少的入口、日志和跳过项单独补，用户要求本地复现时照做 |
| 本地 assembly 和静态导出 | 同一 renderer、依赖、channel、锁、来源内容树、override、隐藏列表、环境与构建参数，产物完整且归属可证 | 任一相关输入改变或产物被覆盖就重建。只共享只读依赖和已完成的产物，写入目录各自隔离。不同 PR 不拼成一棵 head 代替单独验证 |
| 已解析的入口和命令 | 同一组装与运行环境、模型或 checkpoint 路径、原始 query、导出方式，保有完整所需字段 | 新增入口或校验缺项按差集补。rebase 后重查继承的 owner/base 和共享设置。仅文本变化也对比前后有效命令和新旧限制 |
| 评论、线程、审批、检查、部署与线上结果 | 仅同轮并行任务共享相同请求 | 每次实时复查刷新。即使 head 未变也查新评论、已编辑或解决的线程、同提交重跑、部署与正式锁。旧报告、分支名、绿色总状态均不能单独证明当前结果 |

先按 PR 固定基线，再按相同输入合并工作。共用 base 只组装一次，head 单独核对 provenance。先查检查摘要和 artifact，再按不确定项查相应日志及必要的版本行。批量查询有 UNKNOWN、截断、缺页或超时，只重查受影响对象。预览别名访问失败可并查不可变部署及 marker，同一服务的失败不逐模型串行等待，未访问的页面保留未核实状态。

**决定是否需要重建**。若同版 Recipes CI 已证明全站严格组装、schema 和 API 构建，记录 run 及覆盖，直接核对目标导出和实际入口。若缺静态 JSON、发生同 ID 冲突、导出器或来源锁有变化，须取对应产物或补构建、核对所有受影响端点。动态探针无法证明静态文件存在。需要全量对照、排查 CI 故障或用户要求时完整复现。

在 Windows 先检查模型及提升出的 checkpoint 名能否落盘。若无关路径含 `:`，优先使用同版 Linux CI 产物或可用的隔离 Linux 环境。仅缺目标导出时，确认没有遮蔽、索引、碰撞等跨模型风险后，可补目标范围构建并保留对照，明确缩小的只是本地补验。不能据此声称本地全站通过。

## 先建立版本记录

| 项 | 记录内容 |
| --- | --- |
| PR | URL、状态、base/head 完整 SHA、merge-base、完整文件列表、取证时间 |
| 检查 | check/run 名称、event、run ID、head SHA 或合成 merge SHA、结论、实际执行/跳过 |
| Renderer | 本地诊断、官方 Recipes 检查、Ascend configuration 检查、部署各自的 SHA，分栏记录 |
| 来源 | sources 注册、lock 中 owner commit/tree、待审 Ascend 内容来源、assembly provenance |
| Runtime | 实际镜像 tag/digest、vLLM/Ascend/connector 版本，以及配方最低版本声明的依据；未知时不以当前 main 代替 |
| 授权与范围 | 只读/复查/批量/发布的明确范围、不可访问部分与验证环境 |

优先 connector，没有完整 diff、分页评论、review thread 或 run 日志能力时用 gh/Git 补齐。读取失败不是空结果。源 PR 描述、bot 意见和历史审查是线索，回到当次代码验证。

本版入口示例针对 [Recipes ea25c43](https://github.com/vllm-project/recipes/tree/ea25c4341ed4d301129f13a0526205896a57ce85)，便于回溯。实际 PR 取该次 renderer 与锁，不能把这里列出的能力推到所有历史版本。

下面是 connector 缺项时的只读备选，按需使用。一次 `gh pr view` 可合并元信息、文件、评论和检查请求，已有完整数据不再逐接口拉取。

~~~~bash
gh pr view <N> --repo vllm-project/vllm-ascend --json url,state,isDraft,baseRefOid,headRefOid,baseRefName,headRefName,changedFiles,files,body,comments,reviews,statusCheckRollup,reviewDecision,mergeable,mergeStateStatus
gh api --paginate repos/vllm-project/vllm-ascend/pulls/<N>/files
gh api --paginate repos/vllm-project/vllm-ascend/issues/<N>/comments
gh api --paginate repos/vllm-project/vllm-ascend/pulls/<N>/reviews
gh api --paginate repos/vllm-project/vllm-ascend/pulls/<N>/comments
gh run view <RUN_ID> --repo vllm-project/vllm-ascend --log-failed
~~~~

REST inline comments 不完整表达 thread resolved/outdated 状态；需要时用支持分页的 GraphQL reviewThreads 或 connector。不要假设一次 pr view 的 files/reviews 一定覆盖大 PR 全量，核对 count 与返回数量。

在隔离 clone 或 detached worktree 取得固定对象后，核对：
~~~~bash
git merge-base <BASE_SHA> <HEAD_SHA>
git diff --find-renames --name-status <MERGE_BASE> <HEAD_SHA>
git diff --find-renames <MERGE_BASE> <HEAD_SHA> -- recipes .github/workflows
git show <HEAD_SHA>:<path>
~~~~

先读完整 changed files，再按范围用路径过滤；否则会漏掉 Guide、schema 或运行支持文件。区分 PR 自己的变化与 base 分支后来合入的变化。checkout 的待审内容可能不可信，不运行其 hooks、安装脚本、模型代码或部署指令。

## 实际合同从哪里读

以下是导航点；文件重命名时沿调用入口搜索，不强依赖旧路径：

- Ascend 先看适用 AGENTS、贡献测试要求、`recipes/{README.md,manifest.yaml,tools/}`、`.github/workflows/recipes.yml` 和它调用的 workflow。对照固定教程和 launcher。README 对覆盖面的描述可能落后于检查器，以实际代码、用例和运行产物为准。
- recipes：CONTRIBUTING、SCHEMA、taxonomy、package.json、sources.yaml、sources.lock.json、validate-recipes.yml。
- 相关实现：overlay-merge、recipe-schema、recipe-presets、command-synthesis、recipe-render、recipe-markdown、assemble-content、validate-source、build-recipes-api。
- vLLM/Ascend runtime：所用版本的 CLI parser、ParallelConfig、connector 注册/实现及具体 flag 使用者。

原 CI @main 的真实版本优先从 run 日志和 checkout 信息取；只有当前 main 时必须写“当前主线诊断”，不能说是原失败 run 的精确复现。CI 的输入 renderer-ref、source 和 path 也要核对。

## 镜像版本与链接

- 实时审查时查官方 release、发布文档与镜像仓库元数据，确定当时的最新稳定 release 及实际提供的镜像；不按记忆推测版本，也不根据版本号拼出未经核实的 tag 或链接。
- 优先推荐与目标模型、硬件、connector 和依赖栈兼容的最新稳定 release 镜像。明确版本 tag 优于含义会变化的 latest；如已有 digest 可记录以便复现，不为查询版本强制拉取大型镜像。
- 核对镜像的仓库路径、tag、CPU 架构/硬件变体、对应的 release 页面或官方镜像链接；检查 Guide、YAML、下载/拉取示例及最终生成命令没有版本错配。
- 另外核实 PR 当前配置的 tag/digest 能否获取；推荐镜像存在不证明它有效。通过 registry manifest/config 元数据和必要的同仓已发布镜像对照，区分缺失、鉴权和网络失败；详细的镜像入口及首次权重准备检查见 [部署合同](deployment-contract.md#2-检查真正的-docker-进程)。
- 最新 release 不兼容或尚未包含所需功能时，说明具体缺口及依据，再选择合适的旧 release；确需 RC、nightly 或指定提交镜像时列明原因及验证范围。不能为满足“最新”破坏已有可复现配置。
- 原始故障复现使用原镜像；推荐升级另作一项验证。没有在新版本验证的旧硬件结果不能移用成新 release 的通过证据。仅版本较旧不自动构成 correctness bug，先判断选择理由和实际影响。
- 离线固定快照只评估提供的版本证据，将“是否最新、链接/tag 是否仍可用”记为无法实时核实，不自动联网或宣称已确认最新。

## 最小且有效的验证矩阵

| 变化 | 必要验证方向 |
| --- | --- |
| 仅 Guide 文案/链接 | 合并后章节、链接和命令含义；若改执行步骤，追加相应配置与顺序验证 |
| Ascend overlay 命名或 RunBook、引起文字变化的配置 | [规范检查](naming-runbook.md)、旧约束保留、有效部署与导出。批量改写逐对象审，不用一个样本代表全批 |
| 新/改 overlay、variant、feature、preset | 重复键/引用、严格 assembly、完整 recipe schema、受影响选项的生成结果、原配置对照 |
| 完整 Ascend-only model | 增加所有权、硬件与 variant scope、模型任务/API 身份检查 |
| 共享 renderer/schema | 增加相关 schema/overlay/preset/选择器/导出测试及 GPU 回归 |
| PD/多节点/脚本 | distributed checklist、离线 argv 与 artifact 顺序、匹配配置的硬件证据 |
| workflow/preview | event/payload/权限的静态或 stub 验证，实际 run/deployment 身份检查；不自行触发外部任务 |

不要枚举完整笛卡尔积耗尽资源；覆盖每条改变的生成分支、默认值、显式关闭、边界/不支持组合和有代表性的未改配置。一个新静态配置无需强制编写模拟自身字面值的单元测试。

新增硬件或 variant 时优先使用 [具体入口矩阵](deployment-contract.md#1-先查用户会走到哪些配置)，每个用例保留输入选择、实际解析后的选择、镜像和关键输出；不能把显式指定新 variant 的成功推广到仅选择硬件的默认入口。

建议修复可在内存副本或隔离临时目录中最小修改并重新生成，以证明当前 schema/scope 和消费者确能使用。记录候选修改与剩余问题，不编辑待审分支；诊断通过不代表已提交修复或已获硬件验证。改变共享逻辑时比较旧选择的部署语义，合法新增的 options 不应仅因整个对象不相等就被判为回归。

## 在独立环境复现两层校验

先确认该 revision 的脚本、package.json、Node 和 pnpm 版本。下面是两层校验同时存在时的例子，按实际 CI 调整。先检查脚本与依赖，尤其是 PR 自己修改检查器时。只有需要复现或补证时才重新安装与执行。已验证同版 CI 的步骤保留 run 和范围，明确哪些在本地执行。

~~~~bash
# 在独立 renderer checkout 内，检出已记录的 renderer SHA
pnpm install --frozen-lockfile --ignore-scripts
node scripts/validate-source.mjs --source vllm-ascend --dir <ABSOLUTE_REVIEW_CHECKOUT>/recipes
~~~~

1. **Recipes / Validate** 以已注册 source 身份替换待审目录，按锁取得其余内容，严格组装后构建 schema 和 JSON API。scope/冲突、完整 schema、preset 合成是独立失败点。首个失败会阻断后续阶段。隔离去掉首个问题后再测，保留原始结果并注明后续错误的复现条件。
2. **Ascend configuration / Validate** 在存在 `needs: validate` 时须等上一步成功。检查 `_recipes_validate_ascend.yaml` 及 `recipes/tools/validate-ascend.mjs`。两个 job 若各自 checkout main，取各自的 SHA。复现该 job 时若用 PR 合成 merge，基线取该 merge 的第一父提交，区别于审查 diff 的 merge-base。两组共用相同检查器、renderer 和其他来源锁。

~~~~bash
# 在隔离的 Ascend checkout，指向同一份受信 renderer 和两份 recipes 目录
node recipes/tools/validate-ascend.mjs --renderer <RENDERER> --recipes <MERGE>/recipes --baseline-recipes <MERGE_PARENT_1>/recipes --report <TEMP>/report.json
~~~~

### 定位 CI 报告覆盖

GitHub connector 未提供所需产物时，用 [ci-artifact.py](../scripts/ci-artifact.py) 读取指定 run 的 `ascend-recipe-configurations`。只接受完成的 run、唯一匹配且未过期的归档，按 head、run、时间窗口及可用的 attempt 字段核对。无直接 attempt 编号时只能证明与该时间窗口相符，仍核对实际 checkout 日志和测试输入。保留 `metadata.json` 和 `report.json`。退出 0 表示归档摘要匹配，1 表示 GitHub 未提供摘要，2 表示无法可靠获取。重跑歧义、路径变化或报告不全时单独查原始 run。

同一个 `ascend-recipe-configurations` artifact 下载一次，保留原始 `report.json`。先用 [ci-coverage.py](../scripts/ci-coverage.py) 集中提取此次涉及的全部模型。示例中的路径、ID 和 SHA 替换为实际值，Python 脚本只用标准库。

~~~~bash
python -X utf8 "$scripts/ci-coverage.py" report.json org/model --renderer-sha "$RENDERER_SHA" --recipes "$work/head/recipes"
~~~~

v1 报告按精确模型 ID 查询，可追加多个。退出 0 表示有目标行且所选比对均符合，1 表示缺行、缺文件或版本不符，2 表示输入异常或结构不支持。索引保留零基行号，长消息回原报告读取。核对 artifact 与 run、attempt、实际测试提交、来源锁、输入哈希及比较基线。`indexed` 不能说明 CI 已过或可复用。缺项按原始数据或隔离复现补齐。

`--recipes` 校对报告列出的源文件字节，已有同版组装可加 `--assembled "$work/pair/head-work/.content/latest"`，缺相应目录时省略该选项并单独核实。若 `file_gaps` 非空，先确认报告测的是分支 head 还是合成 merge，并核对父版本、来源锁与换行。用正确测试树复核受影响的选择和生成命令，区分独立改动和合入效果。不能把输入差异直接归为 PR 缺陷，也不能据此跳过验证。

Windows 组装首行来源注释的路径分隔符可能与 Linux 不同。仅把首行该注释的反斜杠替换为正斜杠后整文件哈希相符，标记 `header_path_only`，仍保留字节差异。不可泛化到 YAML 正文或其他文件。

已有完整本地结果时加 `--probe "$work/pair/probe-head.json"`，自动对照 CI 和本地服务进程。`worker_matches` 从报告行号映射到所有匹配的本地 [模型序号, 用例序号]，均从 0 计。要求模型、硬件、变体、策略、预设、点位和 frontend 对齐，逐角色有序比较 argv 和 env。`unmatched_rows` 与 `unchecked_cases` 另核。相同参数不能抵消输入哈希差异，也不能证明每个入口、镜像、Docker、Router 或硬件行为都已覆盖。核实当前检查器的进程提取逻辑。

区分 strict 与 `no-new-errors`，查覆盖限制、新增、存量、解决、warning、跳过与实际 blocking。按 model/hardware/variant/strategy/preset/point/role 对照预期清单。旧告警减少时查对应配置是否意外下线。

对 `pd_launch` 确认检查器是否遍历 `node_commands[].processes[].serve_argv`，并与每个实际进程对应。区分服务进程、Pool 或 Router 辅助进程和只有外壳的命令。普通角色或多实例也要核对真实 argv。未生成命令、枚举漏项和明确跳过分别记录。注释内可复制示例可能绕过全部检查，应在隔离副本按说明启用，重跑 schema、合成和输出比对。

当检查器显式给定 hardware、variant 和 strategy，再枚举默认及声明的 preset/point 时，它没有证明**只给 hardware** 的推荐链。另测退回 Baseline、开关、旧 URL、其他节点数、各节点卡数与运行时兼容性。遇到缺少独立 connector/router 预期的告警（如 ASC010），按教程或目标拓扑独立比对，不能把生成值直接当预期。

- 只在隔离目录执行已检查的校验工具和允许的依赖安装；不 checkout/启动用户正在使用的站点。
- validator 可能写删 .content/validate；保留原始结果，不在用户工作树中运行会改大量生成文件的命令。
- 只对验证子进程清除继承的 RECIPES_* 覆盖，不打印环境值或改用户永久环境。Windows 路径/symlink 问题按当前工具支持处理；CI=true 等兼容调整必须记录。
- 完整 recipe schema 校验对象是 assembly 结果，不是缺少 base 字段的 overlay 片段。
- 未登记 source 若退化成 core，就不是有效的 Huawei overlay 校验；不放宽 strict 或改 scope 伪造通过。
- 新 owner base 只存在 main、不存在原 lock 时，保留原失败；可另做临时官方 SHA 诊断，但分开报告，不能宣称原 CI 已修复。
- 对照 base/head 尽量固定 renderer 与外部来源锁。改变来源锁的实验说明变量，避免把别仓更新归为 PR 效果。
- 需要完整构建时按该 revision 的 package scripts 执行，不把技能中的旧命令当永久接口。

## 成对重放

从受信的隔离 renderer 目录执行 [replay-pair.mjs](../scripts/replay-pair.mjs)。按 [入口矩阵](deployment-contract.md#1-先查用户会走到哪些配置) 合并前后入口，格式见 [多入口一次运行](#多入口一次运行)。已有两份可信组装时选第一条。只有源文件时选第二条。两种方式选其一，最后一个参数必须是不存在的临时目录。

~~~~bash
node "$scripts/replay-pair.mjs" --markdown matrix.json base-content head-content new-results
node "$scripts/replay-pair.mjs" --markdown --source vllm-ascend matrix.json base/recipes head/recipes new-results
~~~~

- 先审查要加载的代码，核实依赖、锁、归属和路径。第二条适用 `latest`、标准目录、无本地改写的内容 PR。依赖和 `.sources` 已按锁备好。工具在两份新目录复制词表、来源和数据，使用当前 renderer 的 `assemble-content.mjs --strict`，子进程启用 `CI=true`、清除继承的 `RECIPES_*`。检查两边的 assembly 日志、provenance、目标 overlay 和范围。自定义来源/隐藏列表、其他 channel 或不同组装器，改用下节原生步骤。渲染器 PR 可用 `--base-renderer <旧版目录>`，分别核实两侧源码与依赖。
- 保留 `runs.json`、`matrix.json`、`probe-base.json`、`probe-head.json`、`diff.json` 及日志。只有完整生成的 `diff.json` 才可使用。逐个检查 `modelErrors`、`modelError`、`noRendering`、错误码、自动调整、未知参数、变化与未变化的索引。退出 1 既可能是预期拒绝，也可能是工具失败，失败目录不复用。输入索引按每个模型从 0 计。先读汇总，再按索引取两个版本的原值。不能用结果数量代替集合对账。
- 已有两侧完整 JSON 时直接用 `node diff-probes.mjs --compact base.json head.json`。只有明确要验证移除某个固定设备时，才给成对重放或紧凑对比加 `--removed-device /dev/设备名`。`removedDeviceOnly` 表示命令中的该设备确实移除，除对应 argv、设备列表和文字外未发现其他差异。仍须核实保留设备、全部角色、挂载权限、用户手动步骤、实测与适用范围。其他变化进入 `changed`，手动核实。
- 先看 `transitions` 中从能渲染到不能渲染的入口及反向变化，结合 `metadata` 的 redirect 变化定位旧链接。对相同 checkpoint 的裸入口、指定硬件、显式 `variant=default` 及二者组合分别检查。整模型缺失、双方均失败和静默回退另核。Guide 同时变化时，`changed` 组的 `excludingMarkdown` 单独标出排除顶层 Markdown 后的全字段对照，仍逐项核实文案和导出。没有此标记的变化不能推断为仅改文字或设备。
- 探针不做完整 schema/API 构建、线上访问或硬件验证。若还需静态导出，沿用 `runs.json` 的 `content` 路径，分别设置独立输出，避免重新组装。缺一侧或局部失败时只补相应检查，保留另一侧已核实的结果。

## 重放入口与保留同一份组装结果

`validate-source.mjs` 可能在结束时删除临时 public 与 `.content/validate`。继续在原目录读取默认 channel 可能命中另一份旧树。先核对 `sources.local.yaml`、`RECIPES_*`、hidden 列表、`defers_to` 和 source cache 身份。严格组装失败后不要复用上次成功的产物。以下命令在**独立且已检查的 renderer** 内执行，使用已按锁准备的其余来源。路径和 channel 换成实际值。

~~~~bash
node scripts/assemble-content.mjs --strict --override vllm-ascend=/tmp/head/recipes
node "$scripts/probe-selection.mjs" --summary .content/latest org/model \
  'hardware=ascend_910b' 'hardware=ascend_910b&preset=baseline' \
  'hardware=ascend_910b&features=none' 'variant=old_variant'
~~~~

[probe-selection.mjs](../scripts/probe-selection.mjs) 需要 Node、renderer 依赖、明确的组装目录和父模型或 checkpoint ID。每个参数是原始 query，可带前导 `?`，不含路径与锚点。省略全部 query 测空选择。它在当前目录载入 renderer 的 JS，调用 `getRecipeByHfId`、必要时的 `findVariantRedirect` 和 `resolveSelection`。仅在可信 checkout 使用，勿将未审查的 PR 代码带入有凭据的进程。脚本不下载、不启动服务、不执行输出命令。

- 逐项看 `source` 的 owner/overlays、原始 `input`、补全后的 `query`、`unrecognized`、`selection.adjusted`、`options` 和 `rendering`。本地 override 的 SHA 可能为空，另记实际 Git 对象及候选 diff。核对目标 overlay 确实参与组装。提供 `coverage` 或 `derived` 时核对来源和验证状态。
- 对 checkpoint 链接，`redirect` 只是首个匹配键。核对 `checkpoint`、每个 query 最终的 `selection.variant`、硬件与 `checkpoint_url`。使用原始 checkpoint ID 分别传两个可选硬件，再试错配 variant、preset 和另一个 checkpoint。用父模型 ID 做对照。探针模拟动态路由的选择，不读裸静态文件，也不测 HTTP 状态码。
- 任一用例无渲染或异常时退出 1，检查所有 `cases`。预期拒绝应有对应 `error.code`、`rendering: null`，且无可执行命令。挂载冲突另看 `error_type`。区分输入不支持、程序异常和工具不兼容。**回退到别的配置仍可返回零**，确认未知参数、显式选项和同名 preset 的实际结果。
- 要验证命令时首次就保留完整输出。`--markdown` 包含完整 `options` 和 `rendering`，链接使用 `offline.invalid`。两种路由对扩展名归一化有差异，涉及路由时分别验证。`--summary` 仅适合只问选择、镜像和 P/D 概况。另核浏览器状态、静态文件、线上响应及链接。引用结果前脱敏。接口变化时按 `src/app/api/render/.../route.js` 和 `scripts/test-render-parity.mjs` 适配，工具不兼容单列。
- base/head 分开组装并各起新进程，避免 loader 缓存。构建和后续测试子进程使用同一个绝对 `RECIPES_CONTENT_DIR` 指向该次组装树，`RECIPES_PUBLIC_DIR` 指向对应独立输出，再执行 `node scripts/build-recipes-api.mjs`。否则构建可能重新组装，丢失一次性的 `--override`。核对静态输出携带的来源和关键命令。

### 多入口一次运行

单模型一次传全部 query。多个模型共用同一组装时，用 UTF-8 JSON 清单集中运行，保留原始路径和 query 顺序。把 base 与 head 受影响入口取并集，分别在各自的受信 renderer 目录执行，输出文件写入独立临时目录。

~~~~json
[
  {"id":"org/model","queries":["hardware=ascend_910b","hardware=ascend_910b&preset=baseline"]},
  {"id":"org/checkpoint","queries":["hardware=ascend_910b","hardware=ascend_910c"]}
]
~~~~

~~~~bash
node "$scripts/probe-selection.mjs" --markdown --batch /tmp/review/matrix.json /tmp/review/base-content > /tmp/review/base.json
node "$scripts/probe-selection.mjs" --markdown --batch /tmp/review/matrix.json /tmp/review/head-content > /tmp/review/head.json
node "$scripts/diff-probes.mjs" /tmp/review/base.json /tmp/review/head.json
~~~~

`--batch` 按清单顺序返回对象数组，缺模型仍保留其余结果。检查各次退出码，预期拒绝也可能退出 1。保留原始输出，仅提取相关字段进入对话。

[diff-probes.mjs](../scripts/diff-probes.mjs) 接受单模型或批量的完整输出，`metadata` 列出来源等变化，`inspect[].index` 从 0 开始，对应原始 `cases`。查看 `fields`、`rendering`、`flags` 及 `modelError`。它也列出两边相同的拒绝、自动调整和未知参数。退出 0 仅代表生成了对照结果。输入损坏、模式不同或清单错位时修正后再比。相同也需检查默认选择、静默回退、实际命令和文案。对比不能代替独立预期。

## 共享 renderer 的回归

按目标 `.github/workflows/renderer-tests.yml` 的触发路径核对 PR 与 main push，包含 source lock 更新。采用 Node 22 的版本会禁用安装脚本，按锁同步来源，先构建 API，再跑 `scripts/test-*.mjs`。查跳过列表及各专项 workflow 的实际结果。设备派生、品牌覆盖、分享链接可查 `test:derive`、`test:coverage`、`test:preset-links`。核对 `test:ascend-pools` 的专用环境与输入目录，勿把 fixture 结果混作真实 assembly 覆盖。

按 package.json 选相关测试。来源与默认入口可找 `test:overlay`、`test:schema`、`test:hardware-links`、`test:presets`。安装和客户端可找 `test:hardware`、`test:hub`、`test:clients`、`test:client-commands`。分布式可找 `test:pcp`、`test:pd-connectors`、`test:kv-offload`。API 构建后再跑 `test:api` 和 `test:render`，区分文件自洽与同选择跨出口一致。任一失败用同环境、同内容的 base 对照，列出确实新增的断言失败。

renderer、内容或 lock 一起变时，按需比较旧/新 renderer × 旧/新内容。分别标出旧版不支持、新版兼容旧内容、联合修改才成立的组合。仅测合成 fixture 还需抽一组真实 owner + overlay。改共用 UI 时覆盖普通和 Omni 的硬件、Nodes、汇总与分享回填，按 taxonomy 核对 NPU/PPU/GPU 等单位、单卡容量、每节点卡数和总量。内部沿用 `gpu_count` 不足以证明展示有错。

## 验证证据如何解释

| 等级 | 能支持的结论 | 不能替代 |
| --- | --- | --- |
| 源码/静态确定 | 某条路径的类型、引用、scope、无效 JSON 或遗漏步骤 | 实际 NPU 跑通 |
| 作者/教程记录 | 特定旧配置和环境的来源证据 | 修改后或其他硬件的新实测 |
| 本地离线/CPU | assembly、schema、argv、选项解析、导出行为 | 设备兼容性、精度和性能 |
| CI build/test | 明确 run/版本下执行的检查结果 | skipped 检查或未覆盖的 profile |
| Preview/deployment | 对应内容被构建和部署，页面/导出可观察 | 模型服务运行正确 |
| 目标 NPU smoke | 指定配置的启动、请求和必要 KV 流程 | 准确率或吞吐收益 |
| 准确率/性能 | 对应数据集、版本、设备和负载的测量 | 其他配置或总体支持声明 |

保留必要命令、exit code、关键输出和实际版本；日志去除凭据与无关内部信息。聚焦 review 不要求盲跑全仓 format/测试；若用户授权修复并准备提交，按适用 AGENTS 完成格式、测试、DCO 与 PR 要求。

## 合理停止条件

已完成适用源码与离线检查，剩余项只能依赖不可用硬件、账户权限或尚未合入的依赖时，交付已确认发现、明确 blocker 和可执行补证步骤。不要通过无限重试或改业务配置绕过限制，也不要因为一项受阻而放弃其余独立检查。
