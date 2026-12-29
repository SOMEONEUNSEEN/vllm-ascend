# 报告与审查意见

## 发现准入标准

每个确认发现应回答：

1. 哪个模型/硬件/variant/strategy/feature 或事件触发？
2. 在哪个固定 PR head、renderer、source/runtime 版本生效？
3. 实际生成什么或执行到哪条路径，哪里偏离预期？
4. 会阻止构建/启动、改变配置语义、丢失步骤、误导用户，还是只影响某个导出入口？
5. 当前 PR 引入了什么？若是旧 renderer 缺口或尚未落地依赖，修复应归哪里？
6. 最小可行修正或补证是什么？能否定位到真正相关的变更行？

不要求为了“全面”报告推测。证据不足列待确认，缺少硬件验证单列；格式偏好、可选优化、重复旧评论不升格为 correctness bug。

导出或命令对比须证明语义后果。少一个显式可选参数可能等价于目标版本的默认值，不能只据字符串差异给出确定性 P1/P2；先核实默认值和实际消费者，无法确认时列补证。多个出口相同也不能替代独立预期。

## 优先级、证据与归属分别标注

| 等级 | 典型判断 |
| --- | --- |
| P0 | 普遍且紧急的严重破坏，如已证实的高权限凭据执行边界失守；极少使用，须有具体证据 |
| P1 | 常用或承诺支持路径确定性无法构建/启动，或显著错误且需要优先修复 |
| P2 | 有范围的配置/导出/说明错误，对选定场景有实际影响 |
| P3 | 低影响但明确的可维护性/使用问题；纯偏好作为建议，不强行编号 |

严重度由影响决定，不由 FAIL 数量或作者证据多少决定。另标证据“已复现 / 静态确定 / 待验证”和归属“本 PR / 集成依赖 / 既有框架 / 可选后续”。待验证项不要伪装成确定性缺陷。

将严重度 `[P2]` 和命名规则 `P-2` 分栏或写成“规范 P-2”。对适用的新增和修改对象明确列出不符合的条款、后果和修复要求，区分真实仓库门禁。不要把缺失机检报告、未动的存量规范偏差和确定性启动失败归为一类。

## 逐文件修改意见

用户要“结合现有评论、按文件行号说怎么改”时直接用下表，按严重度排列。同一根因合并多处行号。单点追问直接给对应改法和验收。

| 当前文件与行号 | 原评论及复核结果 | 入口、实际后果与证据 | 最小修改 | 验收与剩余依赖 |
| --- | --- | --- | --- | --- |
| 固定 SHA 的文件链接 | 已修、仍在、部分、误报或待核 | 可重放 query 与关键输出 | 哪个字段从哪层移到哪层、删哪处旧值 | 默认和显式入口、其他硬件、需补实测 |

针对旧评论，区分原建议的目的、当前字段名和现在可用的修法。给出必要的 YAML 小片段或参数差异，标清父路径。回复 reviewer 时逐条写明采纳、已覆盖、部分采纳或不采纳的依据和验证，避免因 bot 重复建议而复写正确的嵌套配置。未运行的改法标为建议。

文案问题直接给最短可用替换句和依据。例，若当前 Decode 为单机 internal DP4，四个 rank 共用一个对外 HTTP 地址，且 Router 只指向该地址，可建议将“等待四个 HTTP 端口”改为 “Wait for the Decode HTTP endpoint to become ready before starting the router. The four DP ranks share this endpoint.” 复测该档的服务与 Router 端口。别将此例推广到 external DP 或多实例。证据不够时列出待确认的监听关系。

只改 Ascend 时，给出可在现有 overlay 内落地的方案和代价。若只能收窄入口，列出保留和撤下的配置、受影响链接及仍由教程覆盖的部分。跨仓增强留作单列依赖，不要求作者在无关仓库直接动手。

## 默认报告

取证过程中，每个根因只维护一条记录。将文件行号、受影响入口、证据位置、后果、改法、复验和旧线程处置放在一起。合并门禁或主要问题已确认时，在下一次进度中先给初判与未决项，继续独立检查。

默认直接在回复交付完整意见。有详细文档需求或长表时，正文只写一份，按根因引用 [自动生成的部署附表](preview-ci.md#批量核对容器命令)，不要逐条手工抄写或在最终回复重写整份报告。保留用户指定的明细、每个独立问题的位置、受影响配置和可粘贴改法。动态状态集中刷新后更新结论与变化行。

复查优先给“仍在 / 新增 / 已修 / 待核”和合入条件，引用旧报告中已核实仍有效的证据。每个旧问题都要有处置和当前依据。同一事实只在对应结论或表里写一次。长表随报告保存，链接到已核实的当前版本。仅在本地检视记录末尾保留一行复查索引，记 PR、head、renderer 及本轮目录（含矩阵、状态快照和受阻项）。不把私有路径、原始回复或计时写进对外草稿。

按用户语言交付主报告；未指定时中文分析，英文 GitHub-ready 草稿。小 PR 可压缩，批量 PR 用表格。

涉及跨仓问题时直接给出修复责任，不等用户再次追问。用户只要“简洁中文评论草稿”时，交付精简分组草稿即可，不附一遍完整审计和英文重复稿。建议分为“本 PR 可直接修复”“需要 recipes renderer 配合”“需要 vLLM/其他 owner 配合”“验证补充或非阻塞建议”；空组省略，每项保留具体后果、最小动作和必要链接。

~~~~markdown
**需要修复 / 等待依赖或证据 / 未发现已确认问题 / 无法完整判断**
覆盖 PR URL、head/base/merge-base、renderer 与必要 source/runtime 版本、核查时间。

- [P2] 简短问题标题
  - 说明触发与影响、固定代码链接、相关输出或日志，注明静态/离线/硬件等级
  - 给出归属和最小修法，附 path、side、line、commit，无法行内定位则写总体意见

### 检查摘要

| 模块或 ID | 状态 | 证据与边界 |
| --- | --- | --- |
| 来源和 assembly | PASS/FAIL/... | 实际来源和检查 |
| 命名、描述与 RunBook | 按适用规则及检查范围 | 版本、改动对象、预检结果、人工核验与缺失证据 |
| 受影响配置生成 | PASS/FAIL/... | 所选组合 |
| 硬件声明 | PASS/NOT_RUN/... | 作者证据与本次执行分开 |
| PR 预览 / 正式站 | 分列状态 | 部署身份、实际配置链接和可见变化 |
| CI / 合入门禁 | 分列状态 | 对应 job、首个失败原因、审批和线程 |

### 修复责任

| 问题 | Ascend 本 PR 可做 | recipes / owner 依赖或替代方案 | 剩余入口与验收 |
| --- | --- | --- | --- |

列出依赖、验证缺口、已有意见处置与剩余合入条件。
用用户指定语言起草作者能直接处理的意见。
注明未发布，或给出已授权执行的动作和回执链接。
~~~~

没有发现时不生成虚假的“空 review”写入 GitHub。无需展示所有 N_A 项；保留适用模块和用户要求的详细 checklist，完整证据可在用户要求时保存。

批量审查可附下表。
~~~~markdown
| PR / 状态 / head | 模型与范围 | 旧意见与新增问题 | 预览 / CI / 硬件 | 真实阻塞及归属 | 依赖 / 建议顺序 |
| --- | --- | --- | --- | --- | --- |
~~~~

覆盖统计只包含在本次 diff 中新增、修改或删除的配置。一个共享键影响多处时去重统计并另列扩散范围。跨硬件或同系列重复问题给出所有有效行号和各自的渲染证据，标“共有 / 仅该硬件 / 未观察到 / 未验证”。更新 PR 后同步刷新覆盖和部署两张表。用户已接受或暂缓的事项保留处置记录，独立门禁照报。

“可合入”应限定为本次检查没有剩余阻塞，仍区分维护者审查、ruleset 和账号权限。不要为了得到统一结论覆盖不同 PR 的状态。

仅问进度时按 PR 列上次与本次 SHA、实质变化、仍需动作及证据链接。head 不变时也查新审批、线程、同提交重跑、renderer/lock 与部署变化。已合入的条目改报合入提交及发布状态，不沿用旧的合入阻塞。只问“部署成功了吗”时，先给 [部署与门禁快查](preview-ci.md#部署与门禁快查) 中三种部署的独立状态。

## 可粘贴意见的写法

一条意见一个根因，尽量一个短段落，先具体后果，再简短原因和请求。给作者可行动的信息，不复制整个 checklist，不写未经证实的“会导致性能下降”。

确认缺陷模板：
~~~~text
[P2] Preserve <required behavior> for <affected selection>

With <specific configuration>, <actual generated output/path> causes <concrete effect>. <Short evidence tied to the current revision>. Could you <minimal corrective action> and verify <focused acceptance case>?
~~~~

依赖/待确认模板：
~~~~text
The current validation uses <renderer/source revision>, where <required capability/base> is not available. Could you link the prerequisite change and validate this configuration once that revision is consumed? This is a dependency of the generated deployment; the local schema check alone does not cover it.
~~~~

补证模板：
~~~~text
Could you clarify which <model/precision/hardware/topology/version> the reported validation covers? The supplied result demonstrates <observed scope>, while this change also enables <additional scope>. Please attach matching evidence or narrow the support declaration.
~~~~

不要按模板编造缺失项。若已有证据足够，不反复索要相同硬件日志。用户希望手动评论时，只提供草稿和精确定位。

写清建议解决到哪一层：scoped preset 可能只改变默认前端，不能据此宣称不支持的显式前端已禁用；补 guide_sections 可能已能保留必要说明，不应先断言必须等待 renderer。支持矩阵若可由 owner 或 renderer 两侧解决，应给出可行选项和适用范围。参见 [最小修正取证](deployment-contract.md#6-证明修复责任和最小建议)。

“默认配置不等价于作者 smoke”“不在官方支持范围”“已证明运行失败”是不同结论。严谨措辞不等于减轻确定性问题，但不能把缺证据、TEP 额外启用 EP、frontend 默认不同直接升级为已复现启动故障。类似 label 简化、合法参数缩写和标题分类偏好放建议，不混入阻塞缺陷。

## 行内定位

- head 新/修改行用 RIGHT，删除行用 LEFT，检查 rename 的 previous_filename 与实际 diff。
- 行号必须来自所述 revision 的真实文件和 diff；用最小必要行段，通常 1–5 行，不把全文件作为锚点。
- 记录 path、commit_id、side、line；多行 comment 的 start_line/start_side 根据目标 API 校验。不要混淆 GitHub REST position 与文件行号。
- 无法定位到 PR 变更行的框架问题放总体 review/依赖说明；引用另一仓固定源码，不伪造本 PR 行内位置。
- Codex 行内展示可用 ::code-comment，但 file 必须为真实本地绝对路径且行号匹配；GitHub diff 深链仅用已验证的 PR URL/path/line/side。
- 发布前重新读 head、diff 和既有评论。若 head 变了，重核结论及锚点；只更新受影响内容，不盲目重放整批评论。

## 既有意见复查和发布

复查表记录原意见链接、对应旧 head、当前 head、核对证据和处置。resolved 是讨论状态，不代替代码验证；作者已正确修复的旧提示不得重复算现存 bug。若此前遗漏或误判被用户指出，明确承认并重核，覆盖同根因的其他入口；保留不同 head 的结论，不能把新修复继续报告为未解决。重复的下载来源等评论按根因合并。

发布必须属于用户明确授权的动作和对象。先做好具体草稿，再完成账户/权限、目标 head、锚点和重复评论核对；已有授权不重复申请。仅授权评论，不自动 APPROVE、REQUEST_CHANGES、resolve、merge 或改标签；创建 pending review 也算外部写入。

使用结构化参数或 UTF-8 body 文件保留换行与字面内容。记录成功返回的 comment/review URL；部分失败时先查当前状态，避免重复创建。若 head 已变化且问题无法重新确认，只发布仍已核实的授权内容或报告未发布原因。
