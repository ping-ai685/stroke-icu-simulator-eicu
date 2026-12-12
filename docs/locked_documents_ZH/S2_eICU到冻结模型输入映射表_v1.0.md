# 第五篇 · eICU → 冻结模拟器输入映射表 v1.0（已锁定）

> 本文件为锁定文件的中文原文，公开时只作两类改动，与补充材料中的英译相同：（1）医院编号不公开；（2）说明第三部分不检验什么的几句话改写措辞，意思不变。其余一字未改。文末附录中的哈希值对应未作上述改动的锁定文件。
>
> Chinese original of a locked document. Two changes only, as in the English translation: hospital identifiers are withheld, and a few sentences on what Part 3 does not test are reworded without changing their meaning. Hashes in the appendix refer to the locked file before these changes.


2026-11-11 · 雷萍 · **锁定于 2026-11-11**

**锁定后的修改规则**：只有发现会造成数据泄漏、结局定义错误、选择偏倚或时间信息泄漏的问题，才修订本表，并写明影响、原因和版本。其他问题一律写入实施记录和局限，不再修改本表。锁定时尚未计算任何 eICU 结局、病情状态或转出条件状态。

**用途**：在 eICU-CRD 2.0 中原样运行第四篇冻结的模拟器（配置 A，`09_icu_simulator/simulator/work/frozen/`）之前，把每一个模型输入、每一个结局和删失在 eICU 中怎样得到，一次写定。这就是第四篇模拟器方案 v1.0 第 9 节所说的"事先定义的数据映射"。
**依据**：《第五篇_eICU数据核查表_2026-11-11》（以下称核查表）；新增术语的临床审核意见（2026-11-11，与第二篇同一位审核人，两轮）及据此冻结的 `10_paper5_eicu_simulator/frozen_dictionary_p5_v1.1/`（以下称第五篇冻结词典；v1.0 冻结后，锁定前检查补充了 10 个高渗盐水名称，经审核人同意为 v1.1）；第四篇模拟器方案 v1.0、ICU 时间方案 v1.2、《可以转出_操作性定义_v0.3》；第二篇冻结词典 v1.0（`07_paper2_eicu/frozen_dictionary_v1.0/`）和冻结预处理参数（`07_paper2_eicu/frozen_params/`）。
**MIMIC 侧的实现**以 `09_icu_simulator/paper4_formal/01_build_hourly.py`（转出条件）、`simulator/20_build_training_table.py`（过滤态）、`simulator/21_build_training_v1.py`（训练表、离开后结局）、`simulator/simlib.py`（模型公式）为准；本表中"与 MIMIC 相同"均指与这些脚本相同。

---

## 0. 本表的地位与规则

1. 本表锁定之前，不运行任何冻结模块（已遵守），不计算任何 eICU 结局（ICU 内死亡、离开时间、去向、离开后事件）的分布，不计算病情状态和转出条件状态的分布（它们分别是 D2-0/D2 和 D3 的结局）。
2. 锁定前允许看的只有：固定输入（年龄、卒中类型、再灌注、入科来源、起始单元）的分布、记录数量、钟点偏移的推算结果。这些不是任何模块的结局。
3. 锁定后，只有发现会造成数据泄漏、结局定义错误、选择偏倚或时间信息泄漏的问题才修订本表，写明版本、影响和原因。其他问题写入实施记录和局限。
4. 冻结模型一律原样使用：不重新拟合、不调参、不重新校准。重新校准只作为单独标注的"模型更新"分析，在原样验证的结果报告之后进行。
5. 只描述可观察的机制，不作因果解释，不提出转出时机建议。

---

## 1. 研究对象与 ICU 段

### 1.1 起点队列

第二篇冻结队列：`07_paper2_eicu/cohort/patient_level_cohort.csv`，8,279 次首个 ICU 单元住院（8,279 人，176 家医院，2014–2015 年）。不改动其纳入排除。

### 1.2 ICU 段（对应 MIMIC 的一次 ICU 停留）

MIMIC 的 `icustays` 把连续的 ICU 级单元（含神经中间监护、神经过渡病房）合并为一次停留。eICU 中一次转单元会产生一条新的单元记录，因此按下列规则把单元记录**串接**成一个 ICU 段：

| 规则 | 内容 |
|---|---|
| 时间轴 | 统一换到住院时间轴：单元入科时刻 = −`hospitaladmitoffset`（分钟），单元离开时刻 = 入科时刻 + `unitdischargeoffset`。ICU 段的时间零 = 首个单元的入科时刻 |
| 串接 | 同一 `patienthealthsystemstayid` 中，下一条单元记录的入科时刻与上一条的离开时刻相差 ≤ 60 分钟，即视为同一 ICU 段的延续，不论 `unitstaytype` 和离开去向 |
| 段的结束 | 最后一条串接记录的离开时刻 T（小时）。最长观察 720 小时，超过者在第 720 小时删失（与 MIMIC 相同） |
| 段内各条记录的数据 | 各表的偏移都相对于本条记录的入科时刻，统一加上（本条入科时刻 − 时间零）后使用 |

### 1.3 分析人群

| 人群 | 定义 | 人数（核查表） | 用于 |
|---|---|---|---|
| **主分析人群** | 39 家 GCS 合格医院中，在用 infusionDrug（本院队列 ≥ 10% 的住院有 infusionDrug 记录）的 36 家医院；卒中类型明确 | **2,911 人 / 36 家** | 全部分析：主要终点四个时点、关键次要终点、逐模块验证、离开后 |
| 扩展人群 | 全部 158 家医院中卒中类型明确者 | 5,586 人 | 只用于**从入 ICU 起**的模拟（不依赖转出条件的观察值）：主要终点的 0 小时时点、停留时间分布 |
| 描述人群 | 8,279 人 | — | 只作队列描述和流程图 |

医院层面的"在用 infusionDrug"按全部队列住院计算（不限于类型明确者），已固定为 `prelock/固定名单_主分析医院.csv`；人群流程见 `prelock/固定名单_人群流程.csv`（主分析 2,911 人 / 36 家，扩展 5,586 人 / 158 家，与核查表一致）。

### 1.4 卒中类型

| eICU `stroke_subtype` | 模型输入 `subtype` |
|---|---|
| AIS | AIS |
| ICH | ICH |
| SAH | SAH |
| ICH+SAH | ICH（与 MIMIC 相同） |
| unspecified | **排除**（冻结模型没有对应类别），人数写入流程图 |

---

## 2. 时间、钟点与周末

### 2.1 逐小时网格

与 MIMIC 完全相同（模拟器方案 v1.0 第 2.1 节）：ICU 段时间零为 0；第 k 行 = [k, k+1)；病人在第 k 个整点仍在 ICU 段且存活才进入第 k 行；事件时刻 T 归入第 ⌈T⌉ − 1 行；6 小时窗口 w = [6w, 6w+6)，第 k 行用最后一个已结束窗口的状态，k < 6 为"入科初期"（`fstate` = −1）。

### 2.2 当地钟点（C1 的 `clock_block`、P1b 的 `after_hours`）

eICU 的 `*time24` 字段是 UTC 时钟（核查表第三节第 3 项）。当地钟点 = UTC 钟点 + 医院偏移 o（整小时，取负值）。

**每家医院的偏移 o**，用常规检验结果时刻（与结局无关的流程标记）确定：

1. 候选偏移按医院地区限定：东北部 {−5}；中西部 {−6, −5}；南部 {−6, −5}；西部 {−8, −7}；地区缺失 {−6, −5, −7, −8}。每组第一个为该地区的默认值。
2. 参照分布：东北部全部医院（时区唯一）的常规检验结果时刻，换成当地钟点（UTC − 5）后的 24 小时分布 r。
3. 对每家医院，计算其常规检验结果时刻的 24 小时 UTC 分布，分别按每个候选偏移换成当地钟点，取与 r 的 L1 距离最小的偏移；距离相同时取默认值。
4. 本院常规检验结果少于 500 条者，直接用地区默认值。
5. 常规检验 = lab 表中 `sodium`、`potassium`、`glucose`、`Hgb`、`platelets x 1000`，结果为数值，时刻在单元住院期间；使用本院在 eICU 中的**全部单元住院**（不限于卒中队列）。v0.3 原规定只用卒中队列，锁定前检查显示 176 家医院中 113 家因此不足 500 条、只能用默认值；改为全部住院后只剩 7 家（主分析的 36 家全部由检验对齐确定）。检验时刻是与结局无关的流程标记。

ICU 段第 k 个整点的当地钟点 = （首个单元 `unitadmittime24` 的 UTC 钟点 + k 小时 + o）mod 24。`clock_block` = 当地钟点 // 4（0–5）。`after_hours` = 离开 ICU 段时的当地钟点 ≥ 19 或 < 7。

各医院选定的偏移已写成固定名单 `10_paper5_eicu_simulator/prelock/固定名单_医院钟点偏移.csv`（2026-11-11），锁定后不再改动。

### 2.3 周末（C1 的 `weekend`）

eICU 没有日期和星期。处理：

- **模拟**：每次模拟为病人独立抽取起始星期（ICU 段时间零所在的当地日期为星期一至星期日，各 1/7），当地钟点过零点时星期加一。每个起点 1,000 次模拟，周末即被平均掉。
- **观察行的模块评价和起点状态**（C1 逐模块校准；从 24/48/72 小时起模拟时的输入）：每位病人复制 7 份，起始星期分别为星期一至星期日，预测概率取 7 份的平均。

随机种子固定，与 MIMIC 模拟相同的种子规则。

---

## 3. 固定输入

| 输入 | 模块 | eICU 来源与规则 |
|---|---|---|
| `age10` | D1、D2-0、D2、P1a、P1b | `patient.age`；"> 89"记为 90（与第二篇、MIMIC 的上限 90 相同）；`age10` = 年龄 / 10 |
| `subtype` | 全部 | 见 1.4 |
| `reperf`（是否再灌注） | D2-0、P1b；并由它生成 D3 的 `reperf_early` | 只对 AIS，满足任一即为是：(1) 第五篇冻结词典 `terms_treatment.csv` 中 class 为"再灌注"的条目（`neurologic|ICH/ cerebral infarct|thrombolytics` 及其下 alteplase、tenecteplase；**不含** reteplase、streptokinase），记录时刻在 ICU 段之前或之内均可；其中 mechanical thrombolysis 按规则 R2 只作再灌注的候选证据，不解释为机械取栓（敏感性分析 S12 排除）；(2) `terms_drugs.csv` 中"溶栓（有条件）"的药名，按规则 R1：首条记录在 ICU 段时间零前后 24 小时内，排除导管通畅 / 低剂量冲管，排除有其他适应证溶栓记录（`terms_treatment.csv` 中"其他适应证溶栓"类）的住院；缺少 treatment 溶栓记录不作为排除理由（敏感性分析 S11 不用此来源）。ICH、SAH 一律为否（与 MIMIC 相同）。**不使用** medication 表的阿替普酶和 infusionDrug 中的"TPA flush" |
| `reperf_early` | D3 | `reperf` 且 k < 24（与 MIMIC 相同） |
| `entry`（入科来源） | D2-0 | 由首个单元的 `unitadmitsource` 映射，见下表 |
| 起始 `inter` | 全部 | 首个单元记录的 `unitstaytype` 为 `stepdown/other` 者为"中间监护 / 过渡"（1），其余为"正规 ICU"（0） |

**入科来源映射**（MIMIC 的五类按"入 ICU 前最后所在单元"归类）：

| eICU `unitadmitsource` | `entry` |
|---|---|
| Emergency Department、Chest Pain Center | ED |
| Operating Room、Recovery Room、PACU | OR |
| Floor、Acute Care/Floor | ward |
| Step-Down Unit (SDU)、Other ICU、ICU | prior_ICU（MIMIC 把神经过渡病房算 ICU 级） |
| Direct Admit、Other Hospital、缺失、其他 | direct（MIMIC 中没有院内前序单元者为 direct） |

---

## 4. 病情状态（`fstate`、`exit_fstate`）

第二篇在 eICU 中的解码结果（`results_full_model/eicu_state_assignments_full_A1.csv`）**不能直接使用**：它只覆盖前 72 小时，且用的是利用整段序列的解码（`predict`），不是模拟器需要的过滤态。因此重新计算：

| 步骤 | 规则 |
|---|---|
| 窗口 | 用第二篇的提取代码与冻结词典 v1.0，把 6 小时窗口从 72 小时延长到 ICU 段结束（最长 120 个窗口），跨越串接的单元记录（时间按 1.2 节换算）。做法与第四篇 `01_extend_states.py` 在 MIMIC 中的延长相同 |
| 预处理 | 第二篇 A1：冻结的前向填补上限、MIMIC 训练集中位数、z 分数参数（`07_paper2_eicu/frozen_params/`） |
| 模型 | 第一篇 `.model_k4.pt`，21 个变量，分类发射概率加 1e-4 下限（与第二篇、第四篇相同） |
| 过滤态 | 每个窗口用前向算法（只用该窗口及以前的窗口），取后验最大的状态；按 `state_label_mapping.csv` 的 `canonical_state` 编号 0–3（与 `20_build_training_table.py` 相同） |
| 有创通气、升压药、镇静、CRRT 四个标记 | 第二篇冻结词典 v1.0 与其重建规则，原样使用 |

"神经功能受损–低支持型"在第二篇中未重现：照常按冻结参数解码，各状态的出现比例在结果中描述，不因此修改任何规则。

---

## 5. 单元类型与 C1 去向

| 情形 | eICU 识别 | 处理 |
|---|---|---|
| 当前单元类型 `inter` | 当前所在单元记录的 `unitstaytype` = `stepdown/other` → 1，其余 → 0 | 所有 eICU `unittype`（Med-Surg ICU、Neuro ICU 等 8 类）都属于"正规 ICU" |
| C1 = 转到另一类单元 | 第 k 与第 k+1 个整点所在单元记录的 `inter` 不同（与 MIMIC 定义相同） | 主要发生在"离开去向 SDU → 紧接 `stepdown/other` 记录" |
| C1 = 离开 ICU | ICU 段结束且存活，且结束时的离开去向**不是** SDU、Other ICU、ICU | 去向为 Floor、Acute Care/Floor、Telemetry、Home、外院、护理机构等，均为离开 |
| 离开去向为 SDU，但没有紧接的单元记录 | 段在 T 结束，去向 SDU | 第 ⌈T⌉ − 1 行记为"转到另一类单元"；此后**删失**（患者仍在 ICU 级照护中，但不再被观察） |
| 离开去向为 Other ICU / ICU，但没有紧接的单元记录 | 同上 | 该行记为"留下"，此后删失 |
| ICU 内死亡 | 段内最后一条记录 `unitdischargestatus` = Expired | D1 事件，时刻 = 该记录的离开时刻 |

---

## 6. 转出条件 v0.3 的逐小时判断

总体规则与 MIMIC 相同：每个整点 k 判断各条件；"此前 X 小时内有记录"指记录时刻 t 满足 t ≤ k < t + X（小时）；"进行中"指区间 [开始, 结束) 包含 k。`met03` = 呼吸、循环（升压药）、意识、代谢、持续静脉降压药、再灌注后监护期六项全部满足。

### 6.1 输液记录的区间重建（eICU 新增规则）

infusionDrug 只有速率的记录时点。对每一类药物（升压药、镇静药、降压药、胰岛素、高渗盐水）分别处理：

1. 有效记录 = 药名属于该类，且速率 > 0，或速率为空（不能排除正在输注）；速率为 0 的记录视为停止。
2. 每条有效记录覆盖 [t, t + 1 小时)。
3. 同一类的两条有效记录相隔 ≤ 6 小时，且中间没有速率为 0 的记录，则两者之间连续覆盖。
4. 速率为 0 的记录在其时刻结束覆盖。

这一规则对应第二篇"速率 > 0（或为空）、桥接 ≤ 1 个窗口"的规则，只是把 6 小时窗口换成逐小时。

medication 表的医嘱区间（`drugstartoffset`–`drugstopoffset`，静脉途径）只用于第二篇冻结词典已收录的升压药和镇静药，取法与第二篇 `16_extract_ctier_with_reviewed_dict.py` 相同（开始时间缺失记为 0，停止时间缺失或不晚于开始时只计开始时刻）。

### 6.2 各条件

| 条件 | MIMIC 规则 | eICU 规则 |
|---|---|---|
| **呼吸**未满足 | 有创通气进行中；或此前 6 小时内记录过气管插管、高流量鼻导管、BiPAP 面罩、CPAP 面罩；或此前 6 小时内记录过呼吸机模式（Standby 除外） | (a) respiratoryCare 的 `ventstartoffset`–`ventendoffset` 区间（两者都有且开始 < 结束）进行中；(b) 此前 6 小时内有：第二篇冻结词典 `terms_ventilation_crrt.csv` 中 treatment 的 INVASIVE vent 或 NON-invasive 条目，respiratoryCharting 的 vent-setting evidence 或 NON-invasive 标签，respiratoryCare `airwaytype` 为 Oral ETT / Nasal ETT；(c) 此前 6 小时内吸氧方式记录为第五篇冻结词典 `terms_resp_devices.csv` 中计入呼吸支持的任一类：有创通气（含 A/C 模式参数记录）、无创通气、高流量鼻导管、**类型不明**（呼吸机 + CPAP / 双水平 / 压力支持，接口不明）。四类都使本条件未满足，不需要区分类型。气切本身（trach collar、trach mask）、文丘里面罩、高流量面罩、含义不明的"mask vent"、只有氧浓度的"HF 40%"不计（规则 R3 及审核人最终意见） |
| **循环**未满足（升压药） | 升压药（含多巴酚丁胺、米力农）持续输注进行中 | 第二篇冻结词典 `terms_drugs.csv` 中 65 个血管活性药名，按 6.1 重建的区间进行中 |
| **持续静脉降压药**未满足 | 尼卡地平、氯维地平、拉贝洛尔、艾司洛尔、硝普钠持续泵入进行中 | 第五篇冻结词典 `terms_drugs.csv` 中"降压药泵入"类药名，按 6.1 重建的区间进行中。treatment 表中的静脉降压条目分不出泵入和推注，**不使用** |
| **意识**未满足 | 此前 6 小时内无 GCS 记录；经确认的 GCS 下降；镇静药持续输注进行中；此前 6 小时内 RASS ≥ +3；此前 24 小时内有癫痫发作记录 | 见 6.3 |
| **代谢**未满足 | 最近一次检验为危急值（不因过期恢复，直到出现正常结果）；此前 6 小时内用过高渗盐水 / 甘露醇 / 输血；持续静脉胰岛素进行中 | 见 6.4 |
| **再灌注后监护期**未满足 | A、B 级：入 ICU 后（或治疗日期在入 ICU 之后时从该日 0 点起）24 小时；C 级不加规则 | `reperf` 为是、且首条再灌注记录（treatment 或有条件计入的 infusionDrug）在 ICU 段时间零之前 24 小时至之后 72 小时之间者为 B 级：第 0–23 行未满足。首条记录更早或更晚者为 C 级，不加规则。eICU 没有 A 级 |

### 6.3 意识

| 组成 | eICU 规则 |
|---|---|
| GCS 记录 | nurseCharting `Glasgow coma score` 下的 `Eyes`、`Motor`、`Verbal`，数值；同一时刻取最后一条。睁眼和运动分都有才算一次记录（与 MIMIC 相同）。`GCS Total` 单独存在时不算 |
| 语言分可否评估 | eICU 没有"插管不可评估"的取值，插管时语言分常记为 1。规定：该时刻此前 6 小时内有**明确有创**的记录（第二篇冻结词典的 INVASIVE vent 条目、ETT 气道、respiratoryCare 区间、第五篇冻结词典中的"有创通气"类）时，语言分视为不可评估。A1 中"类型不明"一类**不用于**此项。这是 MIMIC "No Response-ETT" 规则在 eICU 中的对应 |
| GCS 未知 | 此前 6 小时内没有 GCS 记录 → 未满足（与 MIMIC 相同，不放宽） |
| 经确认的 GCS 下降 | 与 MIMIC 相同：相对此前 12 小时内（≥ 2 次记录）的中位数下降 ≥ 2 分，6 小时内复测仍下降即为确认；语言分可评估时用总分，否则用睁眼 + 运动分；确认后 6 小时内未满足 |
| 持续镇静 | 第二篇冻结词典 `terms_drugs.csv` 中 47 个镇静药名，按 6.1 重建的区间进行中；medication 同第二篇 |
| 躁动 | nurseCharting `Sedation Scale/Score/Goal` 中，同一时刻 `Sedation Scale` = RASS 的 `Sedation Score`，以及 `RASS` 标签的数值；≥ +3 → 此后 6 小时未满足。SAS、MAAS、Ramsay 不是 RASS，不使用 |
| 癫痫发作 | eICU 没有按时间记录的发作观察。规定为**不可观察，按"无发作"处理**（该组成部分始终满足），并在结果中写明。诊断问题列表和抗癫痫药都不使用 |

### 6.4 代谢

| 组成 | eICU 规则 |
|---|---|
| 检验 | lab：`sodium` < 125 或 > 155；`potassium` < 3.0 或 > 6.0；`glucose` < 54 或 > 400（不含 `bedside glucose`）；`pH` < 7.25 或 > 7.55；`lactate` ≥ 4；`Hgb` < 7；`platelets x 1000` < 50。以 `labresultoffset` 为时刻，同一时刻取最异常者；最近一次为危急值即未满足，直到出现正常结果（与 MIMIC 相同）。没有检验时不阻止 |
| 高渗盐水、甘露醇、输血 | 此前 6 小时内有第五篇冻结词典 `terms_drugs.csv`、`terms_intake_output.csv`、`terms_treatment.csv` 中计入的记录（infusionDrug、intakeOutput、treatment）。高渗盐水限 3% 和 23.4%；未注明浓度者、1.8% 和 2% 氯化钠不计（敏感性分析 S8）。输血限红细胞、血小板、新鲜冰冻血浆；失血记录、输血配套盐水、冷沉淀、累计量、未注明制品类型者不计 |
| 持续静脉胰岛素 | 第五篇冻结词典 `terms_drugs.csv` 中"胰岛素泵入"类药名按 6.1 重建的区间进行中；或此前 6 小时内有 `terms_treatment.csv` 中"胰岛素泵入"类条目（`endocrine|glucose metabolism|insulin|continuous infusion`、`surgery|glucose control|insulin|continuous infusion`） |

### 6.5 各来源的时间映射（审核意见第 5 点）

术语审核只回答"这是什么治疗"；某一小时是否"正在接受"该治疗，由下表的固定规则决定，与术语分开。

| 来源 | 时间信息 | 规则 |
|---|---|---|
| infusionDrug | 速率记录时点 | 6.1 的区间重建（每条覆盖 1 小时，同类 ≤ 6 小时连续，速率为 0 停止） |
| medication（仅第二篇已冻结的升压药、镇静药） | 医嘱开始、停止 | 医嘱区间，同第二篇 |
| respiratoryCare | 通气开始、结束 | 区间进行中（两者都有且开始 < 结束） |
| nurseCharting、respiratoryCharting、respiratoryCare 气道 | 记录时点 | 此后 6 小时（与 MIMIC 的设备、模式记录规则相同） |
| intakeOutput | 记录时点 | 此后 6 小时（与 MIMIC 高渗盐水、甘露醇、输血"此前 6 小时内用过"相同） |
| treatment | 医护录入时点，没有开始和结束 | 此后 6 小时；**不推断持续治疗**。敏感性分析 S9 改为 12 小时，S10 完全不用 treatment 条目 |
| lab | 结果时点 | 6.4 的危急值持续规则 |

**重复记录**：每个条件在每个整点只取"满足 / 不满足"。同一小时内同一治疗来自几个来源或有多条记录，只算一次，不会被当作多次治疗。

### 6.6 由条件状态派生的输入（与 MIMIC 完全相同）

| 输入 | 定义 |
|---|---|
| `met03` | 第 k 个整点六项全部满足 |
| `run_h` | 当前满足 / 不满足状态已持续的小时数 |
| `confirmed_now` / `ever_conf` | `met03` 且 `run_h` ≥ 6 / 至今是否曾确认 |
| `h_since_conf`、`conf_cat` | 距首次确认的小时数；分为 none、0–6、6–24、24–72、> 72 |
| `exit_ready` | 离开时：曾确认且当前满足 = ready；曾确认但当前不满足 = relapsed；从未确认 = never |

---

## 7. ICU 段内的结局、删失与主要终点

| 项目 | 规则 |
|---|---|
| 存活离开 ICU | 见第 5 节"离开 ICU" |
| ICU 内死亡 | 见第 5 节 |
| 删失 | 720 小时截断；离开去向为 SDU / Other ICU / ICU 且没有紧接记录者，在段结束时删失 |
| 主要终点（未来 24 小时存活离开的 Brier 分数） | 四个时点（入 ICU、24、48、72 小时）的病人·时点合并，与第四篇相同。**在该时点后 24 小时内删失的病人·时点不进入主要终点**，人数单独报告；敏感性分析 S1 把 SDU 去向算作离开，此时没有这类删失 |
| 从 24/48/72 小时起模拟 | 只纳入该时点仍在 ICU 段且存活的病人，从其实际 `fstate`、转出条件状态和单元类型出发（与第四篇相同） |

---

## 8. 离开 ICU 后（P1a、P1b）

以 ICU 段结束时刻为 t₀，规则与 MIMIC 相同（模拟器方案 v1.0 第 2.1 节）：

| 项目 | eICU 规则 |
|---|---|
| 进入离开后阶段 | 存活离开 ICU（第 5 节）且未被截断 |
| P1a 直接离开医院 | 出院时刻（`hospitaldischargeoffset` 换到住院时间轴）− t₀ ≤ 1 小时 |
| P1b 再入 ICU | 同一 `patienthealthsystemstayid` 中，入科时刻 > t₀ 的下一条单元记录（ICU 段已串接，所以不会把紧接转单元算作再入）。只能看到接入 eICU 的单元，写入局限 |
| P1b 院内死亡 | `hospitaldischargestatus` = Expired，时刻 = 出院时刻 |
| P1b 出院 | 出院时刻（存活） |
| 事件归属、同一行多事件、Δ < 0 | 与 MIMIC 相同：h = max(0, ⌈Δ⌉ − 1)，Δ ≤ 72；死亡 > 再入 ICU > 出院；Δ < 0 者排除并计数 |
| `hospitaldischargestatus` 缺失 | 不进入 P1b 评价，计数报告（核查表中全队列 1.2%） |
| `exit_fstate`、`exit_ready`、`exit_inter`、`log_los`、`after_hours` | 离开时最后一行的过滤态、转出条件状态、单元类型；log(max(T, 1))；第 2.2 节的当地钟点 |

---

## 9. 缺失与适用范围汇总

| 情形 | 处理 |
|---|---|
| 卒中类型不明 | 排除（1.4） |
| GCS 超过 6 小时无记录 | 未满足（冻结规则，不放宽）；主分析人群已限于 GCS 合格医院 |
| 癫痫发作 | 不可观察，按无发作 |
| 高流量吸氧、无创通气没有设备记录 | 按"未观察到"处理（与 MIMIC 缺测时相同），不推断 |
| 医院不用 infusionDrug | 不在主分析人群中；扩展人群只用于从入 ICU 起的模拟，不需要这些输入 |
| 检验缺测 | 不阻止（与 MIMIC 相同） |
| 钟点偏移不确定 | 第 2.2 节的规则；敏感性分析 S2 |
| 星期未知 | 第 2.3 节平均 |
| 超出模型适用范围 | ICU 段超过 720 小时不模拟（与 MIMIC 相同）；所有 eICU 单元类型均可映射，没有"超出适用范围"的单元 |

---

## 10. 锁定前允许做的检查（不涉及结局）

1. 第 1.2 节串接：串接的单元记录数、各 `unitstaytype` 的数量。
2. 第 2.2 节钟点偏移：按地区列出各医院选定的偏移和 L1 距离。
3. 固定输入（年龄、卒中类型、再灌注、入科来源、起始单元类型）与 MIMIC 建模集的比较。
4. 附录术语清单的匹配记录数，以及未被收录的新药名、新条目（只列名称和数量）。
5. 6.1 区间重建：每类药物重建出的输注时长中位数（输注时长不是任何模块的结局）。

病情状态、转出条件状态的分布，以及任何结局，都在锁定之后与冻结模型的结果一起产生。

---

## 11. 与映射有关的敏感性分析

| 编号 | 内容 |
|---|---|
| S1 | 离开去向为 SDU 者直接算作离开 ICU（C1 后两类合并），不串接 `stepdown/other` 记录 |
| S2 | 所有医院的钟点偏移 +1 小时、−1 小时（夏令时不明） |
| S3 | 周末全部按工作日、全部按周末，作为上下界 |
| S4 | GCS 只有 `GCS Total` 的时刻也算一次 GCS 记录（只影响"GCS 未知"） |
| S5 | 语言分按原样使用（不因有创通气视为不可评估） |
| S6 | 6.1 的桥接间隔改为 12 小时 |
| S7 | 人群改为 39 家 GCS 合格医院中卒中类型明确的全部病人（不论是否在用 infusionDrug） |
| S8 | 对不完整或不在定义内的高渗盐水名称从宽解释：计入 1.8% / 2% 氯化钠（浓度不在定义内）、未注明浓度的高渗盐水（浓度未注明）、`3% (ml/hr)`（溶质未注明）。三类在冻结词典的 `s8_reason` 中分别标记，结果分类报告。S8 检验的是从宽解释不完整药物名称是否改变结果，不只是不同浓度高渗盐水的影响（审核意见） |
| S9 | treatment 条目的作用时间由 6 小时改为 12 小时（审核意见第 5 点） |
| S10 | 转出条件完全不使用 treatment 条目（只用有区间或设备记录的来源） |
| S11 | 再灌注不使用输注表阿替普酶（规则 R1）这一来源（审核人最终意见第 3 条） |
| S12 | 再灌注不计 mechanical thrombolysis（规则 R2）（审核人最终意见第 4 条） |

敏感性分析只报告，不改变主分析的结论。

---

## 12. 数据治理

eICU-CRD 为受控数据：个体数据不发给任何外部 AI 服务，不再分发，不在对话中打印数据行。代码放在 `桌面/卒中流程预测MIMIC IV data/10_paper5_eicu_simulator/`，数据路径从 `data_paths.cfg` 读取。

---

## 附录 A：新增术语（已审核）

**补充（v1.1，已审核并冻结，2026-11-11）**：锁定前检查发现 infusionDrug 中 10 个高渗盐水写法（HTS、NSS 3%、3% NA CL、拼写错误等）未进入审核清单；建议 8 个计入高渗盐水，`3% (ml/hr)`、`HTS (ml/hr)` 未注明药物或浓度，主分析不计、S8 计入（`review_returned/术语补充_v1.1_待审核人确认`）。审核人同意，并要求 NSS 3%、3%Na、3% Hyertonic 保留解释备注，第 9、10 条分别标记不确定性来源；已冻结为 `frozen_dictionary_p5_v1.1`（MANIFEST、CHANGELOG 记录变更）。提取代码的新名称检查已扩大到所有含 3%、23.4、hypertonic、HTS 的输液名，按 v1.1 检查结果为 0。

**2026-11-11 审核结果**：审核人"有条件通过"。逐条意见和规则已逐行落实到 `10_paper5_eicu_simulator/review_returned/termlist_A1–A4_*_DECIDED.csv`（每行有 FINAL_DECISION 和依据）；与自动建议不同的行见同目录 `changes_*.csv`；4 条待审核人最终确认的见 `待审核人确认.csv`。4 条待确认条目的最终意见（2026-11-11）：mask vent 不计；HF 40% 不计；输注表阿替普酶有条件计入（规则 R1）；mechanical thrombolysis 有条件计入（规则 R2）。**已冻结为 `frozen_dictionary_p5_v1.0/`（2026-11-11，含 MANIFEST 与 SHA-256），现行版本为补充后的 `frozen_dictionary_p5_v1.1/`**，以冻结文件为准，下面的初稿只作历史记录。

主要修订：A1 中文丘里面罩（venti）、"off vent"、高流量面罩不计；约 70 条 A/C 模式参数记录计入有创通气；十余条高流量鼻导管缩写计入；"呼吸机 + CPAP / 压力支持"一类新设为"类型不明"，计入呼吸支持但不用于判断有创。A2 中未注明浓度的高渗盐水、non-PRBC 不计；输注表中的阿替普酶有条件计入再灌注。A4 中 reteplase、streptokinase 不计。

以下为审核前的初稿：

第二篇冻结词典已覆盖升压药、镇静药、通气和 CRRT，这些原样沿用。以下是第五篇新增的部分。按第二篇的做法，先用审计脚本列出队列中所有匹配和未匹配的名称及数量，经临床审核后冻结为 `frozen_dictionary_p5_v1.0/`。下面列的是根据核查结果拟定的初稿。

**A1 吸氧方式（呼吸条件 (c)）**
- nurseCharting `O2 Admin Device`（不区分大小写）：ventilator、vent、vent 开头的模式（如 VENT SIMV）、ETT、BiPAP、CPAP、BiPAP/CPAP、HFNC、high flow nasal cannula
- respiratoryCharting `O2 Device`：Ventilator、ETT、Bi-PAP、CPAP、High flow nasal cannula、Heated high flow nasal cannula
- respiratoryCharting `Oxygen Delivery Method`：Mechanical ventilator、CPAP
- 不计入：nasal cannula、room air、trach collar / trach mask、venturi mask、non-rebreather、face mask、aerosol mask、High flow mask（MIMIC 只计高流量鼻导管）

**A2 infusionDrug 药名**
- 持续静脉降压药：名称含 nicardipine / Cardene、clevidipine / Cleviprex、labetalol、esmolol / Brevibloc、nitroprusside / Nipride。不含 diltiazem、hydralazine（MIMIC 也不计）
- 胰岛素：名称含 insulin

**A3 高渗盐水、甘露醇、输血**
- 高渗盐水：infusionDrug 名称含"3%"且为氯化钠（如 `3% Sodium Chloride IVF Infused`、`3% NS`）或含 23.4%；intakeOutput `Hypertonic saline 3%`、`Volume (mL)-sodium chloride (hypertonic) 3 % solution`、`Volume (ml) 3% NaCl`、`3% saline`；treatment 含 `hypertonic saline administration` 或 `hypertonic fluid`
- 甘露醇：infusionDrug、intakeOutput 名称含 mannitol / Osmitrol；medication 静脉途径的 mannitol；treatment 含 `|mannitol`
- 输血（与 MIMIC 相同，限红细胞、血小板、血浆，不含冷沉淀）：intakeOutput `pRBCs`、`FFP`、`Platelets`、`Volume-Transfuse red blood cells`、`Volume-Transfuse platelet pheresis`、`Volume-Transfuse plasma`、`Volume (ml)-Transfuse - Leukoreduced Packed RBCs`；infusionDrug `PRBC`、`Volume-Transfuse RBC`；treatment `blood product administration` 下的 packed red blood cells、platelet concentrate、fresh frozen plasma。不含 Blood Loss、NS for Blood Administration

**A4 再灌注**
- treatment：`neurologic|ICH/ cerebral infarct|thrombolytics` 及其下各条（alteplase、tenecteplase、mechanical thrombolysis）
- 不计入：medication 中的 alteplase 2 mg（导管通畅）；infusionDrug 中的 TPA flush；心血管、肺血管路径下的溶栓条目

---

## 附录 B：锁定前完成的事项（全部完成）

1. ~~新增术语的审计、临床审核与冻结~~（已完成，2026-11-11：`07_freeze_term_dictionary.py` → `frozen_dictionary_p5_v1.0/`）。
2. ~~把规则 R1–R5 和 6.5 节的时间规则写进提取代码并做单元测试~~（已完成，2026-11-11：`10_paper5_eicu_simulator/p5lib.py`，40 个单元测试全部通过，`tests/test_p5lib.py`）。
2a. ~~审核人确认 10 个补充名称后，冻结词典 v1.1~~（已完成，2026-11-11：`07b_freeze_term_dictionary_v1_1.py`）。
3. ~~运行第 10 节的检查，写出三份固定名单~~（已完成，2026-11-11：`08_prelock_checks.py` → `prelock/`）。
4. ~~本表改为 v1.0 并锁定~~（2026-11-11），再写第五篇的分析方案（沿用第四篇模拟器方案的评价指标，只补充跨医院异质性分析）。

## 修订记录

| 版本 | 日期 | 内容 | 是否已看过 eICU 结局 |
|---|---|---|---|
| v0.1 | 2026-11-11 | 初稿，依据核查表 | 否 |
| v0.2 | 2026-11-11 | 落实术语审核意见：呼吸支持"类型不明"一类；语言分规则只用明确有创的记录；再灌注增加有条件的输注表来源、排除 reteplase / streptokinase；高渗盐水与输血的边界；新增 6.5 各来源的时间映射与重复记录说明；新增敏感性分析 S8–S10 | 否 |
| v0.3 | 2026-11-11 | 落实审核人对 4 条待确认术语的最终意见（mask vent、HF 40% 不计；输注表阿替普酶规则 R1；mechanical thrombolysis 规则 R2）；新增术语冻结为 `frozen_dictionary_p5_v1.0`；新增敏感性分析 S11、S12；附录 B 加入代码落实与单元测试一步 | 否 |
| v0.4 | 2026-11-11 | 锁定前检查后的两处修订（均未看任何结局）：2.2 节钟点偏移改用本院 eICU 全部住院的检验时刻（原规定下 113 家医院数据不足）；冻结词典补充 10 个高渗盐水写法（v1.1，待审核人确认）。固定名单、提取代码与单元测试已完成 | 否 |
| **v1.0** | **2026-11-11** | **锁定**。相对 v0.4：第五篇冻结词典改为 v1.1（补充 10 个高渗盐水名称，审核人同意）；S8 的解释按审核意见改写，三类不确定性来源分别标记 | **否** |
