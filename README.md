# ReasoningRL Lab

**面向有限计算预算的 GRPO 训练效率实验，从 SFT 异常诊断到难度感知采样。**

项目以 Qwen3-1.7B 为起点，在单张 AMD RX 9070 XT 上完成 completion-only LoRA SFT、GRPO、独立重载评测与成本记账。实验关注如何把计算分给更容易产生组内学习信号的题，并检验这些信号能否转化为开发集准确率。

![Python 3.12](https://img.shields.io/badge/Python-3.12-334155?style=flat-square)
![Qwen3-1.7B](https://img.shields.io/badge/Model-Qwen3--1.7B-334155?style=flat-square)
![TRL 0.23.1](https://img.shields.io/badge/TRL-0.23.1-334155?style=flat-square)
![Windows ROCm](https://img.shields.io/badge/PyTorch-Windows%20ROCm-334155?style=flat-square)

## 核心成果

- **SFT 退化诊断。** 复现了 SFT 后的正确率下降与生成截断。在监督样本、token 数和更新步数相同的对照中，学习率从 `1e-4` 降至 `1e-5`，128 道开发题的正确数从 **64 增至 106**，截断数从 **40 降至 0**。
- **固定预筛提高有效信号。** 早期的零优势组比例从 **81.1% 降至 51.9%**，计入探测与独立评测后，每秒有效 completion 提高约 **72%**。256 题池复验中，端到端成本完整的子集提高 **65.06%**。
- **准确率证据仍不稳定。** 在 1,024 道新开发题上，固定预筛相对全池均匀和同规模随机子集的可观测准确率差区间均包含 0。缓存动态加权在两组开发题上的差值方向也不一致。

[实验结果](#实验结果) · [快速开始](#快速开始) · [文档与许可](#文档与许可)

## 实验图表

![64 题池固定预筛与均匀采样的训练信号和端到端成本](reports/comparisons/desktopfilter_20261110/mechanism_and_cost.png)

*早期 64 题池对照。U 为全池均匀采样，F 为固定预筛后均匀采样。图中比较组内奖励构成、单位计费时间的有效 completion 和端到端成本。*

## 训练流程

```mermaid
flowchart TD
    D["GSM8K 分簇与划分"] --> S["Qwen3-1.7B · completion-only LoRA SFT"]
    D --> P["GRPO 候选题池"]
    P --> B["难度探测 · 每题生成 4 次"]
    S --> B
    P -->|全池均匀采样| A["选题与采样"]
    B -->|预筛或难度加权| A
    A --> G["GRPO · 每题 4 个 completion"]
    S -->|初始权重| G
    G -.->|仅动态策略更新缓存| A
    G --> E["保存终点 · 新进程重载评测"]
    B -.-> C["端到端成本账本"]
    G -.-> C
    E -.-> C
```

## 核心实现

- **监督与奖励。** SFT 屏蔽 prompt 和 padding，只监督完整回答及 EOS，超长标准解整条跳过。GRPO 对同题生成 4 个 completion，按最终数值答案计算二值奖励，截断的 completion 由 loss mask 屏蔽。[SFT 编码](src/reasoning_rl/modeling.py) · [SFT 与 GRPO 训练](src/reasoning_rl/training.py)
- **难度感知选题。** 一组回答全对或全错时，组内优势为零。固定预筛保留 4 次探测中成功 1–3 次的题。静态加权固定初始成功率估计，缓存动态加权复用训练 rollout 更新估计，对中间难度题赋予更大权重，并保留均匀采样的概率。[固定预筛](src/reasoning_rl/prefiltering.py) · [加权采样](src/reasoning_rl/sampling.py)
- **统一预算与终点评测。** GSM8K 按题面近重复簇划分。各策略从同一组权重出发，共享该轮端到端预算上限。探测、训练、评测与进程开销各自记账，剩余评测额度留在评测端。训练记录覆盖实际优势、loss mask、梯度和权重变化，终点由新进程重载后统一评测。[独立评测](src/reasoning_rl/evaluation.py) · [实验协议](docs/PROTOCOL.md)

## 实验结果

### SFT 强度排查

这两个候选都训练 32 步，使用相同的 128 条监督样本和 15,160 个监督 token，仅调整学习率。

| 学习率 | 开发题正确数 | 生成截断 |
| --- | ---: | ---: |
| `1e-4` | 64/128 | 40/128 |
| `1e-5` | 106/128 | 0/128 |

实现核验覆盖 token 边界、loss mask、EOS 和权重重载。按预登记规则，另选 `1e-5`、8 步的 SFT 权重作为后续 GRPO 的共同起点。[诊断报告](reports/comparisons/desktoprepair_20261106_152712/findings.md) · [复现](docs/REPRODUCING_REPAIR_20261106.md)

<!-- LARGE_FILTER_CURRENT_BEGIN -->
### 固定预筛复验

早期实验比较全池均匀采样（U）与固定预筛后均匀采样（F）。复验扩大训练池，新增与 F 同规模的随机子集（R），用来检验收益是否来自难度筛选本身。复验用三组独立探测结果形成 F/R 子集，各组共用同训练种子的 U 终点。所有权重在新开发集首次评测前锁定。

| 对照项 | 早期固定预筛 | 扩大规模复验 |
| --- | --- | --- |
| 训练池与开发评测 | 64 题池中预筛保留 16 题，使用 128 道开发题 | 256 题共同池，使用后置隔离的 1,024 道新开发题 |
| 零优势组比例（U → F） | 81.1% → 51.9% | 75.67% → 35.39%，汇总全部已复核训练终点 |
| 有效 completion / 计费端到端秒（U → F） | 0.10233 → 0.17646（+72.45%，3 个配对种子） | 0.09727 → 0.16055（+65.06%，成本齐全的 3 个训练种子） |
| 开发准确率差（F − U） | +1.56 pp，条件 95% 区间 [−0.78, +4.17] pp，3 个配对种子 | −0.293 pp，条件 95% 区间 [−0.923, +0.346] pp，11/15 个可观测配对 |
| 开发准确率差（F − R） | — | −0.285 pp，条件 95% 区间 [−0.741, +0.155] pp，12/15 个可观测配对 |

有效 completion 指实际组内 advantage 非零且 loss mask 非空的生成样本。表中的计费秒包含应计探测、训练和独立评测，复验吞吐只用全池均匀采样和三组 F/R 都完成评估且计费记录完整的训练种子。准确率区间按固定模型和种子重采样开发题，复验以近重复题簇为单位。

复验完成了 35 个训练终点，37 个评估对象中有 32 个取得完整结果，其中包括公开模型和 SFT 起点。另 5 个对象因评估故障耗尽重试，原定完整矩阵的准确率与工程阈值仍无法判定。[早期报告](reports/comparisons/desktopfilter_20261110/findings.md) · [复验报告](reports/comparisons/desktopfilterrep_2026-11-10_235416/findings.md) · [配对与成本口径](reports/comparisons/desktopfilterrep_2026-11-10_235416/summary.json) · [复现入口](docs/REPRODUCING_FILTER_REPLICATION_20261110.md)

<!-- LARGE_FILTER_CURRENT_END -->

### 静态与缓存动态加权

三种策略使用同一个 44 题训练池，各运行 3 个种子。比较集和确认集互不重叠，各有 128 道开发题。

| 采样策略 | 比较集准确率 | 确认集准确率 |
| --- | ---: | ---: |
| 均匀采样 | 85.16% | 80.47% |
| 静态加权 | 85.16% | 79.95% |
| 缓存动态加权 | 85.94% | 79.43% |

缓存动态加权相对均匀采样分别变化 +0.78 pp、−1.04 pp。[采样对照报告](reports/comparisons/desktoprepair_20261106_152712/findings.md)

## 快速开始

项目依赖 Python 3.12。先按设备配置 PyTorch 与项目虚拟环境，再从仓库根目录查看 CLI 或运行回归测试。

| 环境 | 安装与复现 |
| --- | --- |
| AMD / Windows ROCm | [台式机环境与依赖](docs/DESKTOP_SETUP_20261105.md) |
| NVIDIA / CUDA | [笔记本复现与失败记录](docs/REPRODUCING_LOCAL.md) |

```powershell
.\.venv\Scripts\python.exe -m reasoning_rl --help
.\.venv\Scripts\python.exe -m pytest -q
```

训练入口为 `python -m reasoning_rl sft` 和 `python -m reasoning_rl grpo`。固定预筛用专用脚本生成并校验冻结题池。[早期固定预筛复现](docs/REPRODUCING_FILTER_20261110.md) · [复验运行记录与工件要求](docs/REPRODUCING_FILTER_REPLICATION_20261110.md)

## 项目结构

| 路径 | 内容 |
| --- | --- |
| [`src/reasoning_rl/`](src/reasoning_rl/) | 数据划分、SFT、GRPO、自定义采样与独立评测 |
| [`configs/`](configs/) · [`scripts/`](scripts/) | 配置与数据、模型版本锁，探测和训练编排 |
| [`experiments/`](experiments/) · [`reports/comparisons/`](reports/comparisons/) | 冻结协议、实验报告、图表和逐终点成本 |
| [`analysis/`](analysis/) · [`tests/`](tests/) | 实验复算、证据核验与回归测试 |

## 局限性

- 两轮预筛实验均使用 Qwen3-1.7B 和 GSM8K，各轮只使用一个候选池。早期复用了确认集，扩大规模复验使用后置隔离的新开发题，公开模型的预训练曝光情况未知。两轮区间均反映固定运行条件下的题目抽样波动。
- 改善信号密度的同时，固定预筛缩小了训练覆盖面。开发评测只按最终数值评分，现有短预算终点可用于比较信号效率与答案准确率。
- GSM8K 正式测试集与 SVAMP 保持封存，正式测试协议尚未冻结。[数据清单](data/manifest.json) · [数据与模型来源](docs/SOURCES.md)

## 文档与许可

- **学习与复现。** [源码学习指南](docs/LEARNING_GUIDE.md) · [硬件与预算](docs/HARDWARE_AND_BUDGET.md) · [相关工作](docs/RELATED_WORK.md) · [固定预筛复盘](docs/PREFILTER_REVIEW_AND_PLAN_2026-11-10.md) · [文档导航](docs/INDEX.md) · [完整索引](docs/README.md)
- **已发布适配器。** [早期固定预筛](https://github.com/INeedSomeSugar/reasoning-rl-lab/releases/tag/fixed-prefilter-dev-20261110) · [发布校验](environment/desktopfilter_20261110-github-publication.json) · [SFT 排查与缓存采样](https://github.com/INeedSomeSugar/reasoning-rl-lab/releases/tag/desktop-repair-cache-dev-20261106) · [发布校验](environment/desktoprepair_20261106_152712-github-publication.json)
- **许可。** 项目源码采用 MIT 许可，基础模型与数据沿用各自条款。[项目许可](LICENSE) · [第三方许可](docs/THIRD_PARTY.md)
