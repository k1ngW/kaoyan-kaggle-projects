# Name That LLM — 18 个前沿 LLM 的作者识别

| | |
|---|---|
| 竞赛 | [name-that-llm](https://www.kaggle.com/competitions/name-that-llm)（Featured，$50k） |
| 任务 | 给定一段 40–250 词的文本，判断 18 个前沿 LLM 中哪个写的 |
| 指标 | **balanced accuracy**（18 类召回的平均） |
| 数据 | train 2699 条 / 150 个 prompt / 18 类；test 只给 id + text |
| 结构 | 每个 prompt 恰好被 18 个模型各答一次 → 组内是一个排列 |

## 我的成绩

| 版本 | 分数 | 名次 |
|---|---|---|
| 自建基线（char TF-IDF + 逻辑回归，零外部依赖） | **0.2993**（分组 CV） | — |
| 复现公开方案（截至 2026-12-24 的公开上限） | **0.767** | top 4.5%（11269 队） |

## 我做了什么

**1. 自建零依赖基线（`kaggle-featured/name-that-llm/own/`，另一个仓库）**

- char_wb 3-5 gram TF-IDF（66,363 维）→ multinomial 逻辑回归 → GroupKFold(prompt_id)
- 测试集无 prompt_id：用 char 4-5 gram + KMeans 反推分组 → 组内匈牙利分配
- 4 条提交前 assert；kit 五个可复用块 + 合成数据自测 + GitHub Actions CI

**2. 量出「证据源」的收益空间**

- 风格特征（char n-gram）天花板 0.30；公开方案 0.73+
- 差距不在模型，在**证据源**——用各生成器自身的似然给文本打分（生成器指纹），而不是看文风
- 见 [docs/why-030-vs-073.md](https://github.com/k1ngW/ntl-own-baseline/blob/master/docs/why-030-vs-073.md)

**3. 拆解公开区 0.724 → 0.744 的二十多代方案**

- 每一代改了哪个常量、为什么涨、噪声多大，记录在 [docs/迭代思路.md](https://github.com/k1ngW/ntl-own-baseline/blob/master/docs/%E8%BF%AD%E4%BB%A3%E6%80%9D%E8%B7%AF.md)
- 归纳出三条判据（看新方案先问）：加通道还是调权重 / 改的是哪个子集 / 有没有去混淆

**4. 复现流水线（工程）**

- 自动追踪公开方案（auto_fork）：按标题声称分抓取 → 检查是否真会写 submission → 路径重写到挂载点 → push
- 依赖体检：kernel 的 dataset/model/kernel 依赖是否还活着（Kaggle 镜像会静默消失）
- 提交走 kernel 输出（`-k <kernel> -v <ver> -f submission.parquet`），避免本地大文件上传

## 学到的三件事

1. **先测误差分布，再决定攻哪里**——公开区选 GPT 四兄弟，是因为混淆矩阵里只有它「在强栈里还乱」
2. **加新证据通道 > 调权重**——前者 +0.003，后者 +0.001 且在噪声内（同码重跑噪声 ±0.002）
3. **去混淆因子是硬要求**——同 prompt 配对、只用标签差异特征，否则学到的常是话题/来源

## 复现

见 [ntl-own-baseline](https://github.com/k1ngW/ntl-own-baseline)：`python ntl_pipeline.py`（Kaggle CPU 约 90 秒）。