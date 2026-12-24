# Kaggle Projects

> 竞赛项目 & 方法论笔记。每一项都写清：**问题 → 方法 → 结果 → 我做了什么 → 复现入口**。

## 项目

| # | 项目 | 竞赛 | 类型 | 指标 | 结果 |
|:--:|------|------|------|------|------|
| 1 | [Name That LLM](kaggle_series/name_that_llm/) | name-that-llm | 18 类文本归因 | Balanced Accuracy | 自建基线 **0.2993** / 复现公开方案 **0.767**（top 4.5%，11269 队） |
| 2 | [量子电路编译](kaggle_series/qcc_quantum/) | google-verifiable-quantum-circuit-compilation | 量子电路优化（Code Comp） | 成本型指标（越低越好） | 公开方案复现 **33.63202**（top 4.3%，4713 队） |
| 3 | [S6E6 Stellar Classification](kaggle_series/playground_s6e6_stellar/) | Playground S6E6 | 3 分类 | Balanced Accuracy | **Top 8.34%**（#235/2817） |
| — | House Prices | Getting Started | 回归 | RMSLE | 已放弃 |

## 目录结构

```
kaggle_series/
├── name_that_llm/          # 18 类 LLM 作者识别（0.744）
│   └── README.md           # 方法、结果、迭代拆解链接
├── qcc_quantum/            # 量子电路编译（33.63202）
│   └── README.md           # 方法、按任务择优合并实验、反直觉发现
└── playground_s6e6_stellar/  # S6E6（Top 8.34%）
    ├── optimize_v*.py        # 多版本迭代
    ├── ensemble_cells.py     # 跨架构集成
    ├── experiment_logger.py  # 实验日志体系
    ├── STRATEGY.md
    └── experiment_logs/      # 逐版本记录（jsonl）
```

另有一个独立仓库 [ntl-own-baseline](https://github.com/k1ngW/ntl-own-baseline)：name-that-llm 的自建零依赖基线（0.2993）+ 公开方案 0.724→0.744 的逐代拆解（含 CI 自测）。

## 参赛记录

| 日期 | 竞赛 | Public | 排名 |
|------|------|:--:|:--:|
| 2026-06-30 | S6E6 Stellar Classification | 0.97054 | **#235/2817（Top 8.34%）** |
| 2026-12-24 | name-that-llm | **0.767** | top 4.5%（11269 队） |
| 2026-12-11 | 量子电路编译 | **33.63202** | top 4.3%（4713 队） |

## 技术栈

```
Python: pandas, numpy, scikit-learn, xgboost, lightgbm, catboost, matplotlib, seaborn
R:     tidyverse, glmnet, xgboost, caret, rmarkdown
工具:  Kaggle API / kernel 推送 / verifier 调用
```

## 快速开始

```bash
cd kaggle_series/playground_s6e6_stellar
python run_all.py
```