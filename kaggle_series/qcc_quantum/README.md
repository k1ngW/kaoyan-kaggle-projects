# Google 可验证量子电路编译（QCC）

| | |
|---|---|
| 竞赛 | [google-verifiable-quantum-circuit-compilation](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation)（Featured，$150k） |
| 任务 | 提交可验证的量子电路，压缩三个子任务（invsqrt / dqi / dfthcsos）的代价 |
| 指标 | Google Quantum AI Metric（**越高越好**；含私有随机 salt） |
| 数据 | 三个任务的样例与官方 verifier（`kickmix.so` + `verifiers/`），submission.zip 可达 ~120 MB |

## 我的成绩

| 提交 | 分数 | 说明 |
|---|---|---|
| 复现公开方案（两版） | 33.62285 / **33.63202** | 当时排 1765 / 5385（top 32.8%） |
| **后续：追到公开前沿（33.795 → 33.94667 → 33.96825）** | **33.96825** | 第 450 / 5729 队（top 7.9%，铜牌区） |
| **自做实验：按任务择优合并** | 33.63195 | 见下 |

## 我做的事：按任务择优合并（merge experiment）

**思路**：三个子任务独立计分 → 对每个任务分别用官方 verifier 打分，取 cost 更低的那版，组装成新提交。

**结果（官方 verifier，三任务全 PASS）**：

| 任务 | 候选 A | 候选 B | 合并选的 |
|---|---|---|---|
| invsqrt | 60,127.79 | 60,127.79 | 平分 |
| dqi | 307,617,949,593 | **306,423,123,329** | B（低 0.39%） |
| dfthcsos | **244,111,036.89** | 244,309,440.86 | A（低 0.08%） |

**每个任务都拿到了两版中的最优** —— 数学上不劣于任一输入。

## 一个反直觉的发现

**「每个子任务都更好」≠「总指标更好」**：

- verifier 层面：三个任务全部是最优
- LB 层面：33.63195，**比单独的 33.63202 低 0.00007**

原因两点：

1. **聚合函数未知**：总分不是简单加和（可能归一化/加权），我们没验证过
2. **私有 salt**：验证带随机 salt，同一份代码两次提交会差 0.000x 级

**教训：优化子项之前，先确认指标怎么聚合。** 这条对任何多子任务比赛都成立。

## 工程

- Code Competition：本地不传 CSV，直接 `kaggle competitions submit -k <kernel> -v <ver> -f submission.zip`
- verifier 调用：`PYTHONPATH` 要含 `kickmix` 与 `verifiers`；`cwd` 要在 `verifiers/`
- 用 `run_json` 从 stdout 里挖 JSON（verifier 会混打日志）
