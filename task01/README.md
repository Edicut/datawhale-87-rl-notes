# 同一道题全答对，为什么模型没更新？｜Agentic RL Lab 第 87 期 Task01

这次我跑了第一次 GRPO 训练。看日志时，第一行就有个反常的结果：reward 是 1，train_tokens 却是 0。

我在 Windows 上用 uv 配置了环境，用 PyTRIO 做远程采样和训练，用 SwanLab 记录实验。模型是 Qwen3.5-4B，题目来自 GSM8K。每轮取 4 道题，每道题让模型答 8 次，最多生成 512 个 token。

第一轮，32 个回答全对了。课程代码用每个回答的奖励减去同组平均奖励，得到优势值。组内都是 1，减完就全是 0。同一道题的答案得分完全一样，程序直接跳过了更新。

第二轮只答对了 30 个，反倒更新了模型。有一道题的 8 个回答里，6 个答对、2 个答错，这一组进入训练，共 2,472 个 token。再看第 4 轮，正确率只有 75%，同样没更新。原来这轮是 3 道题全对、1 道题全错，组内还是没有差异。

之前我用信息熵来想这件事。简化成每次独立采样、答对概率相同的情况，如果答对概率是 p，一组 8 次采样里既有对也有错的概率就是 1 − p⁸ − (1 − p)⁸。它在 p = 0.5 时最高。这个计算解释了什么时候容易出现组内差异，但一次全对并不能证明这道题一直很简单。

这次共跑了 10 轮，40 道题，320 个回答。其中 285 个被评分函数判为正确（89.06%），14 组有对有错，实际执行了 8 次优化器更新。我现在看曲线会把平均奖励和同分组的比例一起看。每轮题目都变了，还不能用这一次训练断言模型能力提升。

![训练曲线与逐步记录](training-curve.png)

- SwanLab 实验记录：https://swanlab.cn/@Edicut/agentic-rl-lab-grpo/runs/nvfjr331
- 课程：https://datawhalechina.github.io/agentic-rl-lab/experiments/grpo/
- 训练脚本：https://github.com/datawhalechina/agentic-rl-lab/blob/main/experiments/grpo/01-demo-sync.py
