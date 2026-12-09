# ADC-007 Pipeline Lab

两条独立但在同一页面可见的实验路径：

* TypeScript **forward-only 调度模拟**保留四阶段时间线。同虚拟设备按微批次提交顺序串行，阶段依赖限制启动时间。不是1F1B训练调度，不保证最优调度，不执行GPU。总时间和吞吐使用输入的模拟毫秒。`idleMs`为完整作业窗口减阶段忙碌时间；`tailIdleMs`为全作业结束减该阶段最后结束。激活数值为假设估计，不是实际驻留峰值。
* Python标准库 **CPU真实数值训练**：8维输入、12维tanh隐藏层、标量线性输出、均方损失与一次同步SGD。每个微批次真实前向/反向，所有微批次使用同一版本参数，以实际全局样本数归一；最后才更新参数。含唯一sample ID、原序输出、完整梯度、更新参数、末批分组。原 `train_step` 是顺序执行，不提供通信、检查点迁移、GPU或跨步异步训练。
* 新增独立的 **两阶段交错数值训练入口** `native/pipeline.py`：阶段0和阶段1按微批交错执行真实前向/反向，最多两个微批的激活在途，所有事件标记同一参数版本；全部反向贡献完成后只更新一次。返回事件轨迹、样本输出、全量梯度和更新参数。执行仍是单进程CPU事件顺序，不是物理并行或跨训练步异步更新；它与前向耗时模拟互不驱动。
* 新增独立的 **预测+输入敏感性联合训练入口** `native/sensitivity.py`：同一步内对同一参数版本同时评估均方误差与输入雅可比范数（gradient penalty，样本均值 `mean_i ||d pred_i/d x_i||^2`），通过解析二阶双反向同时产出 `mse_gradients`、`sensitivity_gradients` 与两者按 `total = mse + λ·sensitivity` 合并的一次同步 SGD 更新，并返回逐样本敏感性。两个目标对更新方向的贡献始终分开记录、可逐项对照。`reference_sensitivity_step` 是结构独立的整批标量参考（按参数 `fsum` 归约），`fd_*` 辅助函数用中心差分独立复核输入雅可比、敏感性损失梯度与总损失梯度。

## 运行

环境：Python 3.9+（无需numpy/GPU）；Node 22+。本次验证环境见生成JSON。

```sh
npm ci
npm run test:native
npm run benchmark
npm run benchmark:pipeline
npm run benchmark:sensitivity
npm run dev
npm run typecheck
npm test
npm run build
```

`npm run benchmark`更新`public/training-benchmark.json`；开发页面刷新或重新构建后展示它，包括真实输出与梯度。页面调度控件仅改变模拟，不会重新执行Python。页面会明确报告JSON读取失败。文件含源代码SHA256和环境，修改内核后须重新生成；静态网页没有Python执行服务。

`npm run benchmark:pipeline`更新`public/pipeline-benchmark.json`，独立记录交错数值执行和原同步训练在同一输入上的重复墙钟、分轮`tracemalloc`分配峰值，以及对独立整批参考的输出、梯度、参数误差。事件记录含微批编号、阶段、前反向和参数版本。页面另有只读卡片展示这份命令快照；模拟控件不会重新执行数值训练。`tracemalloc`不是进程RSS或显存；该入口不能证明跨设备吞吐。

`npm run benchmark:sensitivity`更新`public/sensitivity-benchmark.json`：记录联合训练步与原纯MSE入口在同一负载上的重复墙钟和分轮`tracemalloc`峰值；对独立整批参考给出输出、逐样本敏感性、两套分项梯度、合并梯度、参数与三个标量损失的最大绝对误差（门槛1e-12）；附中心差分输入雅可比在 ε=1e-2…1e-11 的误差扫描（先随截断误差下降、极小 ε 处因舍入回升的U型曲线，极小扰动不稳定性被显式测量而非掩盖）；以及连续多步内核与参考参数轨迹的逐步漂移。基准拒绝写入任何非有限值或超门槛结果。页面只读卡片同时展示两个分项损失、两套梯度的规模、参考误差、U型扫描端点和轨迹漂移。

联合训练的验收测试（`native/test_sensitivity.py`）覆盖三类样本并区分两目标对更新方向的实际贡献：**敏感性为零**（输出权重为0时敏感性损失与全部敏感性梯度精确为0，更新只来自MSE）、**预测误差占优**（MSE梯度范数比敏感性梯度大两个数量级，弱λ只引入可单独计算的小移位）、**两者冲突**（同一参数上两套梯度符号相反，可用正λ在隐藏偏置上精确抵消而其余参数仍更新；输出偏置的敏感性梯度恒为0）。另含不同微批划分对独立参考的一致性、样本重排不变性、`λ=0`与原`train_step`逐位对齐、20连续步对齐，以及对参数的中心差分梯度复核和非法λ/ε/微批/非有限输入的拒绝。

独立整批标量参考使用独立前向循环、按列归约梯度；测试还用中心差分检查每个参数梯度。正常、非整除尾批、单样本、不同微批大小、重复ID、非法维度/非有限输入、样本重排和20步更新均覆盖。有限输入仍可能导致算术溢出；原生内核检测非有限输出/梯度/更新并拒绝返回，基准禁止写入NaN/Infinity。模拟时间或派生指标超出浮点表示范围也明确拒绝。新增可手算的tanh(0)梯度与全局均值归一化测试。基准最大绝对误差门槛1e-12适用于内置小规模float64负载；不宣称普遍数值误差保证。

```sh
python3 native/benchmark.py --samples 1025 --microbatch 64 --repeat 7 --output /tmp/adc007-large.json
python3 native/pipeline_benchmark.py --samples 1025 --microbatch 64 --repeat 7 --output /tmp/adc007-pipeline-large.json
python3 native/sensitivity_benchmark.py --samples 1025 --microbatch 64 --repeat 7 --steps 20 --output /tmp/adc007-sensitivity-large.json
```

每轮从相同参数重做一个训练步；预热一次，墙钟`perf_counter_ns`重复7次并保留原值。另做7次`tracemalloc`测内核新增Python分配峰值，不把内存跟踪开销混入墙钟。该值包含返回输出/梯度/参数与sample ID分组，不含预先生成的输入、初始参数、解释器及进程RSS。它不是显存，也不能代表仅激活内存。固定种子保证数据一致，不保证不同机器墙钟一致；基准不是GPU性能。所有候选题仍须逐题建立真实预算和独立P5/P6验收。

## 提示词文档

项目根目录已有[10 条 0-1 与 5 条 Feature 提示词文档](adc-007_提示词_1209.md)，采用可直接使用的标准题面版式。验收状态、预算与 P5/P6 证据单独记录在项目外审计。
