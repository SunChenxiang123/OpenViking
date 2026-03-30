# 大模型推理面试：MoE 与 PD 分离常见问题

## 一、MoE（混合专家模型）

### 基础概念

---

**Q1：什么是 MoE？它的基本结构是什么？**

MoE（Mixture of Experts，混合专家模型）是一种稀疏激活的神经网络架构。其核心思想是：将一个大的 FFN 层替换为多个并行的"专家"网络（Expert），每次前向传播时，由一个 **Router（门控网络）** 为每个 token 动态选择 Top-K 个专家进行计算，其余专家不参与本次计算。

基本结构：
```
输入 token
   ↓
Router（门控网络）：计算每个专家的权重分数
   ↓
Top-K 选择：选出分数最高的 K 个专家
   ↓
Expert 1 ... Expert N（只有 K 个被激活）
   ↓
加权求和输出
```

典型代表：Mixtral 8x7B（Top-2/8专家）、DeepSeek-MoE、Switch Transformer（Top-1）。

---

**Q2：MoE 与 Dense 模型相比，有什么优缺点？**

| 维度 | MoE | Dense |
|------|-----|-------|
| 参数量 | 大（总参数多）| 小 |
| 激活参数量 | 少（每次只激活部分专家）| 等于总参数 |
| 计算量（FLOPs）| 低 | 高 |
| 内存占用 | 高（需加载全部专家权重）| 低 |
| 推理速度（单请求）| 快（激活参数少）| 视规模而定 |
| 负载均衡 | 需要专门设计 | 天然均衡 |
| 专家坍塌风险 | 存在 | 无 |

**核心优势**：用更少的计算换取更大的模型容量（capacity），实现"大模型能力 + 小模型计算量"。

**核心挑战**：
1. 显存压力大：所有专家权重都需常驻或频繁换入显存
2. 负载不均衡：部分专家被频繁选中，部分几乎闲置
3. 通信开销：多卡部署时专家分布在不同设备，需要 All-to-All 通信

---

**Q3：MoE 中的 Router 是如何工作的？常见的路由策略有哪些？**

Router 本质上是一个线性层 + Softmax，将 token 的隐层向量映射为对每个专家的概率分数，然后选取 Top-K。

常见路由策略：

1. **Token-Choice（标准 Top-K）**：每个 token 自主选择 Top-K 专家，最常用。问题是可能导致负载不均衡。

2. **Expert-Choice**：反过来，每个专家选择自己处理 Top-K 个 token，天然负载均衡，但部分 token 可能被多个专家处理或完全跳过（训练/推理不一致）。

3. **带辅助损失的 Top-K**（Switch Transformer / Mixtral）：在 Token-Choice 基础上，引入负载均衡辅助损失（Auxiliary Loss），惩罚分配不均衡的行为，促使所有专家被均等使用。

4. **随机路由**（如 Switch Transformer 的备用专家）：当主专家已满时，随机分配到备用专家，防止溢出丢失。

---

**Q4：什么是专家并行（Expert Parallelism）？它与张量并行有何区别？**

**专家并行（EP）**：将不同的专家分布在不同的 GPU 上，每张 GPU 只存储并计算部分专家。每个 token 经 Router 选出目标专家后，通过 **All-to-All 通信**将 token 发送到持有目标专家的 GPU，计算完成后再通过 All-to-All 将结果汇回。

**张量并行（TP）**：将单个矩阵（权重）按行或列切分到多个 GPU，每次运算需要 All-Reduce 通信。

| 维度 | 专家并行（EP）| 张量并行（TP）|
|------|-------------|-------------|
| 切分粒度 | 按专家切分 | 按矩阵维度切分 |
| 通信原语 | All-to-All | All-Reduce |
| 通信量 | 与 token 数正相关 | 与激活大小正相关 |
| 适合场景 | MoE 层 | Dense 层 / Attention |
| 负载均衡 | 受路由影响 | 天然均衡 |

实际部署中，MoE 模型通常混合使用 EP + TP + PP（流水线并行）。

---

**Q5：MoE 推理时显存如何优化？**

1. **专家卸载（Expert Offloading）**：将不常用的专家权重卸载到 CPU 或 NVMe，按需换入 GPU。需要精确的专家访问预测和流水线 overlap 以隐藏 PCIe 传输延迟。

2. **专家缓存（Expert Caching）**：维护一个 LRU 或频率感知的专家缓存，热门专家常驻 GPU，冷门专家动态换入。

3. **量化**：对专家权重进行 INT4/INT8 量化，降低显存占用。由于专家数量多，量化收益显著。

4. **共享专家**（DeepSeek-MoE）：将部分专家设计为所有 token 共享的"通用专家"，减少总参数量，同时保证基础能力不退化。

5. **减少专家数量 / 增大每专家容量**：在模型设计阶段权衡专家数与专家大小。

---

**Q6：MoE 负载均衡为什么重要？如何解决负载不均衡问题？**

**为什么重要**：在专家并行场景下，不同 GPU 持有不同专家。若 token 大量涌入某些专家，持有这些专家的 GPU 成为瓶颈，其他 GPU 空闲，整体吞吐严重下降。即使单卡推理，不均衡也导致部分专家欠训练。

**解决方案**：

1. **辅助损失（Auxiliary Loss）**：训练时增加均衡损失，惩罚专家利用率的方差，强迫 Router 均匀分配。

2. **专家容量限制（Capacity Factor）**：每个专家设置 token 容量上限，超出的 token 被丢弃或路由到备用专家。

3. **动态负载均衡（推理时）**：在线监控各专家负载，动态调整路由权重或复制热点专家到多个 GPU。

4. **Expert Choice 路由**：让专家主动选 token，从机制上保证每个专家处理相同数量的 token。

5. **专家副本（Expert Replication）**：对高频专家创建多个副本分布在不同 GPU，分摊负载。

---

### 进阶问题

---

**Q7：DeepSeek-MoE 有哪些创新点？**

DeepSeek-MoE 的主要创新：

1. **细粒度专家分割（Fine-grained Expert Segmentation）**：将 FFN 维度更细地切分为更多但更小的专家，增加路由组合的多样性，每个 token 可激活更多细粒度专家，降低知识冗余。

2. **共享专家（Shared Experts）**：固定少量专家对所有 token 生效（不经过路由），专门捕捉通用知识，使路由专家专注于特化能力。

3. **更高效的参数利用**：相比同规模 Dense 模型，在相同激活参数下拥有更多总参数，理论上获得更强的模型容量。

---

**Q8：推理时如何处理 MoE 的 token drop 问题？**

Token drop 是指当专家的 token 容量满载时，多余的 token 不被任何专家处理，直接跳过该 MoE 层（等价于残差连接）。

推理时的处理策略：
- **不设容量限制**：推理批次通常远小于训练批次，专家不易溢出，可直接去掉容量约束，确保每个 token 都被处理。
- **动态容量**：根据实际 batch 大小动态调整专家容量，而非固定值。
- **备用路由**：为被主专家拒绝的 token 设置备用专家。

---

## 二、PD 分离（Prefill-Decode 分离）

### 基础概念

---

**Q9：什么是 PD 分离？为什么需要它？**

**PD 分离**（Prefill-Decode Disaggregation）是将 LLM 推理的两个阶段部署在不同的物理实例（节点/GPU 集群）上：

- **Prefill 实例**：专门处理输入 prompt 的并行计算（计算密集型），生成 KV Cache
- **Decode 实例**：专门处理逐 token 的自回归生成（访存密集型），消耗 KV Cache

**为什么需要**：

Prefill 和 Decode 的计算特征截然不同：

| 维度 | Prefill | Decode |
|------|---------|--------|
| 并行度 | 高（序列内并行）| 低（逐 token 串行）|
| 计算类型 | 计算密集（矩阵乘）| 访存密集（矩阵-向量乘）|
| GPU 利用率 | 高 | 低（受显存带宽瓶颈）|
| 延迟敏感性 | TTFT（首 token 延迟）| TPOT（每 token 延迟）|
| 批处理效益 | 显著（batch 越大越好）| 适中 |

混合部署时，Prefill 的大计算量会抢占 Decode 的 GPU 时间，导致 TPOT 增大（卡顿感）；Decode 的低利用率又浪费了 GPU 算力。PD 分离让两类工作负载各自优化，互不干扰。

---

**Q10：PD 分离的架构是什么样的？KV Cache 如何传输？**

典型架构：

```
用户请求
   ↓
负载均衡 / 调度器
   ↓          ↓
Prefill 集群    Decode 集群
（计算 KV Cache）→（接收 KV Cache，生成 token）
```

**KV Cache 传输方式**：

1. **RDMA（Remote Direct Memory Access）**：通过 InfiniBand 或 RoCE 网络，将 Prefill 节点 GPU 显存中的 KV Cache 直接传输到 Decode 节点 GPU 显存，绕过 CPU，延迟低（~微秒级）。代表实现：NVLink-C2C、GPUDirect RDMA。

2. **P2P NVLink**：同机多卡场景下，通过 NVLink 直接传输，带宽更高。

3. **CPU 中转**：KV Cache 先从 GPU 拷贝到 CPU，再通过网络传输，延迟较高，通常作为降级方案。

4. **共享存储（如分布式 KV Cache）**：将 KV Cache 写入高速共享存储（如 Redis、专用 KV 存储），Decode 节点读取，适合松耦合场景。

**传输开销估算**：
以 LLaMA-70B 为例，单个请求 1K token 的 KV Cache 约为 2-4 GB，需要高带宽网络（≥100 Gbps）以控制传输延迟在可接受范围内。

---

**Q11：PD 分离对 TTFT 和 TPOT 各有什么影响？**

| 指标 | 混合部署 | PD 分离 |
|------|---------|---------|
| TTFT（首 token 延迟）| 受 Decode 请求竞争影响，波动大 | Prefill 独占资源，更稳定、可预测 |
| TPOT（每 token 延迟）| 受 Prefill 抢占 GPU 时间影响，卡顿 | Decode 独占资源，更稳定 |
| 整体吞吐 | 受两类工作负载相互干扰 | 各自可独立扩展，整体吞吐更高 |
| KV 传输延迟 | 无 | 额外增加（需网络传输）|

**权衡**：PD 分离会引入 KV Cache 传输延迟（加到 TTFT 中），但消除了 Decode 被 Prefill 抢占的问题。对于长 prompt + 长 decode 的场景，整体收益显著。

---

**Q12：Prefill 实例和 Decode 实例如何做资源配比？**

资源配比取决于业务流量特征：

**影响因素**：
- **输入/输出长度比**：prompt 越长，Prefill 计算越重，需要更多 Prefill 实例
- **并发请求数**：高并发时，Decode 实例需要更多资源维持低 TPOT
- **模型规模**：大模型 KV Cache 更大，Decode 访存压力更大

**典型策略**：
1. **静态配比**：根据离线 profiling 固定 Prefill:Decode 比例（如 1:3、1:4）
2. **动态扩缩容**：根据队列积压情况，弹性伸缩 Prefill 或 Decode 实例数量
3. **调度器感知**：调度层实时监控各实例的 GPU 利用率和队列深度，动态路由请求

**实践中**：Decode 实例通常多于 Prefill 实例，因为生成阶段时间更长，且单个 Decode 实例处理的并发请求数受 KV Cache 显存容量限制。

---

**Q13：什么是 Chunked Prefill？它与 PD 分离有何关系？**

**Chunked Prefill（分块预填充）**：将一个长 prompt 的 Prefill 拆分为多个 chunk，每个调度步骤只处理一个 chunk，允许 Decode 请求穿插在 Prefill chunk 之间执行。

**目的**：在混合部署中，降低长 prompt Prefill 对 Decode TPOT 的影响，是 PD 分离的一种"软性替代方案"。

**与 PD 分离的关系**：
- Chunked Prefill 是在**同一实例**上的时分复用，不消除干扰，只是削峰
- PD 分离是**物理隔离**，从根本上消除两类工作负载的干扰
- 两者可以结合：在 Prefill 实例内部用 Chunked Prefill 提升 GPU 利用率，同时与 Decode 实例物理分离

---

**Q14：PD 分离在 MoE 模型上有哪些特殊挑战？**

MoE + PD 分离的叠加带来额外复杂性：

1. **更大的 KV Cache**：MoE 模型通常参数量更大，即使激活参数少，Attention 层的 KV Cache 与 Dense 模型相近甚至更大，传输开销更高。

2. **专家路由的动态性**：Decode 阶段逐 token 生成，每个 token 的专家选择不同，导致 All-to-All 通信模式不规则，难以预测和优化。

3. **Prefill 和 Decode 的专家分布差异**：两类实例可能需要不同的专家并行策略。Prefill 侧 batch 大，可以充分利用专家并行；Decode 侧 batch 小，专家并行效率低，可能更适合复制所有专家到每张卡。

4. **负载均衡更复杂**：Decode 阶段小 batch 导致部分专家闲置，专家并行的通信开销相对更高，需要针对性优化（如 Expert Grouping）。

---

**Q15：生产环境中 PD 分离的调度器需要考虑哪些问题？**

1. **请求亲和性（Affinity）**：同一个请求的 Prefill 和 Decode 阶段需要协调，Prefill 完成后需将 KV Cache 传输到指定 Decode 实例。调度器需要维护这种跨实例的状态追踪。

2. **KV Cache 传输与 Decode 启动的时序**：Decode 实例必须在收到完整 KV Cache 后才能开始生成，调度器需精细控制这两个阶段的衔接。

3. **抢占与重算（Preemption & Recompute）**：当 Decode 实例显存不足时，需要抢占部分请求，将其 KV Cache 换出或重新发回 Prefill 实例计算，调度器需处理这类降级场景。

4. **异构硬件支持**：Prefill 更适合高算力 GPU（如 H100），Decode 更适合高带宽内存 GPU（如 H100 HBM3 或 AMD MI300X），调度器需支持异构资源的调度。

5. **SLO 保障**：在 TTFT 和 TPOT 的 SLO 约束下，动态调整两类实例的资源分配和请求路由策略。

---

## 三、综合与对比

---

**Q16：MoE 模型在 PD 分离架构下，Decode 阶段为什么特别难优化？**

Decode 阶段的本质瓶颈是**访存带宽**（Memory Bandwidth Bound）：
- 每生成一个 token，需要将所有模型权重从显存读一遍（矩阵-向量乘法）
- MoE 模型总参数量大，但每次只激活部分专家，若专家权重分散在不同 GPU，需要 All-to-All 通信

挑战叠加：
1. **小 batch 低效率**：Decode batch size 通常较小（几十到几百），不足以充分利用 GPU 的并行计算单元，算力浪费严重
2. **专家冷启动**：MoE 的专家选择每 token 变化，若使用专家卸载，换入延迟直接影响 TPOT
3. **KV Cache 增长**：随着生成序列变长，KV Cache 显存占用线性增长，进一步压缩可用显存

**优化方向**：
- 投机采样（Speculative Decoding）：用小模型草稿 + 大模型验证，并行生成多个 token
- 连续批处理（Continuous Batching）：动态合并不同长度的请求，提升 batch size
- 量化（KV Cache Quant + Weight Quant）：降低访存量
- 专家预取（Expert Prefetching）：预测下一 token 的专家并提前加载

---

**Q17：请描述一个完整的 MoE + PD 分离的推理请求生命周期。**

```
1. 用户发送请求（prompt: 1000 tokens）
       ↓
2. 调度器接收请求，选择可用的 Prefill 实例
       ↓
3. [Prefill 实例]
   - 对 1000 tokens 做并行 Forward Pass
   - Router 为每个 token 选 Top-K 专家（Expert Parallel + All-to-All）
   - 计算并缓存所有 Attention 层的 KV Cache（~几 GB）
   - 输出第一个 token 的 logits
       ↓
4. 调度器选择目标 Decode 实例
       ↓
5. [KV Cache 传输]
   - 通过 RDMA/NVLink 将 KV Cache 从 Prefill GPU → Decode GPU
   - 传输完成后通知 Decode 实例
       ↓
6. 用户收到第一个 token（TTFT = 步骤3时间 + 步骤5时间）
       ↓
7. [Decode 实例] 循环执行直到 EOS 或 max_len：
   - 输入上一个 token，结合 KV Cache 做 Attention
   - Router 选 Top-K 专家（逐 token，batch 较小）
   - 生成下一个 token 的 logits → 采样
   - 将新 token 的 KV 追加到 KV Cache
   - 输出 token 给用户（流式）
       ↓
8. 生成完毕，释放 Decode 实例上的 KV Cache，资源归还
```

---

**Q18：面试中如何快速梳理 MoE 推理的性能瓶颈？**

可以按照**计算-通信-存储**三个维度拆解：

| 维度 | Prefill 阶段 | Decode 阶段 |
|------|-------------|------------|
| **计算** | 矩阵乘法（GEMM），计算密集，GPU 利用率高 | 矩阵-向量乘（GEMV），算力利用率低 |
| **通信** | All-to-All（专家并行），batch 大时均摊开销小 | All-to-All，batch 小时开销占比高 |
| **存储** | KV Cache 写入，专家权重读取 | KV Cache 读写（随序列增长），专家权重反复读取（带宽瓶颈）|

**快速定位瓶颈的方法**：
1. 用 `nsys` / `ncu` profiling，查看 SM 利用率和显存带宽利用率
2. 计算 Arithmetic Intensity（FLOPs / Bytes），判断是计算瓶颈还是带宽瓶颈
3. 分析 All-to-All 通信占总时间的比例
4. 查看专家负载分布是否均匀

---

> 以上内容整理自大模型推理系统领域的常见面试题，涵盖 MoE 架构原理、专家并行、负载均衡、PD 分离架构、KV Cache 传输、调度策略等核心知识点，适合 LLM 推理方向的系统工程师和算法工程师备考参考。
