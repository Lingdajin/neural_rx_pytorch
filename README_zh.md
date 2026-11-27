# PyTorch 版 2x2 MIMO PDSCH 神经接收机

新训练默认使用 `rb_bilstm_v1`。时间 BiLSTM 沿每个子载波的 OFDM 符号传播导频信息，
频率 BiLSTM 将每个 RB 的 12 个子载波作为一步。接收机联合读取双天线 RX、双层已知
DM-RS 和调度信息，逐 RE 输出均衡符号、bit logits 和有效信道。调制阶数和目标码率
参与条件编码，实际 RB 数决定频率序列长度。已有 `joint_dmrs_cgnn_v1` 检查点仍可
通过相同的验证和推理入口加载。[结构对照、运行命令与实测范围](LSTM/RB双轴BiLSTM实现与训练验证.md)

## 1. 安装

建议使用 Python 3.10，并安装与本机 CUDA 对应的 PyTorch：

```bash
cd neural_rx_pytorch
python -m venv .venv
pip install -r requirements.txt
```

## 2. MATLAB 数据

使用 `matlab/writeNeuralRxH5.m` 写 HDF5 文件。大数据集可拆成多个 `.h5`
分片，训练时传入目录即可流式读取，不会一次载入全部数据。

必需的训练数据如下：

| 字段 | MATLAB 逻辑形状 | 说明 |
| --- | --- | --- |
| `rx_grid` | `[N,S,K,2,2]` | 两根接收天线的频域网格，末维为实部/虚部 |
| `dmrs_grid` | `[N,S,K,2,2]` | 每层已知发送 DM-RS，末维实部/虚部，其他 RE 为零 |
| `dmrs_mask` | `[N,S,K,2]` | 每层 DM-RS 位置 |
| `data_mask` | `[N,S,K,2]` | PDSCH 数据 RE 为 1，导频/PTRS/补零为 0 |
| `tx_symbols` | `[N,S,K,2,2]` | 层映射后的发送 QAM 符号 |
| `coded_bits` | `[N,S,K,2,Qmax]` | 速率匹配和加扰后的 mapper 输入 bit |
| `traditional_eq` | `[N,S,K,2,2]` | 可选，MATLAB 传统接收机均衡符号 |
| `channel_est` | `[N,S,K,2,2,2]` | 可选教师/诊断信道；不是模型输入 |

每个样本还需提供 `mcs_index`、`qm`、`code_rate`、`num_rbs` 和
`noise_var`；建议额外提供 `snr_db`。完整定义与 bit 顺序要求见
[DATA_FORMAT.md](DATA_FORMAT.md)；样本数量与分布规划见
[DATA_COLLECTION_GUIDE_zh.md](DATA_COLLECTION_GUIDE_zh.md)。
特别注意：`coded_bits` 不是传输块原始 bit，
必须与对应 `tx_symbols` 的 QAM mapper 输入逐 RE 对齐。

## 3. 训练与续训

训练前建议先审计全部数据：

```bash
python inspect_dataset.py --data dataset_h5 --output dataset_report.json
```

只有报告状态为 `PASS` 或已确认 `WARN` 原因后再开始训练。

```bash
python train.py --data data --output-dir runs/rb_lstm_2x2 --device cuda
```

训练脚本按 `(MCS,Qm,RB)` 分层生成固定的 80%/10%/10% 训练、验证和测试集。如果
`snr_db` 是有足够重复样本的离散扫描值，还会自动按 SNR 分层，确保每个 SNR
均进入三个子集；连续随机 SNR 则自动退回 `(MCS,Qm,RB)` 分层。划分文件带版本
与数据集指纹，并检查全集覆盖、重复和交集；旧辅助模型的划分需重新生成。
比例和网络参数可修改 `config/default_2x2.json`。主要输出为：

- `best.pt`：验证 loss 最优检查点；
- `last.pt`：最近一轮完整训练状态；
- `loss.png` 和 `history.csv`：训练曲线与所有指标；
- `splits.npz`：固定数据划分及数据集指纹；
- `split_report.json`：每个 MCS/Qm/RB/SNR 场景在三子集中的样本数；
- `config.json`：本次训练配置副本。

续训命令：

```bash
python train.py --data data --output-dir runs/rb_lstm_2x2 \
  --config runs/rb_lstm_2x2/config.json \
  --resume runs/rb_lstm_2x2/last.pt --device cuda
```

## 4. 验证和测试

```bash
python validate.py --data data \
  --checkpoint runs/rb_lstm_2x2/best.pt \
  --splits runs/rb_lstm_2x2/splits.npz \
  --config runs/rb_lstm_2x2/config.json \
  --split validation --output-dir results/validation
```

将 `--split validation` 改成 `--split test` 可运行最终测试集。输出包含 coded
BER、有效 bit 数/错误数、零误码时的 95% 上界、两种 EVM，以及按
MCS/Qm/RB/SNR 的 CSV 明细。

这里的 BER 是 LDPC 前的 coded BER。正式性能结论应将网络输出 LLR 接回已有
MATLAB PDSCH 解扰、速率恢复、LDPC 和 CRC 流程，绘制各 MCS/RB/SNR 下的 BLER。

## 5. 导出 EVM/星座数据

```bash
python export_constellation.py --data data \
  --checkpoint runs/rb_lstm_2x2/best.pt \
  --splits runs/rb_lstm_2x2/splits.npz \
  --config runs/rb_lstm_2x2/config.json \
  --split test --output results/constellation.mat
```

输出 `.mat` 和 `.npz`，包含 `reference`、`neural`、`traditional` 三组复数星座
点以及两种 EVM。数据中存在 `traditional_eq` 时优先使用真实 MATLAB 传统
均衡结果；否则仅在可选 `channel_est` 存在时计算诊断 LMMSE 基线。该基线不会
进入联合模型前向路径。

## 6. MATLAB 调用

运行 `matlab/exampleCallNeuralRx.m`。示例将 MATLAB 的接收频域网格、已知 DM-RS 和
调度信息写入临时 HDF5，调用 `infer.py`，再读取：

- `equalized_symbols`：神经接收机均衡星座；
- `refined_channel`：网络内部推断的有效信道；
- `bit_llr_positive_one`：软 bit，正值表示 bit 1；
- `data_mask`：有效数据 RE 掩码。

文件桥接便于验证接口，不适合逐 slot 实时运行。完成数值对齐后，应改为常驻
Python 服务或另行导出部署模型，以免重复启动 Python 进程。
