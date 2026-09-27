# Parameter Experiments

这个目录只保存参数敏感性和参数扫描脚本。

| 脚本 | 扫描变量 |
|---|---|
| `20_ccmamba_k_input_dim_ablation.sh` | 输入/隐藏特征维度 |
| `22_graph_ccmamba_k_state_dim_ablation.sh` | `d_state` |
| `23_graph_ccmamba_k_kernel_dim_ablation.sh` | `kernel_dim` |
| `24_graph2cell_ccmamba_k_max_cell_length_ablation.sh` | graph-to-cell `max_cell_length` |
| `25_graph_ccmamba_k_parameter_ablation_all.sh` | 顺序运行 22、23、24 |
| `31_kernel_feature_map_ablation.sh` | kernel feature map 与 feature dimension |

所有正式结果应使用预先固定的数据划分，只根据 validation 指标选择参数，禁止根据 test 结果选择最优参数。
