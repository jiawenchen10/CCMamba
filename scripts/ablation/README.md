# Ablation Experiments

这个目录保存结构、组件、路由、lifting、归一化和门控机制消融。

| 脚本 | 消融内容 |
|---|---|
| `04_ordering_ablation_simplicial.sh` | simplex ordering |
| `05_cross_rank_aggregation_ablation.sh` | 跨 rank 聚合 |
| `13_table1_factorial_ablation.sh` | Table 1 factorial components |
| `14_table2_route_neighborhood_ablation.sh` | route/neighborhood |
| `15_cell_ccmamba_component_ablation.sh` | cellular CCMamba components |
| `16_all_domain_ccmamba_component_ablation.sh` | 多拓扑域 components |
| `18_phi2_combiner_ablation.sh` | sum/mean/max/attention combiner |
| `19_ccmamba_k_improv_ablation.sh` | CCMamba-K improvement variants |
| `19_ccmamba_k_improvement_ablation.sh` | CCMamba-K improvement grid |
| `19_ccmamba_k_lifting_ablation.sh` | lifting variants |
| `30_aggregate_normalization_layernorm_ablation.sh` | aggregate normalization 与 LayerNorm |
| `32_gate_expressivity_ablation.sh` | Uniform/Structural/Dynamic/Full gates |
| `33_graph_main_table_gate_ablation.sh` | graph 主表 gate ablation |
| `summarize_19_results.py` | 汇总实验 19 |
| `summarize_32_gate_results.py` | 汇总实验 32/33 |

消融实验必须固定非消融变量、数据划分和训练预算，并使用 validation 指标进行模型选择。
