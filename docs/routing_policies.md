# Routing Policies and Optimization Profiles

## Built-in Policies

| Policy | Key | Behavior |
|---|---|---|
| Fixed | `fixed` | Routes to a configured target model (baseline). |
| Round Robin | `round_robin` | Deterministic cyclic rotation across eligible candidates. |
| Task-Based | `task_based` | Picks the model with highest historical or prior quality for the classified task. |
| Complexity-Based | `complexity_based` | Maps `simple` -> lightweight model, `moderate` -> mid-tier, `complex` -> strongest model. |
| Latency-Aware | `latency_aware` | Picks the model with lowest measured (or declared) latency. |
| Resource-Aware | `resource_aware` | Picks the candidate with lowest RAM/VRAM footprint. |
| Quality-Aware | `quality_aware` | Maximizes expected quality for the task. |
| Hybrid | `hybrid` | Multi-objective normalized weighted score combining quality, latency, and memory, modulated by complexity under `balanced`. |
| Learned (Experimental) | `learned` | Scikit-learn success classifier + latency regressor trained on disjoint profiling runs. |

## Optimization Profiles

- `quality_first`: weights `(Q=0.75, L=0.15, M=0.10)`
- `speed_first`: weights `(Q=0.20, L=0.70, M=0.10)`
- `balanced`: weights `(Q=0.50, L=0.35, M=0.15)` with complexity-adaptive shifts (`simple` favors speed; `complex` favors quality)
- `low_memory`: weights `(Q=0.25, L=0.25, M=0.50)`
- `custom`: user-configured `quality_weight`, `latency_weight`, `memory_weight`
