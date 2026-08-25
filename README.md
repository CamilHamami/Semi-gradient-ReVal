# Semi-gradient-ReVal
Implemented a target-network-style semi-gradient variant of ReVal (Bellman residual off-policy RLVR for LLMs), using a separate frozen LoRA adapter for the terminal value estimate; stabilized the training residual but did not improve final accuracy over the baseline on GSM8K and MATH500, at added computational cost.
