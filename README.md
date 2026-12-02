# unnormalized / [Tao S Chen](https://www.linkedin.com/in/taoseanchen/) 

## Open-source Contributions:

**[ml-explore/mlx#5012](https://github.com/ml-explore/mlx/pull/5012): Fix float16 SDPA gradients for small cotangents** · merged Dec 2026
- Diagnosed why float16 LoRA training on MLX diverged (loss 2.97 → 5.74 by step 11): attention gradients lost precision when the output gradient was small, which it always is in training
- Moved the backward pass's dS to fp32 for float16 only, cutting dq error up to ~40× (1.09e-1 → 2.83e-3 at dO scale 1e-4); training now tracks an fp32 reference
- Added a regression test, and benchmarked the cost across M1 Max, M3 Ultra, and M5 Ultra: +3–7% float16 step time without NAX (+14–15% with NAX on M5 Ultra), bfloat16 unchanged
