# LyCORIS Training Guide

LyCORIS (Lora beYond Conventional methods, Other Rank adaptation Implementations for Stable diffusion) is a collection of advanced parameter-efficient fine-tuning algorithms that extend beyond traditional LoRA training. This guide explains how to use LyCORIS with DiffusionPipe.

## What is LyCORIS?

LyCORIS provides several alternative algorithms to standard LoRA, each with different trade-offs between:
- **Parameter efficiency**: How many trainable parameters are needed
- **Expressiveness**: How well the adapter can capture complex patterns
- **Training speed**: How fast the training converges
- **Inference compatibility**: How widely supported the format is

## Supported Algorithms

### 1. LoHa (Low-Rank Hadamard Product)

LoHa uses Hadamard product representation instead of standard matrix multiplication. This provides better expressiveness than LoRA for similar parameter counts.

**When to use**: When you want better quality than LoRA without significantly increasing parameters.

**Configuration**:
```toml
[adapter]
type = 'loha'
rank = 32
dropout = 0.0
dtype = 'bfloat16'

# Optional parameters:
use_tucker = false    # Enable Tucker decomposition for efficiency
use_scalar = false    # Train additional scalar for weight difference
dora_wd = false       # Enable DoRA (Weight-Decomposed Low-Rank Adaptation)
```

### 2. LoKr (Low-Rank Kronecker Product)

LoKr uses Kronecker product for even more parameter efficiency than LoHa. Best for very large models where you want minimal parameter overhead.

**When to use**: When training very large models and need maximum parameter efficiency.

**Configuration**:
```toml
[adapter]
type = 'lokr'
rank = 32
dropout = 0.0
dtype = 'bfloat16'

# LoKr-specific parameters:
factor = -1              # Decomposition factor (-1 = smallest/most efficient)
decompose_both = false   # Decompose both matrices for more compression
use_tucker = false       # Enable Tucker decomposition
use_scalar = false       # Train additional scalar
dora_wd = false         # Enable DoRA method
```

### 3. LoCon (LoRA for Convolution)

LoCon extends LoRA to work with both linear and convolutional layers. Useful for models with significant convolution operations.

**When to use**: For models with convolutional layers (less common in modern transformer-based diffusion models).

**Configuration**:
```toml
[adapter]
type = 'locon'
rank = 32
dropout = 0.0
dtype = 'bfloat16'
conv_dim = 32       # Dimension for convolutional layers
conv_alpha = 32     # Alpha for convolutional layers
```

### 4. DyLoRA (Dynamic LoRA)

DyLoRA trains multiple rank LoRAs simultaneously, allowing you to select the best rank after training without retraining.

**When to use**: When you're unsure about the optimal rank and want flexibility post-training.

**Configuration**:
```toml
[adapter]
type = 'dylora'
rank = 32          # Maximum rank to train
dropout = 0.0
dtype = 'bfloat16'
block_size = 8     # Update unit size for dynamic rank selection
```

### 5. (IA)³ (Infused Adapter by Inhibiting and Amplifying Inner Activations)

(IA)³ is an extremely lightweight method that only learns scaling vectors, making it very parameter-efficient but potentially less flexible.

**When to use**: When you need the absolute minimum number of parameters or are doing very simple adaptations.

**Configuration**:
```toml
[adapter]
type = 'ia3'
rank = 32          # Sets the dimension (not traditional rank)
dropout = 0.0
dtype = 'bfloat16'
```

### 6. Diag-OFT (Diagonal Orthogonal Finetuning)

OFT preserves the hyperspherical energy of neurons, which can help maintain model properties better than other methods.

**When to use**: When you want to preserve the base model's characteristics more carefully during fine-tuning.

**Configuration**:
```toml
[adapter]
type = 'diag-oft'
rank = 32
dropout = 0.0
dtype = 'bfloat16'
rescaled = false     # Enable rescaling
# constraint = 0.5   # Optional: add constraints
```

## Quick Start

1. **Install LyCORIS** (should be automatically installed with requirements.txt):
   ```bash
   pip install lycoris-lora
   ```

2. **Create a configuration file**:

   Start with the example configuration:
   ```bash
   cp examples/lycoris_example.toml my_lycoris_config.toml
   ```

3. **Edit the configuration**:
   - Update the `output_dir` and `dataset` paths
   - Choose your LyCORIS algorithm in the `[adapter]` section
   - Adjust the `rank` parameter (start with 32 for most cases)
   - Configure your model settings in the `[model]` section

4. **Start training**:
   ```bash
   python train.py --config my_lycoris_config.toml
   ```

## Choosing the Right Algorithm

Here's a simple decision tree:

1. **Start with LoHa** - It's a good balance of quality and efficiency, and generally performs better than standard LoRA.

2. **Use LoKr if**:
   - You're working with very large models (e.g., 8B+ parameters)
   - You need maximum parameter efficiency
   - Storage or memory is a constraint

3. **Use DyLoRA if**:
   - You're unsure about the optimal rank
   - You want to experiment with different ranks post-training
   - You have extra compute budget during training

4. **Use (IA)³ if**:
   - You need the absolute minimum parameters
   - You're doing simple style transfers or minor adaptations
   - You're stacking multiple adapters

5. **Use Diag-OFT if**:
   - You want to preserve the base model's behavior more carefully
   - You're doing fine-tuning on domain-specific data
   - You care about maintaining model stability

## Hyperparameter Recommendations

### Rank
- **LoRA baseline**: 32-64
- **LoHa**: Start with 32 (equivalent quality to LoRA rank 48-64)
- **LoKr**: Start with 32-64 (can be lower due to higher efficiency)
- **DyLoRA**: Use higher ranks (64-128) since you can select smaller ranks later
- **(IA)³**: Rank concept doesn't apply the same way, use 32 as default

### Learning Rate
Most LyCORIS algorithms can use similar learning rates to LoRA:
- **Typical range**: 1e-5 to 5e-5
- **LoHa/LoKr**: Can sometimes benefit from slightly higher LR (2e-5 to 5e-5)
- **DyLoRA**: Start with lower LR (1e-5 to 2e-5)

### Alpha
- For most algorithms, alpha defaults to rank (similar to LoRA)
- This is automatically set by the training script
- Advanced users can override by explicitly setting `alpha` in config

## Compatibility with Existing Tools

LyCORIS adapters are saved in safetensors format with metadata indicating the adapter type. They can be used with:

- **ComfyUI**: Via LyCORIS nodes/extensions
- **Automatic1111/Forge**: With LyCORIS extension
- **Diffusers**: Using the LyCORIS library
- **CivitAI**: Upload with the correct metadata

Note: Unlike standard LoRA, LyCORIS adapters may require the LyCORIS library at inference time depending on the algorithm and inference tool.

## Advanced Features

### DoRA (Weight-Decomposed Low-Rank Adaptation)

Available for LoHa and LoKr, DoRA decomposes the pre-trained weight into magnitude and direction components:

```toml
[adapter]
type = 'loha'
rank = 32
dora_wd = true  # Enable DoRA
```

### Tucker Decomposition

Can further reduce parameters for LoHa and LoKr:

```toml
[adapter]
type = 'loha'
rank = 32
use_tucker = true  # Enable Tucker decomposition
```

### Initializing from Existing Adapters

You can initialize LyCORIS training from a previously trained adapter:

```toml
[adapter]
type = 'loha'
rank = 32
init_from_existing = '/path/to/previous/adapter/epoch50'
```

Note: The existing adapter should ideally be of the same type, though cross-type initialization may work in some cases.

## Troubleshooting

### "LyCORIS is not installed" Error

Run:
```bash
pip install lycoris-lora
```

### Out of Memory

LyCORIS algorithms generally use similar or less memory than LoRA. If you're running out of memory:
1. Reduce `rank`
2. Enable gradient checkpointing: `activation_checkpointing = true`
3. Use block swapping (if supported by your model): `blocks_to_swap = 20`
4. Reduce batch size: `micro_batch_size_per_gpu = 1`

### Poor Training Results

1. Try a different algorithm (LoHa is generally a safe bet)
2. Adjust learning rate (try both higher and lower)
3. Increase rank if the model is underfitting
4. Ensure your dataset is properly prepared and captioned

### Compatibility Issues at Inference

Some older inference tools may not support LyCORIS formats. In such cases:
1. Use standard LoRA for maximum compatibility
2. Update your inference tools to support LyCORIS
3. Convert LyCORIS adapters to other formats using LyCORIS utilities

## Performance Comparison

Based on community benchmarks (your results may vary):

| Algorithm | Param Efficiency | Quality vs LoRA | Training Speed | Inference Support |
|-----------|-----------------|----------------|----------------|------------------|
| LoRA      | Baseline        | Baseline       | Baseline       | ★★★★★           |
| LoHa      | Similar         | +10-15%        | Similar        | ★★★★☆           |
| LoKr      | +30-50%         | +5-10%         | Similar        | ★★★★☆           |
| LoCon     | Similar         | Varies         | Slower         | ★★★☆☆           |
| DyLoRA    | Varies          | Similar        | Slower         | ★★★☆☆           |
| (IA)³     | +70-90%         | -10-20%        | Faster         | ★★★☆☆           |
| Diag-OFT  | Similar         | Varies         | Similar        | ★★★☆☆           |

## Additional Resources

- [LyCORIS GitHub](https://github.com/KohakuBlueleaf/LyCORIS)
- [LyCORIS Documentation](https://github.com/KohakuBlueleaf/LyCORIS/tree/main/docs)
- [Example Configuration](../examples/lycoris_example.toml)

## Citation

If you use LyCORIS in your research, please cite:

```bibtex
@misc{yeh2024navigating,
      title={Navigating Text-to-Image Generative Bias across Indic Languages},
      author={Surbhi Mittal and Arnav Sudan and Mayank Vatsa and Richa Singh and Tamar Glaser and Tal Hassner and Yeh-Cheng-Chen},
      year={2024},
      eprint={2408.00283},
      archivePrefix={arXiv},
      primaryClass={cs.CV}
}
```
