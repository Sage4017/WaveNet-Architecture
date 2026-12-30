# WaveNet-Architecture

A PyTorch/from-scratch implementation of a **WaveNet-inspired dilated causal convolutional architecture** applied to character-level language modeling, inspired by Andrej Karpathy's *makemore* series and DeepMind's WaveNet paper.

---

## Overview

Instead of squashing all context tokens into a single hidden layer at once (as in a standard MLP), this project builds a **hierarchical tree-like network** that progressively fuses neighboring character embeddings through multiple dilated/grouped layers. This allows the model to capture longer-range character dependencies efficiently.

## Key Concepts Covered

- **Hierarchical Context Fusion** — Grouping consecutive tokens (`FlattenConsecutive`) to build a WaveNet-style receptive field.
- **Custom PyTorch-like Modules** — Implementing modular layers (`Linear`, `BatchNorm1d`, `Tanh`, `Embedding`, `FlattenConsecutive`, `Sequential`) from scratch.
- **Batch Normalization Diagnostics** — Handling 3D tensors cleanly in `BatchNorm1d` and tracking running mean/variance.
- **Training & Sampling** — Training on character sequences with cross-entropy loss and generating new text samples autoregressively.

## Project Structure

```text
WaveNet-Architecture/
└── MakeMore_Wavenet_Architecture.ipynb   # Full implementation, training loop, and sampling
```

## Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/Sage4017/WaveNet-Architecture.git
   cd WaveNet-Architecture
   ```

2. **Install dependencies**
   ```bash
   pip install torch matplotlib jupyter
   ```

3. **Run the notebook**
   ```bash
   jupyter notebook MakeMore_Wavenet_Architecture.ipynb
   ```
