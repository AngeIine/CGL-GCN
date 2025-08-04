# CGL-GCN: Causal Graph Learning-based Graph Convolutional Network

We take a new perspective on action sequences and score predictions in sports events as time series problems with action sequences, and proposes a Causal Graph Learning-based Graph Convolutional Network (CGL-GCN) for 2v2, and propose a 2v2 action and score prediction benchmark (BAD-BVOL Benchmark): https://anonymous.4open.science/status/BAD-BVOL-623D

### The model consists of three core modules:
1. **Cause Graph Learning Module**：Automatically construct and optimise causal graph structures through differentiable learning, and learn to model causal relationships between features within individual actions.
2. **Graph Construction Module**：Represent players' action sequences as graph structures and use graph structures to construct spatio-temporal dependencies between action sequences.
3. **Joint Prediction Module**：Simultaneous prediction of action type and score prediction.

### Environment Configuration

```bash
git clone https://github.com/yourusername/CGL-GCN.git
cd CGL-GCN
pip install -r requirements.txt
