# Federated-Learning-MNIST-
A Federated Learning project using Flower and PyTorch to explore distributed model training on MNIST. Implements FedAvg, FedProx, FedPer, and Differentially Private Federated Learning (DP-FedAvg), comparing model performance under IID and Non-IID data distributions, with accuracy, loss, and privacy-budget visualizations.
Federated Learning on MNIST: FedAvg, FedProx, FedPer & DP-FedAvg
A hands-on Federated Learning project using Flower, PyTorch, Opacus, and the MNIST handwritten-digit dataset. The notebook compares IID and Non-IID data distributions, proximal optimization, personalized federated learning, and sample-level Differential Privacy.
Experiments
- FedAvg (IID): clients receive randomly distributed training examples.
- FedAvg (Non-IID): clients receive label-skewed data partitions.
- FedProx: adds a proximal regularization term to local training to help address client heterogeneity.
- FedPer: shares a feature extractor while retaining client-specific classifier layers.
- DP-FedAvg: applies sample-level DP-SGD locally using Opacus, including per-example gradient clipping and Gaussian noise.
Recorded results
The following values are from the completed three-round runs in the notebook.
Experiment	Final accuracy	Final loss	Evaluation protocol
FedAvg IID	91.17%	0.3164	Common global MNIST test set
FedAvg Non-IID	72.42%	0.8690	Common global MNIST test set
FedProx, μ=0.01	71.13%	0.8793	Common global MNIST test set
FedProx, μ=0.001	73.67%	0.8290	Common global MNIST test set
DP-FedAvg Non-IID	67.38%	1.2154	Common global MNIST test set
FedPer	94.90%	0.1882	Per-client held-out local test sets
Important comparison caveat: FedPer was evaluated on each client's own held-out local test subset. The other listed experiments were evaluated on a common global MNIST test set. Therefore, FedPer's accuracy and loss are not directly comparable to the global-test results.
Differential Privacy result
The recorded DP-FedAvg run achieved:
- Final global test accuracy: 67.38%
- Final maximum client-reported privacy budget: ε = 0.9432
- Delta: δ = 10⁻⁵
- Noise multiplier: 1.0
- Maximum per-example gradient norm: 1.0
- Communication rounds: 3
This is sample-level DP-SGD, not client-level differential privacy. The reported epsilon is valid only under the accountant's assumptions and the implemented sampling/accounting configuration. The experiment used Opacus with secure RNG disabled for faster experimentation; it is not a production privacy deployment. Do not describe the model as completely private.
Visual analysis

The notebook includes:
1. Accuracy across communication rounds.
2. Evaluation loss across communication rounds.
3. DP-FedAvg maximum epsilon across communication rounds.
The charts use the logged values recorded from the completed runs. If you rerun experiments and metrics change, update the recorded arrays before sharing the notebook.

Dataset and model
- Dataset: MNIST (60,000 training images; 10,000 test images)
- Image size: 28 × 28 grayscale
- Number of simulated clients: 3
- Model: Flatten → Linear(784, 128) → ReLU → Linear(128, 10)
- Communication rounds: 3
- Frameworks: PyTorch, Flower, Opacus
The three clients are simulated in one runtime. This is not a deployment across three physically separate devices.

Limitations and responsible interpretation
- Three clients and three rounds are a small educational experiment, not a benchmark.
- Non-IID partitions use a label-skewed shard split.
- FedPer's personalized evaluation protocol differs from the common global test set used by FedAvg, FedProx, and DP-FedAvg.
- Differential Privacy protects individual training examples under a formal privacy definition; it does not automatically protect every aspect of a federated system.
- Secure RNG was disabled in the recorded DP experiment. A production-oriented run requires a carefully reviewed secure configuration and a fresh privacy/utility evaluation.
- Flower's run_simulation API emitted a deprecation warning in this environment. The notebook remains useful for reproducing the recorded educational experiment, but future Flower versions may require migration to the flwr run CLI workflow.

Technologies
Python · PyTorch · Flower · Opacus · NumPy · Matplotlib · MNIST

Learning outcomes
- Understand IID vs Non-IID client data distributions.
- Implement FedAvg and FedProx.
- Explore personalized federated learning with FedPer.
- Apply sample-level DP-SGD with Opacus.
- Interpret model utility and privacy-budget trade-offs.
