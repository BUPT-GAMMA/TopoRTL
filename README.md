# Topology Matters in RTL Circuit Representation Learning

> **Abstract**  
> Representation learning for register transfer level (RTL) circuits is fundamental to enabling accurate performance, power, and area (PPA) prediction, efficient circuit generation, and retrieval in automated chip design. Unlike general programming languages, RTL is inherently a structured dataflow graph where semantics are intrinsically bound to the topology from a hardware view. However, existing language-model-based approaches ignore the nature of RTL circuits and fail to capture topology-sensitive properties, leading to incomplete representation and limited performance for diverse downstream tasks.
>
> To address this, we introduce **TopoRTL**, a novel framework that explicitly learns topological differences across RTL circuits and preserves the behavior information. First, we decompose RTL designs into register cones and construct dual modalities initialized with behavior-aware tokenizers. Second, we design three topology-aware positional encodings and leverage attention mechanisms to enable the model to distinguish topological variations among register cones and RTL designs. Finally, we introduce a topology-guided cross-modal alignment strategy, employing contrastive learning over interleaved modality pairs under topological constraints to enforce semantic consistency and achieve superior modality alignment. Experiments demonstrate that explicit topological modeling is critical to improving RTL representation quality, and TopoRTL significantly outperforms existing methods across multiple downstream tasks.

![Framework Architecture](./framework.png)

---

## Environment Setup

To set up the environment, we recommend using Conda.

```bash
conda create --name toportl --file requirements.txt
conda activate toportl
```

Hardware Environment: Intel(R) Xeon(R) Platinum 8383C CPU; NVIDIA GeForce RTX 3090 GPU.

## Dataset Preparation

Due to the large size of the dataset, we host the pre-processed data on Hugging Face. To use the ready-to-go data:

1.  **Download** the dataset from Hugging Face: [TopoRTL_Dataset](https://huggingface.co/datasets/ZhengDu/TopoRTL_Dataset)
2.  **Rename** the downloaded folder to `data`.
3.  **Place** the `data` folder in the root directory of this repository.

> **Note:** By downloading this dataset, you can skip the **Data Collection** and **Data Preprocessing** sections below and jump directly to **Pre-training**.

---

## Repository Structure

```text
.
©À©¤©¤ config/              # Tokenizer parameter configurations
©À©¤©¤ data/                # Dataset storage (Download from Hugging Face)
©¦   ©À©¤©¤ labels/          # Ground truth labels for tasks
©¦   ©À©¤©¤ processed/       # Intermediate processed data
©¦   ©À©¤©¤ query/           # Data for retrieval tasks
©¦   ©¸©¤©¤ split/           # Train/Test/Validation splits
©À©¤©¤ log/                 # Training logs
©À©¤©¤ models/              # Core model architecture definitions
©À©¤©¤ process_data/        # Data processing pipelines
©¦   ©À©¤©¤ process_graph/   # Tools for handling graph data (CDFG)
©¦   ©À©¤©¤ process_summary/ # Tools for handling text data (LLM summaries)
©¦   ©¸©¤©¤ pyverilog/       # PyVerilog tool for RTL-to-Graph parsing
©À©¤©¤ task/                # Scripts for downstream tasks (PPA, Retrieval)
©À©¤©¤ tokenizer/           # Circuit initialization and tokenizer settings
©À©¤©¤ utils/               # Utility helper functions
©À©¤©¤ get_emb_design.py    # Inference script to generate circuit embeddings
©À©¤©¤ main.py              # Main entry point for Pre-training
©À©¤©¤ requirements.txt     # Python dependencies
©¸©¤©¤ total_design_list_valid.json  # List of valid circuits used
```

---

## Data Collection

The RTL circuits used in this work are collected from open-source projects. You can access the raw data from the following sources:

| Benchmark | Source URL |
| :--- | :--- |
| **ITC99** | [https://iwls.org/iwls2005/benchmarks.html](https://iwls.org/iwls2005/benchmarks.html) |
| **OpenCores** | [https://opencores.org/](https://opencores.org/) |
| **VexRiscv** | [https://github.com/SpinalHDL/VexRiscv](https://github.com/SpinalHDL/VexRiscv) |
| **DeepCircuitX** | [https://zeju.gitbook.io/lcm-team](https://zeju.gitbook.io/lcm-team) |

---

## Data Preprocessing

If you choose to process the data from scratch, follow the pipeline below.

### 1. Register Cone Decomposition
Decompose the circuit based on registers to form register cones and extract the corresponding Verilog code for sub-circuits.
```bash
cd process_data
python extra_graph.py
```

### 2. Data Augmentation
Use Yosys to generate functionally equivalent but topologically distinct circuits as positive samples for training the behavior-aware tokenizer.
```bash
python generate_pos.py
```

### 3. Graph Construction (CDFG)
Convert sub-circuits into Control Data Flow Graphs (CDFG) using [Pyverilog](https://github.com/PyHDI/Pyverilog).
```bash
cd process_graph
python vlg_design2graph.py
```

### 4. Text Summary Generation
Invoke LLM APIs to generate functional descriptions (summaries) for the sub-circuits.
```bash
cd ../process_summary
python get_summary.py
```

### 5. Modality Alignment
Process and merge the CDFG graph data and text summary data.
```bash
cd ..
python get_dataset_each.py
```

### 6. Tokenization
Encode the CDFG graphs and functional summaries into vectors using the behavior-aware tokenizer.
```bash
cd ../tokenizer
python get_emb_graph_each.py
python get_emb_summary.py
```

### 7. Final Dataset Assembly
Combine multimodal data for pre-training and downstream tasks.
```bash
cd ../process_data
python generate_reg_graph.py
python combine_data.py
cd ..
```

---

## Pre-training

To start pre-training the TopoRTL model:

```bash
python main.py
```

Once training is complete, load the pre-trained model to generate embeddings for each circuit design:

```bash
python get_emb_design.py --pretrain_dir ./save/{your_model_timestamp}
```
*Replace `{your_model_timestamp}` with the specific directory name generated in the `save` folder.*

---

## Downstream Tasks

We evaluate TopoRTL on PPA Prediction and Circuit Retrieval.

### 1. PPA Prediction
This task involves five regression sub-tasks: **Area, Power, Slack, WNS, and TNS**.
The script loads circuit representations from each epoch, selects the best epoch based on the validation set, and performs prediction.

```bash
cd task
python ppa_mlp.py --embed_save_dir {your_embedding_save_path}
```

### 2. Circuit Retrieval
Similar to PPA prediction, this script evaluates the model's ability to retrieve functionally similar circuits. It selects the optimal pre-training epoch using the validation set.

```bash
cd task
python query_classify.py --embed_save_dir {your_embedding_save_path}
```

---

## Citation

If you find TopoRTL useful in your research or applications, please cite our paper:

```bibtex
@inproceedings{
    zhao2026topology,
    title={Topology Matters in {RTL} Circuit Representation Learning},
    author={Mingyu Zhao and Xun He and Jiawei Liu and Jianwang Zhai and Chuan Shi},
    booktitle={The Fourteenth International Conference on Learning Representations},
    year={2026},
    url={https://openreview.net/forum?id=bn6bD7TowO}
}
```