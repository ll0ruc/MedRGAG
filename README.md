<h1 align="center">From Retrieval to Generation:<br>Unifying External and Parametric Knowledge for Medical Question Answering</h1>

<p align="center">
  <a href="https://www2026.thewebconf.org/"><img src="https://img.shields.io/badge/WWW_2026-Best_Paper-red"></a>
  <a href="https://arxiv.org/abs/2510.18297"><img src="https://img.shields.io/badge/arXiv-2510.18297-b31b1b"></a>
  <a href="https://dl.acm.org/doi/10.1145/3774904.3792691"><img src="https://img.shields.io/badge/ACM-DL-blue"></a>
</p>

> 🏆 **Best Paper Award — the sole Best Long Paper — at [The Web Conference 2026 (WWW 2026)](https://www2026.thewebconf.org/).**
>
> 📄 [Paper (ACM DL)](https://dl.acm.org/doi/10.1145/3774904.3792691) &nbsp;·&nbsp; [arXiv](https://arxiv.org/abs/2510.18297) &nbsp;·&nbsp; 📰 Featured story: [《大模型该信「查到的」还是「记得的」？》](https://mp.weixin.qq.com/s/_svgXJNpQNwAKZ3wtpa-_A)

## 🔭 Overview
**MedRGAG** is a unified retrieval–generation augmented framework that seamlessly integrates **external** (retrieved) and **parametric** (generated) knowledge for medical question answering.

Instead of asking *"should we trust retrieval or generation?"*, MedRGAG asks a more fundamental question: **"what knowledge is actually needed to answer this question?"** It reorganizes retrieval, generation, and selection into a *knowledge-need-driven* pipeline — **retrieve → complete → answer**.

MedRGAG comprises two key modules:
- **KGCC (Knowledge-Guided Context Completion):** identifies the knowledge gaps left by retrieval and directs the generator to produce background documents that fill exactly those gaps.
- **KADS (Knowledge-Aware Document Selection):** adaptively selects an optimal combination of retrieved and generated documents to form concise yet comprehensive evidence for the reader.


## ✨ Highlights
- **Training-free & plug-and-play** — no medical LLM fine-tuning required.
- **Consistent gains** across **5 benchmarks** (MedQA-US, MedMCQA, MMLU-Med, PubMedQA, BioASQ-Y/N) and **3 readers** (Qwen2.5-7B, LLaMA-3.1-8B, Ministral-8B).
- On average, MedRGAG outperforms:
  - the retrieval-based **MedRAG** by **~12.5%**,
  - the generation-based **MedGENIE** by **~4.5%**,
  - direct answering (no external knowledge) by **~15.3%**.
- **Less is more:** KADS's 5 selected documents match or beat stuffing all 10 candidates into the reader.

## ⚙️ Installation
> Note: the code runs under **Linux**. Other OSes are untested.

```bash
git clone https://github.com/ll0ruc/MedRGAG.git
cd MedRGAG

conda create -n medrgag python=3.10
conda activate medrgag

pip install torch==2.6.0
pip install faiss-gpu==1.7.2
pip install deepspeed==0.17.4
pip install transformers==4.53.2
pip install sentence-transformers==5.0.0
pip install datasets==3.6.0
pip install vllm==0.8.5
pip install openai==1.86.0
```

## 💽 Evaluate
```bash
python main.py --reader_name qwen2.5 --data_name medqa
```
- `--reader_name`: the reader LLM.
- `--data_name`: the dataset name.

Results are written to the `outputs/` folder.

## 📜 Citation
If this code or dataset contributes to your research, please cite our paper and give the repo a ⭐️:

```bibtex
@inproceedings{li2026medrgag,
  title     = {From Retrieval to Generation: Unifying External and Parametric Knowledge for Medical Question Answering},
  author    = {Li, Lei and Zhou, Xiao and Zhang, Yingying and Wu, Xian},
  booktitle = {Proceedings of the ACM Web Conference 2026 (WWW '26)},
  year      = {2026},
  publisher = {Association for Computing Machinery},
  pages     = {2419--2430},
  doi       = {10.1145/3774904.3792691},
  url       = {https://dl.acm.org/doi/10.1145/3774904.3792691},
}
```

## 🤝 Acknowledgments
This work is a collaboration between the **Gaoling School of Artificial Intelligence, Renmin University of China** and **Tencent Jarvis Lab**.
