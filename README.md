# 1. Title: Adaptive Outlier Allocation Protection for Three-Tier Weight Quantization in Large Language Models

## This is a submitted paper to the PeerJ Computer Science journal for peer review.


# 2. Description:
AdaOWQ is an adaptive, three-tier mixed-precision post-training quantization (PTQ) framework for Large Language Models. Building upon OWQ, AdaOWQ incorporates energy activation with Hessian sensitivity to dynamically allocate outlier protection budgets across layers, capturing secondary critical channels with an efficient FP16/INT8/INT3-4 precision hierarchy.


# 3. Dataset Information: (Custom medical datasets)
* /your file location/utils/custom_data.json.gz (This dataset is from Unisound AI Technology Co., Ltd., Beijing, China, for end-device inference and to protect private user data information)

* We also follow GPTQ, AWQ, OWQ papers under a standardized setting of 128 samples with a sequence length of 2048, which is quantization calibration dataset. We did not use any other dataset preprocessing.

* In the utils/datautils.py for dataset details.


# 4. Code Information:

AdaOWQ:
|-- README.md
|-- requirements.txt
|-- adaowq_utils.py
|-- main.py
|-- main-qwen.py  (this part have special for Qwen2.5-14B, Qwen2.5-7B)
|-- model_config.json
|-- model-config-qwen.json (this part have special for Qwen2.5-14B, Qwen2.5-7B)
|-- zeroshot.py
|-- lm_eval.py
|-- logs (In here show our quantization methods result for example.)
├── adaowq
│   |-- kernel
│   |-- utils 
|         |-- custom_data.json.gz
|         |-- datautils.py
|         |-- misc.py
|         |-- modelutils.py
|   |-- quant.py
|   |--recon_soark_ena.py
|
├── lm_eval (this is basic lm_eval files)

<img width="668" height="270" alt="image" src="https://github.com/user-attachments/assets/2bd0d950-0b9d-43ea-b411-71a049908fb0" />



# 5. Usage Instructions

### (1) Environment setup
* conda create -n myllm python=3.10 -y
* conda activate myllm
* torch vision: tested on v2.13.0+cu130


### (2) Install all the dependencies
pip install -r requirements.txt


### (3) Install CUDA kernel (3/4bit_W x FP16_A)
* cd owq/kernel
* python setup_cuda.py install
* In our paper's limitations, we clarify that although AdaOWQ reduces memory footprint by physically packing Tier-2 columns into 8-bit integers, executing mixed-precision matrix multiplications (FP16, INT8, and INT3/INT4) in a single layer still requires specialized CUDA/NPU runtime kernels to achieve linear wall-clock latency speedups on real-world edge hardware. This is left for future work.

## For quantization (Usage Instructions)
1. CUDA_VISIBLE_DEVICES=4 python main.py  /home/xujie-intern/.cache/huggingface/hub/llama-2-13b-hf/snapshots/v1/  c4 --wbits 3 --target_bit 3.01  --expansion_factor 1.5  --tier1_ratio 0.3  --tier2_bits 8  --act-order  --true-sequential --seed 10000  --fake  --save  /data-model/infer-r1/xujie/my_code/AdaOWQ/log/llama2-13-3.01-v10.pth 2>&1 | tee /data-model/infer-r1/xujie/my_code/owq/log/213b-3.01-v10.log


## For evaluation on zero-shot (Usage Instructions)
2. CUDA_VISIBLE_DEVICES=5   python zeroshot.py   --model hf-causal-owq   --model_args pretrained=/home/xujie-intern/.cache/huggingface/hub/llama2-13b-hf/snapshots/v1,load=/data-model/infer-r1/xujie/my_code/AdaOWQ/log/llama2-13-3.01-v10_fake.pth   --batch_size 4   --tasks  winogrande   --no_cache   --num_fewshot 0


# 6. Requirements:
We used Python libraries, and for that version, we have uploaded a requirements file for checking.


# 7. Methodology:
Not applicable; we depend on the baseline OWQ [1] paper and do not use any data processing or modeling.


# 8. Reference (this also reference in paper)
[1] OWQ papers: https://github.com/xvyaward/owq/blob/main/README.md
[2] C4 dataset: 
Raffel, C.; Shazeer, N.; Roberts, A.; Lee, K.; Narang, S.; Matena, M.; Zhou, Y.; Li, W.; Liu, P.J. Exploring the limits of transfer learning with a unified text-to-text transformer. Journal of Machine Learning Research 2020, 21, 1–67. 
[3] Arc_challenge * Arc_easy dataset:
Clark, P.; Cowhey, I.; Etzioni, O.; Khot, T.; Sabharwal, A.; Schoenick, C.; Tafjord, O. Think you have solved question answering? Try ARC, the AI2 reasoning challenge. arXiv 2018, arXiv:1803.05457.
[4] PIQA dataset:
Bisk, Y.; Zellers, R.; Gao, J.; Choi, Y.; et al. PIQA: Reasoning about physical commonsense in natural language. In Proceedings of the AAAI Conference on Artificial Intelligence, New York, NY, USA, 7–12 February 2020; Volume 34, pp. 7432–7439.
[5] HellaSwag dataset:
Zellers, R.; Holtzman, A.; Bisk, Y.; Farhadi, A.; Choi, Y. HellaSwag: Can a machine really finish your sentence? In Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics, Florence, Italy, 28 July–2 August 2019; pp. 4791–4800. 
[6] WinoGrande dataset:
Sakaguchi, K.; Le Bras, R.; Bhagavatula, C.; Choi, Y. WinoGrande: An adversarial winograd schema challenge at scale. Communications of the ACM 2021, 64, 99–106
[7] BoolQ dataset:
Clark, C.; Lee, K.; Chang, M.W.; Kwiatkowski, T.; Collins, M.; Toutanova, K. BoolQ: Exploring the surprising difficulty of natural yes/no questions. In Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics:Human Language Technologies, Volume 1 (Long and Short Papers), Minneapolis, MN, USA, 2–7 June 2019; pp. 2924–2936. 


## 9. Citation
If you use this code or method in your research, please cite our manuscript:
[AdaOWQ], Under Review at PeerJ Computer Science, 2026.


## 10. License
MIT License

Copyright (c) 2026 Jie Xu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
