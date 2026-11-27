#!/bin/bash
set -euo pipefail
cd ~/kazvlm
export HF_HOME=~/kazvlm/hf
if [ ! -x venv/bin/python ]; then
  python3 -m venv venv 2>/dev/null || { rm -rf venv; /opt/conda/bin/conda create -y -q -p ~/kazvlm/venv python=3.11; }
fi
source venv/bin/activate
python -m pip install -q -U pip
pip install -q torch --index-url https://download.pytorch.org/whl/cu126
pip install -q "transformers>=4.56,<5" "peft>=0.13" "accelerate>=1.0" "bitsandbytes>=0.45" "sacrebleu>=2.4" "bert-score>=0.3.13" "nltk>=3.8" "evaluate>=0.4" pillow numpy matplotlib tqdm sentencepiece protobuf "huggingface_hub[cli]" hf_transfer
python -c "import torch,transformers,peft,bitsandbytes;print('torch',torch.__version__,'cuda',torch.version.cuda,torch.cuda.is_available(),torch.cuda.get_device_name(0));print('transformers',transformers.__version__,'peft',peft.__version__,'bnb',bitsandbytes.__version__)"
cd kazvlm_clean
python tests/test_metrics.py
python scripts/smoke_test.py
echo SETUP_OK
