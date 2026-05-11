# TrustSyn: Reliable and Divergent Synergy for Mixed-Domain Fundus Segmentation

Official PyTorch implementation of TrustSyn for semi-supervised fundus image segmentation.

## Installation

```bash
# Create environment
conda create -n trustSyn python=3.10 -y
conda activate trustSyn

# Install PyTorch (CUDA 12.1)
pip install torch==2.3.1+cu121 torchvision==0.18.1+cu121 torchaudio==2.3.1+cu121 -f https://download.pytorch.org/whl/torch_stable.html

# Install dependencies
pip install numpy scipy scikit-image medpy tensorboardX tqdm matplotlib segment-anything albumentations opencv-python Pillow
```

Download MedSAM checkpoint to `checkpoints/medsam_vit_b.pth` from [MedSAM](https://github.com/bowang-lab/MedSAM).

## Dataset

This work uses the Fundus dataset with 4 domains (789 images total) for optic cup/disc segmentation.

Expected structure:
```
data/Fundus/
├── train/domain_{1-4}/
│   ├── images/
│   └── masks/
└── test/domain_{1-4}/
```

## Training

```bash
cd code
python train.py --dataset fundus --lb_domain 1 --lb_num 20 --save_name trustsyn --gpu 0 --AdamW --warmup --model MedSAM
```

## Testing

```bash
# Test U-Net
python test.py --dataset fundus --save_name trustsyn --gpu 0 --model unet

# Test SAM
python test.py --dataset fundus --save_name trustsyn --gpu 0 --model MedSAM
```

## Acknowledgments

This work is built upon [SynFoC](https://github.com/MQinghe/SynFoC). We thank all the authors of the open-source projects that made this work possible.
