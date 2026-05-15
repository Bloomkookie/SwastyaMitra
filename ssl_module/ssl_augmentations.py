"""
SSL Augmentations
=================
Self-supervised augmentation strategies for contrastive/self-distillation
learning. Provides multi-crop and view-pair generation compatible with
DINOv2, SimCLR, and BYOL training paradigms.
"""

import torch
import torchvision.transforms as T
import numpy as np
from typing import Optional, Dict, Any, List, Tuple


class SSLAugmentations:
    """
    Augmentation pipeline for self-supervised representation learning.
    
    Generates two augmented views of each input image using a combination
    of geometric and photometric transforms, following the DINO recipe.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        cfg = config or {}
        self.img_size = cfg.get("size", 224)
        self.global_crops_scale = cfg.get("global_crops_scale", (0.4, 1.0))
        self.local_crops_scale = cfg.get("local_crops_scale", (0.05, 0.4))
        self.local_crops_number = cfg.get("local_crops_number", 8)

        # Parse augmentation list from config
        aug_list = cfg.get("augmentations", [])
        self._aug_config = self._parse_aug_config(aug_list)

        # Build transforms
        self.global_transform_1 = self._build_global_transform(0)
        self.global_transform_2 = self._build_global_transform(1)
        self.local_transform = self._build_local_transform()
        self.normalize = T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

    def _parse_aug_config(self, aug_list: list) -> Dict[str, Dict]:
        """Parse augmentation config list into a lookup dict."""
        parsed = {}
        for item in aug_list:
            if isinstance(item, dict):
                for k, v in item.items():
                    parsed[k] = v if isinstance(v, dict) else {"value": v}
        return parsed

    def _build_global_transform(self, view_idx: int) -> T.Compose:
        """Build global crop transform (teacher views in DINO)."""
        flip_p = self._aug_config.get("horizontal_flip", {}).get("p", 0.5)
        cj = self._aug_config.get("color_jitter", {})
        gb = self._aug_config.get("gaussian_blur", {})

        color_jitter = T.ColorJitter(
            brightness=cj.get("brightness", 0.4),
            contrast=cj.get("contrast", 0.4),
            saturation=cj.get("saturation", 0.2),
            hue=cj.get("hue", 0.1),
        )

        transforms = [
            T.RandomResizedCrop(
                self.img_size,
                scale=self.global_crops_scale,
                interpolation=T.InterpolationMode.BICUBIC,
            ),
            T.RandomHorizontalFlip(p=flip_p),
            T.RandomApply([color_jitter], p=0.8),
            T.RandomGrayscale(p=0.2),
        ]

        # Gaussian blur — always for view 1, 10% for view 2
        blur_p = 1.0 if view_idx == 0 else 0.1
        kernel = gb.get("kernel_size", 23)
        sigma = gb.get("sigma", [0.1, 2.0])
        if isinstance(sigma, list) and len(sigma) == 2:
            sigma = tuple(sigma)
        transforms.append(T.RandomApply([T.GaussianBlur(kernel, sigma=sigma)], p=blur_p))

        # Solarize — only for view 2
        if view_idx == 1:
            sol_cfg = self._aug_config.get("solarize", {})
            sol_thresh = sol_cfg.get("threshold", 128)
            sol_p = sol_cfg.get("p", 0.2)
            transforms.append(T.RandomSolarize(threshold=sol_thresh / 255.0, p=sol_p))

        transforms.extend([T.ToTensor(), self.normalize])
        return T.Compose(transforms)

    def _build_local_transform(self) -> T.Compose:
        """Build local crop transform (student-only views in DINO)."""
        cj = self._aug_config.get("color_jitter", {})
        gb = self._aug_config.get("gaussian_blur", {})

        color_jitter = T.ColorJitter(
            brightness=cj.get("brightness", 0.4),
            contrast=cj.get("contrast", 0.4),
            saturation=cj.get("saturation", 0.2),
            hue=cj.get("hue", 0.1),
        )

        kernel = gb.get("kernel_size", 23)
        sigma = gb.get("sigma", [0.1, 2.0])
        if isinstance(sigma, list) and len(sigma) == 2:
            sigma = tuple(sigma)

        return T.Compose([
            T.RandomResizedCrop(
                96,  # local crops are smaller
                scale=self.local_crops_scale,
                interpolation=T.InterpolationMode.BICUBIC,
            ),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomApply([color_jitter], p=0.8),
            T.RandomGrayscale(p=0.2),
            T.RandomApply([T.GaussianBlur(kernel, sigma=sigma)], p=0.5),
            T.ToTensor(),
            self.normalize,
        ])

    def __call__(self, image) -> List[torch.Tensor]:
        """
        Generate multi-crop views from a single image.

        Args:
            image: PIL Image or array-like input.

        Returns:
            List of tensors: [global_1, global_2, local_1, ..., local_N]
        """
        from PIL import Image

        if not isinstance(image, Image.Image):
            if isinstance(image, np.ndarray):
                image = Image.fromarray(image)
            elif isinstance(image, torch.Tensor):
                image = T.ToPILImage()(image)

        crops = [
            self.global_transform_1(image),
            self.global_transform_2(image),
        ]

        for _ in range(self.local_crops_number):
            crops.append(self.local_transform(image))

        return crops

    def get_pair(self, image) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return just the two global augmented views (for simpler contrastive setups)."""
        from PIL import Image

        if not isinstance(image, Image.Image):
            if isinstance(image, np.ndarray):
                image = Image.fromarray(image)
            elif isinstance(image, torch.Tensor):
                image = T.ToPILImage()(image)

        return self.global_transform_1(image), self.global_transform_2(image)
