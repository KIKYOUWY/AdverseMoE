
# Modified by Shoufa Chen

# Modified by Peize Sun, Rufeng Zhang
# Contact: {sunpeize, cxrfzhang}@foxmail.com

# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import copy
import logging
import numpy as np
import torch

from detectron2.data import detection_utils as utils
from detectron2.data import transforms as T


__all__ = ["DiffusionDetDatasetMapper"]


def _as_tensor_if_present(dataset_dict, key, dtype):
    if key not in dataset_dict or dataset_dict[key] is None:
        return
    value = dataset_dict[key]
    if torch.is_tensor(value):
        dataset_dict[key] = value.to(dtype=dtype)
    else:
        dataset_dict[key] = torch.as_tensor(value, dtype=dtype)


def build_transform_gen(cfg, is_train):
    fixed_size = cfg.INPUT.FIXED_SIZE
    if fixed_size > 0:
        tfm_gens = []
        if is_train:
            tfm_gens.append(T.RandomFlip())
        tfm_gens.append(T.Resize((fixed_size, fixed_size)))
        return tfm_gens

    if is_train:
        min_size = cfg.INPUT.MIN_SIZE_TRAIN
        max_size = cfg.INPUT.MAX_SIZE_TRAIN
        sample_style = cfg.INPUT.MIN_SIZE_TRAIN_SAMPLING
    else:
        min_size = cfg.INPUT.MIN_SIZE_TEST
        max_size = cfg.INPUT.MAX_SIZE_TEST
        sample_style = "choice"
    if sample_style == "range":
        assert len(min_size) == 2, "more than 2 ({}) min_size(s) are provided for ranges".format(len(min_size))

    logger = logging.getLogger(__name__)
    tfm_gens = []
    if is_train:
        tfm_gens.append(T.RandomFlip())

    tfm_gens.append(T.ResizeShortestEdge(min_size, max_size, sample_style))

    if is_train:
        logger.info("TransformGens used in training: " + str(tfm_gens))
    return tfm_gens


class DiffusionDetDatasetMapper:

    def __init__(self, cfg, is_train=True):
        if cfg.INPUT.CROP.ENABLED and is_train:
            self.crop_gen = [
                T.ResizeShortestEdge([400, 500, 600], sample_style="choice"),
                T.RandomCrop(cfg.INPUT.CROP.TYPE, cfg.INPUT.CROP.SIZE),
            ]
        else:
            self.crop_gen = None

        self.tfm_gens = build_transform_gen(cfg, is_train)
        logging.getLogger(__name__).info(
            "Full TransformGens used in training: {}, crop: {}".format(str(self.tfm_gens), str(self.crop_gen))
        )

        self.img_format = cfg.INPUT.FORMAT
        self.is_train = is_train

    def __call__(self, dataset_dict):
        dataset_dict = copy.deepcopy(dataset_dict)  # it will be modified by code below
        image = utils.read_image(dataset_dict["file_name"], format=self.img_format)
        utils.check_image_size(dataset_dict, image)
        clean = None
        if self.is_train and dataset_dict.get("clean_file_name"):
            clean = utils.read_image(dataset_dict["clean_file_name"], format=self.img_format)
            if clean.shape != image.shape:
                raise ValueError("Paired clean/degraded images must have identical source geometry.")
        elif self.is_train and dataset_dict.get("clean_image") is not None:
            raise ValueError("Provide clean_file_name so paired images share the same transforms.")

        if self.crop_gen is None:
            image, transforms = T.apply_transform_gens(self.tfm_gens, image)
        else:
            if np.random.rand() > 0.5:
                image, transforms = T.apply_transform_gens(self.tfm_gens, image)
            else:
                image, transforms = T.apply_transform_gens(
                    self.tfm_gens[:-1] + self.crop_gen + self.tfm_gens[-1:], image
                )

        image_shape = image.shape[:2]


        dataset_dict["image"] = torch.as_tensor(np.ascontiguousarray(image.transpose(2, 0, 1)))
        if clean is not None:
            clean = transforms.apply_image(clean)
            dataset_dict["clean_image"] = torch.as_tensor(np.ascontiguousarray(clean.transpose(2, 0, 1)))
        _as_tensor_if_present(dataset_dict, "degradation_label", torch.long)
        _as_tensor_if_present(dataset_dict, "degradation_probs", torch.float32)
        _as_tensor_if_present(dataset_dict, "text_feature", torch.float32)

        if not self.is_train:

            dataset_dict.pop("annotations", None)
            for key in ("clean_file_name", "clean_image", "text_feature", "degradation_probs", "degradation_label"):
                dataset_dict.pop(key, None)
            return dataset_dict

        if "annotations" in dataset_dict:

            for anno in dataset_dict["annotations"]:
                anno.pop("segmentation", None)
                anno.pop("keypoints", None)


            annos = [
                utils.transform_instance_annotations(obj, transforms, image_shape)
                for obj in dataset_dict.pop("annotations")
                if obj.get("iscrowd", 0) == 0
            ]
            instances = utils.annotations_to_instances(annos, image_shape)
            dataset_dict["instances"] = utils.filter_empty_instances(instances)
        return dataset_dict
