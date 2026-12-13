import os
import itertools
import weakref
from typing import Any, Dict, List, Set
import logging
from collections import OrderedDict
import torch
from torch.utils.data.sampler import Sampler
from fvcore.nn.precise_bn import get_bn_modules

import detectron2.utils.comm as comm
from detectron2.utils.logger import setup_logger
from diffusiondet.checkpoint import AdverseMoECheckpointer
from diffusiondet.data import register_manifest
from detectron2.config import get_cfg
from detectron2.data import build_detection_train_loader, build_detection_test_loader
from detectron2.engine import DefaultTrainer, default_argument_parser, default_setup, launch, create_ddp_model, \
    AMPTrainer, SimpleTrainer, hooks
from detectron2.evaluation import COCOEvaluator, LVISEvaluator, verify_results
from detectron2.solver.build import maybe_add_gradient_clipping
from detectron2.modeling import build_model
from detectron2.data import get_detection_dataset_dicts
from diffusiondet import DiffusionDetDatasetMapper, add_diffusiondet_config, DiffusionDetWithTTA
from diffusiondet.util.model_ema import add_model_ema_configs, may_build_model_ema, may_get_ema_checkpointer, EMAHook, \
    apply_model_ema_and_restore
from detectron2.data.samplers.distributed_sampler import TrainingSampler


class BalancedDegradationSampler(Sampler):

    def __init__(self, dataset_dicts, group_names, group_counts, cfg, seed=None):
        if len(group_names) != len(group_counts):
            raise ValueError("GROUP_NAMES and GROUP_COUNTS must have the same length.")
        self.group_names = [self._normalize_group_name(name) for name in group_names]
        self.group_counts = [int(count) for count in group_counts]
        if any(count <= 0 for count in self.group_counts):
            raise ValueError("All GROUP_COUNTS must be positive.")

        self.label_to_group = [self._normalize_group_name(name) for name in cfg.LABEL_TO_GROUP]
        self.prob_to_group = [self._normalize_group_name(name) for name in cfg.PROB_TO_GROUP]
        self.group_field_candidates = list(cfg.GROUP_FIELD_CANDIDATES)
        self._rank = comm.get_rank()
        self._world_size = comm.get_world_size()
        self._seed = int(seed if seed is not None else comm.shared_random_seed())

        self.group_to_indices = {name: [] for name in self.group_names}
        for idx, record in enumerate(dataset_dicts):
            group = self._record_to_group(record)
            if group in self.group_to_indices:
                self.group_to_indices[group].append(idx)

        missing = [name for name, indices in self.group_to_indices.items() if len(indices) == 0]
        if missing:
            raise ValueError(
                "Balanced degradation sampling requires samples for every group. "
                f"Missing groups: {missing}. Provide one of {self.group_field_candidates}, "
                "`degradation_label`, or `degradation_probs` in dataset dicts."
            )

    @staticmethod
    def _normalize_group_name(name):
        text = str(name).lower().replace("_", "-").strip()
        aliases = {
            "fog": "foggy",
            "haze": "foggy",
            "hazy": "foggy",
            "dust": "dusty",
            "lowlight": "low-light",
            "low-light": "low-light",
            "low illumination": "low-light",
            "low-illumination": "low-light",
            "normal": "clear",
            "clean": "clear",
            "none": "clear",
            "no obvious degradation": "clear",
        }
        return aliases.get(text, text)

    def _record_to_group(self, record):
        for key in self.group_field_candidates:
            if key in record and record[key] is not None:
                return self._normalize_group_name(record[key])

        if "degradation_label" in record and record["degradation_label"] is not None:
            label = int(record["degradation_label"])
            if label < 0 or label >= len(self.label_to_group):
                raise ValueError(f"degradation_label={label} is outside LABEL_TO_GROUP.")
            return self.label_to_group[label]

        if "degradation_probs" in record and record["degradation_probs"] is not None:
            probs = torch.as_tensor(record["degradation_probs"])
            label = int(torch.argmax(probs).item())
            if label < 0 or label >= len(self.prob_to_group):
                raise ValueError(f"degradation_probs argmax={label} is outside PROB_TO_GROUP.")
            return self.prob_to_group[label]

        raise ValueError("No degradation group field found in dataset record.")

    def __iter__(self):
        yield from itertools.islice(self._infinite_indices(), self._rank, None, self._world_size)

    def _infinite_indices(self):
        generator = torch.Generator()
        generator.manual_seed(self._seed)
        group_orders = {}
        group_positions = {}

        while True:
            batch = []
            for group, count in zip(self.group_names, self.group_counts):
                indices = self.group_to_indices[group]
                if group not in group_orders or group_positions[group] + count > len(group_orders[group]):
                    perm = torch.randperm(len(indices), generator=generator).tolist()
                    group_orders[group] = [indices[i] for i in perm]
                    group_positions[group] = 0
                start = group_positions[group]
                end = start + count
                batch.extend(group_orders[group][start:end])
                group_positions[group] = end
            yield from batch

    def __len__(self):
        return sum(len(indices) for indices in self.group_to_indices.values())


def attach_paired_references(records, clear_records):
    def pair_key(record):
        key = record.get("pair_id", record.get("image_id"))
        if key is None:
            raise ValueError("Paired records require pair_id or a shared scene image_id.")
        return str(key)

    lookup = {}
    for record in clear_records:
        key = pair_key(record)
        if key in lookup:
            raise ValueError(f"Ambiguous clear scene ID: {key}. Use globally unique pair_id values.")
        lookup[key] = record["file_name"]
    paired = []
    for record in records:
        record = dict(record)
        if record.get("restoration_supervision", True) and not record.get("clean_file_name"):
            key = pair_key(record)
            if key not in lookup:
                raise ValueError(f"Missing paired clear reference for scene {key}.")
            record["clean_file_name"] = lookup[key]
        paired.append(record)
    return paired
class Trainer(DefaultTrainer):

    def __init__(self, cfg):
        super(DefaultTrainer, self).__init__()
        logger = logging.getLogger("detectron2")
        if not logger.isEnabledFor(logging.INFO):
            setup_logger()
        cfg = DefaultTrainer.auto_scale_workers(cfg, comm.get_world_size())

        model = self.build_model(cfg)
        optimizer = self.build_optimizer(cfg, model)
        data_loader = self.build_train_loader(cfg)


        model = create_ddp_model(model, broadcast_buffers=False)
        self._trainer = (AMPTrainer if cfg.SOLVER.AMP.ENABLED else SimpleTrainer)(
            model, data_loader, optimizer
        )

        self.scheduler = self.build_lr_scheduler(cfg, optimizer)


        kwargs = {
            'trainer': weakref.proxy(self),
        }
        kwargs.update(may_get_ema_checkpointer(cfg, model))
        self.checkpointer = AdverseMoECheckpointer(

            model,
            cfg.OUTPUT_DIR,
            allow_partial=cfg.MODEL.ADVERSEMOE.ALLOW_PARTIAL_WEIGHTS,
            **kwargs,

        )
        self.start_iter = 0
        self.max_iter = cfg.SOLVER.MAX_ITER
        self.cfg = cfg

        self.register_hooks(self.build_hooks())

    @classmethod
    def build_model(cls, cfg):
        model = build_model(cfg)

        logger = logging.getLogger(__name__)
        logger.info("Model:\n{}".format(model))

        may_build_model_ema(cfg, model)
        return model

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        if 'lvis' in dataset_name:
            return LVISEvaluator(dataset_name, cfg, True, output_folder)
        else:
            return COCOEvaluator(dataset_name, cfg, True, output_folder)

    @classmethod
    def build_train_loader(cls, cfg):
        degraded_mapper = DiffusionDetDatasetMapper(cfg, is_train=True)
        degraded_dataset = get_detection_dataset_dicts(cfg.DATASETS.TRAIN)
        if cfg.MODEL.ADVERSEMOE.RESTORATION_LOSS_WEIGHT > 0 and cfg.DATASETS.CLEAR_TRAIN:
            clear_dataset = get_detection_dataset_dicts(cfg.DATASETS.CLEAR_TRAIN)
            degraded_dataset = attach_paired_references(degraded_dataset, clear_dataset)
        balanced_cfg = cfg.DATALOADER.BALANCED_DEGRADATION
        if balanced_cfg.ENABLED:
            expected_batch = sum(int(x) for x in balanced_cfg.GROUP_COUNTS)
            if cfg.SOLVER.IMS_PER_BATCH != expected_batch:
                raise ValueError(
                    "Balanced degradation sampling expects SOLVER.IMS_PER_BATCH to equal "
                    f"sum(GROUP_COUNTS). Got {cfg.SOLVER.IMS_PER_BATCH} and {expected_batch}."
                )
            degraded_sampler = BalancedDegradationSampler(
                degraded_dataset,
                balanced_cfg.GROUP_NAMES,
                balanced_cfg.GROUP_COUNTS,
                balanced_cfg,
                seed=cfg.SEED,
            )
        else:
            degraded_sampler = TrainingSampler(len(degraded_dataset), shuffle=True, seed=cfg.SEED)
        degraded_loader = build_detection_train_loader(
            cfg,
            dataset=degraded_dataset,
            mapper=degraded_mapper,
            sampler=degraded_sampler,
        )

        return degraded_loader

    @classmethod
    def build_test_loader(cls, cfg, dataset_name):
        return build_detection_test_loader(
            cfg, dataset_name, mapper=DiffusionDetDatasetMapper(cfg, is_train=False)
        )

    @classmethod
    def build_optimizer(cls, cfg, model):
        params: List[Dict[str, Any]] = []
        memo: Set[torch.nn.parameter.Parameter] = set()
        for key, value in model.named_parameters(recurse=True):
            if not value.requires_grad:
                continue

            if value in memo:
                continue
            memo.add(value)
            lr = cfg.SOLVER.BASE_LR
            weight_decay = cfg.SOLVER.WEIGHT_DECAY
            if "backbone" in key:
                lr = lr * cfg.SOLVER.BACKBONE_MULTIPLIER
            params += [{"params": [value], "lr": lr, "weight_decay": weight_decay}]

        def maybe_add_full_model_gradient_clipping(optim):

            clip_norm_val = cfg.SOLVER.CLIP_GRADIENTS.CLIP_VALUE
            enable = (
                    cfg.SOLVER.CLIP_GRADIENTS.ENABLED
                    and cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE == "full_model"
                    and clip_norm_val > 0.0
            )

            class FullModelGradientClippingOptimizer(optim):
                def step(self, closure=None):
                    all_params = itertools.chain(*[x["params"] for x in self.param_groups])
                    torch.nn.utils.clip_grad_norm_(all_params, clip_norm_val)
                    super().step(closure=closure)

            return FullModelGradientClippingOptimizer if enable else optim

        optimizer_type = cfg.SOLVER.OPTIMIZER
        if optimizer_type == "SGD":
            optimizer = maybe_add_full_model_gradient_clipping(torch.optim.SGD)(
                params, cfg.SOLVER.BASE_LR, momentum=cfg.SOLVER.MOMENTUM
            )
        elif optimizer_type == "ADAMW":
            optimizer = maybe_add_full_model_gradient_clipping(torch.optim.AdamW)(
                params, cfg.SOLVER.BASE_LR
            )
        else:
            raise NotImplementedError(f"no optimizer type {optimizer_type}")
        if not cfg.SOLVER.CLIP_GRADIENTS.CLIP_TYPE == "full_model":
            optimizer = maybe_add_gradient_clipping(cfg, optimizer)
        return optimizer

    @classmethod
    def ema_test(cls, cfg, model, evaluators=None):

        logger = logging.getLogger("detectron2.trainer")
        if cfg.MODEL_EMA.ENABLED:
            logger.info("Run evaluation with EMA.")
            with apply_model_ema_and_restore(model):
                results = cls.test(cfg, model, evaluators=evaluators)
        else:
            results = cls.test(cfg, model, evaluators=evaluators)
        return results

    @classmethod
    def test_with_TTA(cls, cfg, model):
        logger = logging.getLogger("detectron2.trainer")
        logger.info("Running inference with test-time augmentation ...")
        model = DiffusionDetWithTTA(cfg, model)
        evaluators = [
            cls.build_evaluator(
                cfg, name, output_folder=os.path.join(cfg.OUTPUT_DIR, "inference_TTA")
            )
            for name in cfg.DATASETS.TEST
        ]
        if cfg.MODEL_EMA.ENABLED:
            cls.ema_test(cfg, model, evaluators)
        else:
            res = cls.test(cfg, model, evaluators)
        res = OrderedDict({k + "_TTA": v for k, v in res.items()})
        return res

    def build_hooks(self):
        cfg = self.cfg.clone()
        cfg.defrost()
        cfg.DATALOADER.NUM_WORKERS = 0

        ret = [
            hooks.IterationTimer(),
            EMAHook(self.cfg, self.model) if cfg.MODEL_EMA.ENABLED else None,
            hooks.LRScheduler(),
            hooks.PreciseBN(

                cfg.TEST.EVAL_PERIOD,
                self.model,

                self.build_train_loader(cfg),
                cfg.TEST.PRECISE_BN.NUM_ITER,
            )
            if cfg.TEST.PRECISE_BN.ENABLED and get_bn_modules(self.model)
            else None,
        ]


        if comm.is_main_process():
            ret.append(hooks.PeriodicCheckpointer(self.checkpointer, cfg.SOLVER.CHECKPOINT_PERIOD))

        def test_and_save_results():
            self._last_eval_results = self.test(self.cfg, self.model)
            return self._last_eval_results


        ret.append(hooks.EvalHook(cfg.TEST.EVAL_PERIOD, test_and_save_results))

        if comm.is_main_process():


            ret.append(hooks.PeriodicWriter(self.build_writers(), period=20))
        return ret


def setup(args):
    cfg = get_cfg()
    add_diffusiondet_config(cfg)
    add_model_ema_configs(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    if cfg.DATASETS.MANIFEST:
        register_manifest(cfg.DATASETS.MANIFEST)
    cfg.freeze()
    default_setup(cfg, args)
    return cfg


def main(args):
    cfg = setup(args)


    if args.eval_only:

        model = Trainer.build_model(cfg)
        kwargs = may_get_ema_checkpointer(cfg, model)
        if not cfg.MODEL.WEIGHTS:
            raise ValueError("Evaluation requires explicit MODEL.WEIGHTS.")
        checkpointer = AdverseMoECheckpointer(model, save_dir=cfg.OUTPUT_DIR, **kwargs)

        checkpointer.load(cfg.MODEL.WEIGHTS, checkpointables=["ema_state"] if cfg.MODEL_EMA.ENABLED else [])
        if cfg.MODEL_EMA.ENABLED and not model.ema_state.has_inited():
            model.ema_state.save_from(model, cfg.MODEL_EMA.DEVICE or cfg.MODEL.DEVICE)
        res = Trainer.ema_test(cfg, model)
        if cfg.TEST.AUG.ENABLED:
            res.update(Trainer.test_with_TTA(cfg, model))
        if comm.is_main_process():
            verify_results(cfg, res)
        return res

    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    return trainer.train()


if __name__ == "__main__":
    args = default_argument_parser().parse_args()
    print("Command Line Args:", args)
    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,)
    )
