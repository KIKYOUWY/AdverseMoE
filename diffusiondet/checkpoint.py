from collections import OrderedDict

import torch
from detectron2.checkpoint import DetectionCheckpointer


def map_original_state_dict(state):
    prefixes = [("backbone.MOEIR.", "backbone.restoration.")]
    for i, stage in enumerate(("stem", "res2", "res3", "res4"), 1):
        prefixes.extend([(f"backbone.SEFM_{i}.", f"backbone.fusion_modules.{stage}."),
                         (f"ConsistencyLoss_{i}.", f"text_losses.{stage}.")])
    mapped, renames = OrderedDict(), []
    for old, value in state.items():
        name = old.removeprefix("module.")
        for source, target in prefixes:
            if name.startswith(source):
                name = target + name[len(source):]
                break
        if name.startswith("backbone.restoration.trunk."):
            name = name.replace(".c1.", ".proj.").replace(".c2.", ".context.")
        elif name.startswith("backbone.restoration.experts."):
            name = name.replace(".c3.", ".conv5.").replace(".c4.", ".conv7.").replace(".c5.", ".conv3.")
        elif name.startswith("backbone.fusion_modules."):
            name = name.replace(".MLP_1.", ".fc1.").replace(".MLP_2.", ".fc2.")
        if name in mapped:
            raise ValueError(f"Checkpoint name collision at {name}.")
        mapped[name] = value
        if name != old:
            renames.append((old, name))
    return mapped, renames


class AdverseMoECheckpointer(DetectionCheckpointer):
    def __init__(self, *args, allow_partial=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.allow_partial = allow_partial
        self.load_report = None
        self.loaded_original = False

    def _torch_load(self, filename):
        return torch.load(filename, map_location="cpu", weights_only=True)

    def load(self, path, *args, **kwargs):
        try:
            return super().load(path, *args, **kwargs)
        finally:


            self._parsed_url_during_load = None

    def _load_file(self, filename):
        checkpoint = super()._load_file(filename)
        state = checkpoint["model"]
        self.loaded_original = any(k.removeprefix("module.").startswith("backbone.MOEIR.") for k in state)
        if self.loaded_original:


            for key in ("trainer", "optimizer", "scheduler", "iteration"):
                checkpoint.pop(key, None)
            self.logger.info("Original G checkpoint: loading model weights only; training state is reset.")
        return checkpoint

    def _load_model(self, checkpoint):
        state, renames = map_original_state_dict(checkpoint["model"])
        self._convert_ndarray_to_tensor(state)
        expected = self.model.state_dict()
        missing = sorted(set(expected) - set(state))
        unexpected = sorted(set(state) - set(expected))
        mismatched = [k for k in set(expected) & set(state) if expected[k].shape != state[k].shape]
        self.load_report = dict(source="original_g" if self.loaded_original else "clean_or_pretrained",
                                tensors=len(state), renamed=len(renames), missing=missing,
                                unexpected=unexpected, shape_mismatches=sorted(mismatched),
                                strict=not self.allow_partial or self.loaded_original)


        if self.load_report["strict"]:
            if missing or unexpected or mismatched:
                raise ValueError(f"Incomplete AdverseMoE checkpoint: {self.load_report}")
            self.model.load_state_dict(state, strict=True)
            result = None
        else:
            checkpoint["model"] = state
            result = super()._load_model(checkpoint)
        self.logger.info("AdverseMoE checkpoint report: %s", self.load_report)
        return result

    def resume_or_load(self, path, *, resume=True):
        if resume and self.has_checkpoint():

            filename = self.get_checkpoint_file()
            checkpoint = self.load(filename)
            if self.loaded_original:
                raise ValueError("Original final.pth is initialization only. Use a fresh OUTPUT_DIR without --resume.")
            return checkpoint
        return self.load(path, checkpointables=[])
