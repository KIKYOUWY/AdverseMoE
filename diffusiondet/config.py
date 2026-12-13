from detectron2.config import CfgNode as CN


def add_diffusiondet_config(cfg):
    cfg.MODEL.DiffusionDet = CN()
    cfg.MODEL.DiffusionDet.NUM_CLASSES = 80
    cfg.MODEL.DiffusionDet.NUM_PROPOSALS = 300


    cfg.MODEL.DiffusionDet.NHEADS = 8
    cfg.MODEL.DiffusionDet.DROPOUT = 0.0
    cfg.MODEL.DiffusionDet.DIM_FEEDFORWARD = 2048
    cfg.MODEL.DiffusionDet.ACTIVATION = 'relu'
    cfg.MODEL.DiffusionDet.HIDDEN_DIM = 256
    cfg.MODEL.DiffusionDet.NUM_CLS = 1
    cfg.MODEL.DiffusionDet.NUM_REG = 3
    cfg.MODEL.DiffusionDet.NUM_HEADS = 6


    cfg.MODEL.DiffusionDet.NUM_DYNAMIC = 2
    cfg.MODEL.DiffusionDet.DIM_DYNAMIC = 64


    cfg.MODEL.DiffusionDet.CLASS_WEIGHT = 2.0
    cfg.MODEL.DiffusionDet.GIOU_WEIGHT = 2.0
    cfg.MODEL.DiffusionDet.L1_WEIGHT = 5.0
    cfg.MODEL.DiffusionDet.DEEP_SUPERVISION = True
    cfg.MODEL.DiffusionDet.NO_OBJECT_WEIGHT = 0.1


    cfg.MODEL.DiffusionDet.USE_FOCAL = True
    cfg.MODEL.DiffusionDet.USE_FED_LOSS = False
    cfg.MODEL.DiffusionDet.ALPHA = 0.25
    cfg.MODEL.DiffusionDet.GAMMA = 2.0
    cfg.MODEL.DiffusionDet.PRIOR_PROB = 0.01


    cfg.MODEL.DiffusionDet.OTA_K = 5


    cfg.MODEL.DiffusionDet.SNR_SCALE = 2.0
    cfg.MODEL.DiffusionDet.SAMPLE_STEP = 1


    cfg.MODEL.DiffusionDet.USE_NMS = True


    cfg.MODEL.ADVERSEMOE = CN()
    cfg.MODEL.ADVERSEMOE.ACTIVE_EXPERTS = 4
    cfg.MODEL.ADVERSEMOE.ALLOW_PARTIAL_WEIGHTS = False
    cfg.MODEL.ADVERSEMOE.RESTORATION_LOSS_WEIGHT = 1.0
    cfg.MODEL.ADVERSEMOE.RESTORATION_HSV_WEIGHT = 1.0
    cfg.MODEL.ADVERSEMOE.RESTORATION_LAB_WEIGHT = 1.0
    cfg.MODEL.ADVERSEMOE.DEGRADATION_LOSS_WEIGHT = 1.0
    cfg.MODEL.ADVERSEMOE.ALIGNMENT_LOSS_WEIGHT = 1.0
    cfg.MODEL.ADVERSEMOE.TEXT_LOSS_WEIGHT = 1.0


    cfg.DATASETS.CLEAR_TRAIN = ()
    cfg.DATASETS.MANIFEST = ""


    cfg.DATALOADER.BALANCED_DEGRADATION = CN()
    cfg.DATALOADER.BALANCED_DEGRADATION.ENABLED = True
    cfg.DATALOADER.BALANCED_DEGRADATION.GROUP_NAMES = ("clear", "foggy", "dusty", "low-light")
    cfg.DATALOADER.BALANCED_DEGRADATION.GROUP_COUNTS = (3, 3, 3, 3)
    cfg.DATALOADER.BALANCED_DEGRADATION.LABEL_TO_GROUP = ("foggy", "dusty", "low-light", "clear")
    cfg.DATALOADER.BALANCED_DEGRADATION.PROB_TO_GROUP = ("foggy", "dusty", "low-light", "clear")
    cfg.DATALOADER.BALANCED_DEGRADATION.GROUP_FIELD_CANDIDATES = (
        "degradation_type",
        "degradation_name",
        "weather",
        "domain",
    )


    cfg.INPUT.FIXED_SIZE = 512


    cfg.MODEL.SWIN = CN()
    cfg.MODEL.SWIN.SIZE = 'B'
    cfg.MODEL.SWIN.USE_CHECKPOINT = False
    cfg.MODEL.SWIN.OUT_FEATURES = (0, 1, 2, 3)


    cfg.SOLVER.OPTIMIZER = "ADAMW"
    cfg.SOLVER.BACKBONE_MULTIPLIER = 1.0


    cfg.TEST.AUG.MIN_SIZES = (400, 500, 600, 640, 700, 900, 1000, 1100, 1200, 1300, 1400, 1800, 800)
    cfg.TEST.AUG.CVPODS_TTA = True
    cfg.TEST.AUG.SCALE_FILTER = True
    cfg.TEST.AUG.SCALE_RANGES = ([96, 10000], [96, 10000],
                                 [64, 10000], [64, 10000],
                                 [64, 10000], [0, 10000],
                                 [0, 10000], [0, 256],
                                 [0, 256], [0, 192],
                                 [0, 192], [0, 96],
                                 [0, 10000])
