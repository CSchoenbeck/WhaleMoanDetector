"""
Created on July 15th 2025

@author: Shane Andres

A collection of functions for initilizing models with their corresponding architectures

"""

import torch
import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection import RetinaNet
from torchvision.models.detection.retinanet import RetinaNetHead

def RCNN_WMD_BEST(num_classes): #pretrained backbone but not pretrained detector (initialized differently than below)
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        #rpn_pre_nms_top_n_test=1000,
        #rpn_post_nms_top_n_test=100,
        #rpn_pre_nms_top_n_train=2000,
        #rpn_post_nms_top_n_train=2000,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features # classification score and number of features (1024 in this case)
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features,num_classes)
    # NOTE: for the original WMD_BEST model, the state dict is the only thing saved (no checkpoint dictionary is created). to load, use model.load_state_dict(torch.load(model_path))
    return model

def RCNN_ResNet_50(num_classes): #pretrained backbone but not pretrained detector (initialized differently than above)
    backbone = resnet_fpn_backbone('resnet50', pretrained=True)
    model = FasterRCNN(backbone=backbone, num_classes=num_classes)
    return model

def RCNN_COCO(num_classes): #pretrained backbone and pretrained detector
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights=torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    )

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_features,
        num_classes
    )

    return model

def RetinaNet_COCO(num_classes):

    model = torchvision.models.detection.retinanet_resnet50_fpn(
        weights=torchvision.models.detection.RetinaNet_ResNet50_FPN_Weights.DEFAULT
    )

    in_features = model.head.classification_head.cls_logits.in_channels
    num_anchors = model.head.classification_head.num_anchors

    model.head = RetinaNetHead(
        in_channels=in_features,
        num_anchors=num_anchors,
        num_classes=num_classes
    )

    return model

def RetinaNet_Scratch(num_classes):

    model = torchvision.models.detection.retinanet_resnet50_fpn(
        weights=None,
        weights_backbone=None
    )

    return model

def RCNN_ResNet_18(num_classes):
    backbone = resnet_fpn_backbone('resnet18', pretrained=True)
    model = FasterRCNN(backbone=backbone, num_classes=num_classes)
    return model

def RCNN_MobileNet_v3(num_classes):
    model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(num_classes=num_classes)
    return model



def load_initial_weights(model, checkpoint_path):
    '''
    Start training from an existing model's weights (e.g. to add a new call type to an established model).

    - Works with both checkpoint formats in this repo: a bare state dict (original WMD_BEST) or the
      {'model_state_dict': ...} checkpoints saved by train.py.
    - Layers with matching shapes are copied as-is.
    - The final classification/box layers (roi_heads.box_predictor) are expanded when the new model has
      more classes: the old classes keep their learned weights, the new classes start from fresh weights.
      This only works if the original categories keep their ids and new ones are added at the END of
      categories in config.yaml.
    - The checkpoint must come from the same architecture (Faster R-CNN ResNet-50 FPN for RCNN_ResNet_50,
      RCNN_WMD_BEST and RCNN_COCO).
    '''
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        state = ckpt['model_state_dict']
    else:
        state = ckpt

    own = model.state_dict()
    to_load, expanded, skipped = {}, [], []
    for key, value in state.items():
        if key not in own:
            skipped.append(f"{key} (not in this model)")
            continue
        target = own[key]
        if value.shape == target.shape:
            to_load[key] = value
        elif ('box_predictor' in key and value.dim() == target.dim()
              and value.shape[1:] == target.shape[1:] and value.shape[0] < target.shape[0]):
            # rows are ordered by class (cls_score: 1 row per class, bbox_pred: 4 rows per class),
            # so the old classes fill the first rows and the new classes keep their fresh init
            new_value = target.clone()
            new_value[:value.shape[0]] = value
            to_load[key] = new_value
            expanded.append(f"{key}: {tuple(value.shape)} -> {tuple(target.shape)}")
        else:
            skipped.append(f"{key}: checkpoint {tuple(value.shape)} vs model {tuple(target.shape)}")

    not_loaded = [k for k in own if k not in to_load]
    if len(not_loaded) > 0.5 * len(own):
        raise ValueError(f"Only {len(to_load)} of {len(own)} layers matched {checkpoint_path}. "
                         "Is the checkpoint from the same model architecture as train: model_constructor?")

    model.load_state_dict(to_load, strict=False)

    print(f"Loaded initial weights from {checkpoint_path}: {len(to_load)}/{len(own)} layers")
    for e in expanded:
        print(f"  expanded for new classes: {e}")
    if skipped:
        print(f"  skipped {len(skipped)} checkpoint entries:")
        for s in skipped:
            print(f"    {s}")
    if not_loaded:
        print(f"  {len(not_loaded)} layers kept their fresh initialization:")
        for k in not_loaded:
            print(f"    {k}")
    return model
