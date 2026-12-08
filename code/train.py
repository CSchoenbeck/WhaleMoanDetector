"""
Created on Sun Feb 11 18:01:09 2024

@author: Michaela Alksne and Shane Andres

Trains an object detection model to identify whale calls in spectrograms.

NOTE: pretrained Faster R-CNN ResNet-50 models expect the input image tensor to be in the form [c, h, w], where:
    c is the number of channels
    h is the height of the image
    w is the width of the image

"""

import torch

from torch.utils.data import DataLoader
from AudioDetectionDataset import AudioDetectionData_with_hard_negatives
from custom_collate import custom_collate
from validation import validation
from model_functions import *
import os
import json
from tqdm import tqdm
import yaml
from datetime import datetime
import shutil

from torchvision.models.detection import roi_heads
import torch.nn.functional as F

# loading file paths

with open('config.yaml', 'r') as file:
    config = yaml.safe_load(file)
model_folder = config['train']['model_folder']
labeled_data_folder = config['train']['labeled_data_folder']
evaluation_folder = config['train']['evaluation_folder']
categories = config['categories']
num_classes = len(categories) + 1 # Five classes plus background
model_constructor = config['train']['model_constructor']
model_name = config['train']['model_name']
train_set_file = config['train']['train_set_file']
val_set_file = config['train']['val_set_file']
init_model = config['train'].get('init_model') or None   # optional: start from an existing model's weights
class_weight_cfg = config['train'].get('class_weights') or {}

# category ids must be 1..N so the class weights and model outputs line up
if sorted(categories.values()) != list(range(1, len(categories) + 1)):
    raise ValueError(f"categories ids in config.yaml must be 1..{len(categories)} with no gaps: {categories}")



lr = config['train'].get('learning_rate', 0.001)  # consider a lower value (e.g. 0.0005) when starting from init_model
momentum = config['train'].get('momentum', 0.9)
weight_decay = config['train'].get('weight_decay', 0.0005)
num_epochs = config['train'].get('num_epochs', 30)
train_batch_size = config['train'].get('train_batch_size', 4)
val_batch_size = config['train'].get('val_batch_size', 1)

model_log = {
    "model_name": model_name,
    "notes": "testing out pretrained detector and backbone",
    "dataset": "train_annotations",
    "train_file": train_set_file,
    "val_file": val_set_file,
    "init_model": init_model,
    "categories": categories,
    "training_date": datetime.today().strftime("%Y-%m-%d"),
    "hyperparams": {
        "model": "Faster RCNN",
        "backbone": "MobileNet_v3",
        "epochs": num_epochs,
        "train_batch_size": train_batch_size,
        "val_batch_size": val_batch_size,
        "learning_rate": lr,
        "momentum": momentum,
        "weight_decay": weight_decay
    }
}

os.makedirs(model_folder, exist_ok=True)
os.makedirs(evaluation_folder, exist_ok=True)


MODEL_CONSTRUCTORS = {
    "RCNN_ResNet_50": RCNN_ResNet_50,
    "RCNN_COCO": RCNN_COCO,
    "RCNN_WMD_BEST": RCNN_WMD_BEST,
    "RetinaNet_COCO": RetinaNet_COCO,
    "RetinaNet_Scratch": RetinaNet_Scratch,
}

model_constructor = MODEL_CONSTRUCTORS[model_constructor]


model_log_folder = f'{model_folder}/{model_name}'
validation_log_folder = f'{evaluation_folder}/{model_name}'

if os.path.isdir(model_log_folder):
    response = input(
        f"Model '{model_name}' already exists.\n"
        f"Delete the existing model and continue? [y/N]: "
    ).strip().lower()

    if response in ("y", "yes"):
        shutil.rmtree(model_log_folder)
        print(f"Deleted '{model_log_folder}'.")
    else:
        print("Training cancelled.")
        raise SystemExit(0)

os.makedirs(model_log_folder)
if(not os.path.isdir(validation_log_folder)):
    os.makedirs(validation_log_folder)

with open(os.path.join(model_log_folder, "model_log.json"), "w") as f:
    json.dump(model_log, f, indent=4)


# loading data

train_loader = DataLoader(AudioDetectionData_with_hard_negatives(csv_file=f'{labeled_data_folder}/{train_set_file}'),
                      batch_size=train_batch_size,
                      shuffle = True,
                      collate_fn = custom_collate, 
                      pin_memory = True if torch.cuda.is_available() else False)

                    
val_loader = DataLoader(AudioDetectionData_with_hard_negatives(csv_file=f'{labeled_data_folder}/{val_set_file}'),
                      batch_size=val_batch_size,
                      shuffle = False,
                      collate_fn = custom_collate,
                      pin_memory = True if torch.cuda.is_available() else False)
        
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
if str(device) != "cuda":
    print("Using " + str(device))

# class weights for the classification loss: background first, then each category in id order.
# Set them under train: class_weights in config.yaml (effectiveClassWeights.py calculates them).
# A category with no weight set gets 1.0.
unknown_weights = [k for k in class_weight_cfg if k not in categories]
if unknown_weights:
    raise ValueError(f"train: class_weights has labels that are not in categories: {unknown_weights}")
weight_list = [1.0]  # background
for label, _ in sorted(categories.items(), key=lambda kv: kv[1]):
    if label not in class_weight_cfg:
        print(f"No class weight set for {label}; using 1.0")
    weight_list.append(float(class_weight_cfg.get(label, 1.0)))
class_weights = torch.tensor(weight_list, device=device)
print("Class weights (background first):", [round(w, 4) for w in weight_list])

def custom_fastrcnn_loss(
    class_logits,
    box_regression,
    labels,
    regression_targets,
):

    labels = torch.cat(labels, dim=0)
    regression_targets = torch.cat(regression_targets, dim=0)

    classification_loss = F.cross_entropy(
        class_logits,
        labels,
        weight=class_weights
    )

    sampled_pos_inds_subset = torch.where(labels > 0)[0]
    labels_pos = labels[sampled_pos_inds_subset]

    N, num_classes = class_logits.shape
    box_regression = box_regression.reshape(
        N,
        box_regression.size(-1) // 4,
        4,
    )

    box_loss = F.smooth_l1_loss(
        box_regression[sampled_pos_inds_subset, labels_pos],
        regression_targets[sampled_pos_inds_subset],
        beta=1 / 9,
        reduction="sum",
    )

    box_loss = box_loss / labels.numel()

    return classification_loss, box_loss

roi_heads.fastrcnn_loss = custom_fastrcnn_loss
# training loop
model = model_constructor(num_classes)
if init_model:
    load_initial_weights(model, init_model)
optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)

model_printout = "=============== TRAINING " + model_name + " ==============="
print("=" * len(model_printout))
print(model_printout)
print("=" * len(model_printout) + "\n")
num_batches = int(len(train_loader.dataset) / train_batch_size)
model.to(device)
model.train() # prepare model for training

progress_bar = tqdm(range(num_epochs))
for epoch in progress_bar:
    model.train()
    epoch_train_loss  = 0
    batch_idx = 0
    for data in train_loader:
        progress_bar.set_postfix(batch=f'{batch_idx}/{num_batches}')
        batch_idx = batch_idx + 1

        imgs = []
        targets = []
        for d in data:
            imgs.append(d[0].to(device)) # sending each image from the dataloader to our cpu / gpu
            
            if d[1] is None:  # check if the target is None (hard negative example)
                # create a dummy target for hard negatives with label 0
                targ = {
                    'boxes': torch.zeros((0, 4), dtype=torch.float32).to(device),
                    'labels': torch.tensor([0], dtype=torch.int64).to(device)
                }
            else:
                targ = {
                    'boxes': d[1]['boxes'].to(device),
                    'labels': d[1]['labels'].to(device)
                }
                
        
            targets.append(targ)

        loss_dict = model(imgs,targets)
        loss = sum(v for v in loss_dict.values())
        epoch_train_loss += loss.cpu().detach().numpy()
        optimizer.zero_grad() # zero gradients because they accumulate
        loss.backward() # compute gradients 
        optimizer.step() # change weights based off of gradients and learning rate
    

    # save model from current epoch
    model_epoch_name = f"{model_name}_epoch_{epoch}"
    model_save_path = f'{model_log_folder}/{model_epoch_name}.pth'
    torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': epoch_train_loss,
            }, model_save_path)


    # validation
    model.eval()
    progress_bar.set_postfix(batch='val...')
    with torch.no_grad():
        epoch_header = (
            f"\n========== Epoch {epoch} ==========\n"
            f"Training Loss: {epoch_train_loss:.4f}\n\n")
        PR_output, AP_list = validation(val_loader, device, model, categories)
        epoch_PR_output = epoch_header + PR_output
        PR_file_path = f"{validation_log_folder}/validation_{model_epoch_name}.txt"
        with open(PR_file_path, "w") as f:
            f.write(epoch_PR_output)

        tqdm.write(f"\n========== Epoch {epoch}: ==========\n")
        tqdm.write(f'Training loss: {epoch_train_loss}\n')
        for category_name in categories:
            tqdm.write(f"{category_name} AP: {AP_list[category_name]}")

        

 
    
    
    
        
        
        
        
        
        
        
        
