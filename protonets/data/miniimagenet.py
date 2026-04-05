import glob
import os
from functools import partial

from PIL import Image

import torch
from torchvision.transforms import ToTensor

from torchnet.dataset import ListDataset, TransformDataset
from torchnet.transform import compose

from protonets.data.base import CudaTransform, EpisodicBatchSampler, SequentialBatchSampler, convert_dict

MINIIMAGENET_DEFAULT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../data/miniImagenet/images")
)

MINIIMAGENET_CACHE = {}


def _resolve_split_dirs(root, split):
    if split == "train":
        candidates = ["train"]
    elif split == "val":
        candidates = ["val", "validation"]
    elif split == "test":
        candidates = ["test"]
    elif split == "trainval":
        candidates = ["train", "val", "validation"]
    else:
        raise ValueError("Unknown split: {:s}".format(split))

    split_dirs = []
    for name in candidates:
        split_dir = os.path.join(root, name)
        if os.path.isdir(split_dir):
            split_dirs.append(split_dir)

    if len(split_dirs) == 0:
        raise Exception(
            "No valid directories found for split {} under {}".format(split, root)
        )

    return split_dirs


def _build_class_entries(split_dirs):
    entries = []
    for split_dir in split_dirs:
        split_name = os.path.basename(split_dir)
        class_names = sorted(
            [
                d
                for d in os.listdir(split_dir)
                if os.path.isdir(os.path.join(split_dir, d))
            ]
        )

        for class_name in class_names:
            class_dir = os.path.join(split_dir, class_name)
            entries.append(
                {
                    "class_key": class_dir,
                    "class_name": "{}/{}".format(split_name, class_name),
                    "class_dir": class_dir,
                }
            )

    if len(entries) == 0:
        raise Exception("No class folders found in {}".format(split_dirs))

    return entries


def load_class_images(d):
    class_entry = d["class_entry"]
    class_key = class_entry["class_key"]

    if class_key not in MINIIMAGENET_CACHE:
        image_paths = []
        image_paths += sorted(glob.glob(os.path.join(class_entry["class_dir"], "*.jpg")))
        image_paths += sorted(glob.glob(os.path.join(class_entry["class_dir"], "*.jpeg")))
        image_paths += sorted(glob.glob(os.path.join(class_entry["class_dir"], "*.png")))

        if len(image_paths) == 0:
            raise Exception("No images found for class {}".format(class_entry["class_name"]))

        images = []
        for path in image_paths:
            with Image.open(path) as img:
                img = img.convert("RGB")
                if img.size != (84, 84):
                    img = img.resize((84, 84))
                images.append(ToTensor()(img))

        MINIIMAGENET_CACHE[class_key] = torch.stack(images, dim=0)

    return {"class": class_entry["class_name"], "data": MINIIMAGENET_CACHE[class_key]}


def extract_episode(n_support, n_query, d):
    n_examples = d["data"].size(0)

    if n_query == -1:
        n_query = n_examples - n_support

    example_inds = torch.randperm(n_examples)[: (n_support + n_query)]
    support_inds = example_inds[:n_support]
    query_inds = example_inds[n_support:]

    xs = d["data"][support_inds]
    xq = d["data"][query_inds]

    return {"class": d["class"], "xs": xs, "xq": xq}


def load(opt, splits):
    root = opt.get("data.miniimagenet_root", MINIIMAGENET_DEFAULT_ROOT)

    ret = {}
    for split in splits:
        if split in ["val", "test"] and opt["data.test_way"] != 0:
            n_way = opt["data.test_way"]
        else:
            n_way = opt["data.way"]

        if split in ["val", "test"] and opt["data.test_shot"] != 0:
            n_support = opt["data.test_shot"]
        else:
            n_support = opt["data.shot"]

        if split in ["val", "test"] and opt["data.test_query"] != 0:
            n_query = opt["data.test_query"]
        else:
            n_query = opt["data.query"]

        if split in ["val", "test"]:
            n_episodes = opt["data.test_episodes"]
        else:
            n_episodes = opt["data.train_episodes"]

        split_dirs = _resolve_split_dirs(root, split)
        class_entries = _build_class_entries(split_dirs)

        transforms = [
            partial(convert_dict, "class_entry"),
            load_class_images,
            partial(extract_episode, n_support, n_query),
        ]
        if opt["data.cuda"]:
            transforms.append(CudaTransform())

        ds = TransformDataset(ListDataset(class_entries), compose(transforms))

        if opt["data.sequential"]:
            sampler = SequentialBatchSampler(len(ds))
        else:
            sampler = EpisodicBatchSampler(len(ds), n_way, n_episodes)

        ret[split] = torch.utils.data.DataLoader(ds, batch_sampler=sampler, num_workers=0)

    return ret
