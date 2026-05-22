"""
Image Classifier — Complaint image classification.

Strategy (in order of preference):
  1. MobileNetV2 CNN (torchvision) — best accuracy, needs torch installed
  2. ResNet-based custom feature extraction — if torch available
  3. PIL + NumPy colour & texture heuristics — always available fallback

ImageNet class → complaint category mapping is included.
"""

import os
import re

# ── ImageNet → Complaint category mapping ─────────────────────────────────────
# Maps ImageNet top-1 class labels to SCMS complaint categories

IMAGENET_CATEGORY_MAP = {
    # Infrastructure / Roads
    'street sign':          'Infrastructure',
    'traffic light':        'Infrastructure',
    'sidewalk':             'Infrastructure',
    'alley':                'Infrastructure',
    'construction crane':   'Infrastructure',
    'wrecking ball':        'Infrastructure',
    'manhole cover':        'Infrastructure',
    'steel arch bridge':    'Infrastructure',
    'suspension bridge':    'Infrastructure',
    'viaduct':              'Infrastructure',

    # Water Supply
    'fountain':             'Water Supply',
    'geyser':               'Water Supply',
    'dam':                  'Water Supply',
    'fire hydrant':         'Water Supply',

    # Electricity
    'electric locomotive':  'Electricity',
    'streetcar':            'Electricity',
    'power station':        'Electricity',

    # Sanitation
    'bucket':               'Sanitation',
    'ashcan':               'Sanitation',
    'garbage truck':        'Sanitation',

    # Transportation
    'school bus':           'Transportation',
    'trolleybus':           'Transportation',
    'minibus':              'Transportation',
    'ambulance':            'Transportation',
    'police van':           'Transportation',
    'fire engine':          'Transportation',
    'rickshaw':             'Transportation',
    'bicycle':              'Transportation',
    'motorbike':            'Transportation',

    # Healthcare
    'stretcher':            'Healthcare',
    'oxygen mask':          'Healthcare',

    # Environment
    'volcano':              'Environment',
    'sandstorm':            'Environment',
    'fog':                  'Environment',

    # Law & Order
    'revolver':             'Law & Order',
    'assault rifle':        'Law & Order',

    # Food Safety
    'grocery store':        'Food Safety',
    'meat loaf':            'Food Safety',
    'bakery':               'Food Safety',
}

# Keyword → category (filename heuristic)
FILENAME_KEYWORDS = {
    'Infrastructure':  ['road','pothole','bridge','crack','broken','construction','pavement','footpath','drain'],
    'Sanitation':      ['garbage','trash','waste','dirty','dump','litter','sewage','toilet'],
    'Water Supply':    ['water','flood','pipe','leak','overflow','tap'],
    'Electricity':     ['wire','electric','pole','transformer','light','power'],
    'Environment':     ['smoke','pollution','dust','fire','burn','tree'],
    'Law & Order':     ['accident','crash','fight','damage','violence'],
    'Healthcare':      ['hospital','ambulance','clinic','medical','injury'],
    'Transportation':  ['bus','vehicle','traffic','road','car','truck'],
    'Food Safety':     ['food','restaurant','canteen','kitchen'],
    'Consumer':        ['product','shop','store'],
}


def _filename_heuristic(image_path: str) -> str:
    fname = os.path.basename(image_path).lower()
    for cat, kws in FILENAME_KEYWORDS.items():
        for kw in kws:
            if kw in fname:
                return cat
    return None


def _colour_heuristic(image_path: str) -> str:
    """PIL + NumPy colour analysis — always-available fallback."""
    try:
        from PIL import Image
        import numpy as np

        img = Image.open(image_path).convert('RGB').resize((128, 128))
        a   = np.array(img, dtype=float)
        r, g, b = a[:,:,0].mean(), a[:,:,1].mean(), a[:,:,2].mean()
        brightness = (r + g + b) / 3

        # Texture roughness via std dev
        grey  = Image.open(image_path).convert('L').resize((128, 128))
        rough = np.array(grey).std()

        # Brown/grey tones + rough texture → road / infrastructure
        if rough > 40 and abs(r - g) < 25 and abs(g - b) < 25 and brightness < 140:
            return 'Infrastructure'

        # Very dark + rough → fire, electricity hazard
        if brightness < 55 and rough > 35:
            return 'Electricity'

        # Strong blue dominant → water supply / flood
        if b > r + 30 and b > g + 20:
            return 'Water Supply'

        # Strong green dominant → environment, park
        if g > r + 30 and g > b + 20 and brightness > 80:
            return 'Environment'

        # High red, moderate brightness → fire/law
        if r > 160 and r > g + 45:
            return 'Law & Order'

        # Very low saturation, moderate brightness → sanitation/waste
        if max(abs(r-g), abs(g-b), abs(r-b)) < 18 and 60 < brightness < 150:
            return 'Sanitation'

    except Exception:
        pass
    return None


def _cnn_classify(image_path: str) -> str:
    """
    MobileNetV2-based classifier using torchvision.
    Returns complaint category or None if torch not available.
    """
    try:
        import torch
        import torchvision.transforms as transforms
        from torchvision import models
        from PIL import Image

        # Load MobileNetV2 (lightweight, fast)
        model = models.mobilenet_v2(pretrained=True)
        model.eval()

        preprocess = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])

        img    = Image.open(image_path).convert('RGB')
        tensor = preprocess(img).unsqueeze(0)

        with torch.no_grad():
            outputs = model(tensor)

        # Get top-5 predictions
        probs      = torch.nn.functional.softmax(outputs[0], dim=0)
        top5_probs, top5_ids = torch.topk(probs, 5)

        # Load ImageNet labels
        import urllib.request, json
        labels_url = 'https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json'
        try:
            with urllib.request.urlopen(labels_url, timeout=3) as r:
                imagenet_labels = json.loads(r.read().decode())
        except Exception:
            # Offline fallback — map by index ranges
            return _index_range_category(top5_ids[0].item())

        # Map top predictions to complaint category
        for idx, prob in zip(top5_ids, top5_probs):
            label = imagenet_labels[idx.item()].lower()
            for key, cat in IMAGENET_CATEGORY_MAP.items():
                if key in label:
                    return cat

        return None   # no confident mapping

    except ImportError:
        return None   # torch not installed
    except Exception:
        return None


def _index_range_category(idx: int) -> str:
    """Rough ImageNet index → category mapping when labels unavailable."""
    # Vehicle range
    if 407 <= idx <= 511:
        return 'Transportation'
    # Structure/building range
    if 483 <= idx <= 530:
        return 'Infrastructure'
    return None


# ── Public API ─────────────────────────────────────────────────────────────────

# Formats PIL can open natively
PIL_SUPPORTED = {'.png','.jpg','.jpeg','.gif','.bmp','.webp',
                 '.tiff','.tif','.jfif','.heic','.heif'}


def _normalise_image(image_path: str) -> str:
    """
    Convert any uploaded image to a standard JPEG PIL can always process.
    Returns path to (possibly new) normalised image.
    """
    try:
        from PIL import Image
        ext = os.path.splitext(image_path)[1].lower()
        if ext in ('.heic', '.heif'):
            # Try pillow-heif if installed
            try:
                import pillow_heif
                pillow_heif.register_heif_opener()
            except ImportError:
                pass   # fall through, PIL may still handle it
        img  = Image.open(image_path).convert('RGB')
        norm = image_path + '_norm.jpg'
        img.save(norm, 'JPEG', quality=90)
        return norm
    except Exception:
        return image_path   # return original on failure


def classify_image(image_path: str) -> str:
    """
    Classify a complaint image.
    Accepts: .png .jpg .jpeg .gif .bmp .webp .tiff .tif .heic .heif .jfif
    Returns a category string or 'unknown'.
    """
    if not os.path.exists(image_path):
        return 'unknown'

    # Normalise to JPEG for consistent processing
    work_path = _normalise_image(image_path)

    # 1. Filename heuristic (fastest)
    cat = _filename_heuristic(image_path)   # use original name for keywords
    if cat:
        return cat

    # 2. CNN (best accuracy — needs torch)
    cat = _cnn_classify(work_path)
    if cat:
        return cat

    # 3. Colour/texture analysis (always available)
    cat = _colour_heuristic(work_path)
    if cat:
        return cat

    return 'unknown'
