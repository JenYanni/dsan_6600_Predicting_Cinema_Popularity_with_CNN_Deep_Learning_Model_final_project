import os
import json
import glob
import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as transforms
import clip
from PIL import Image
from pathlib import Path
from scenedetect import open_video, SceneManager
from scenedetect.detectors import ContentDetector

# Define Paths
base = Path(r"d:\DSAN\DSAN6600\final_project")
frames_root = base / "preprocessed" / "frames"
shots_dir = base / "preprocessed" / "shots"
shot_emb_dir = base / "preprocessed" / "shot_embeddings"
clip_dir = base / "preprocessed" / "clip"
pacing_dir = base / "preprocessed" / "pacing"

# Sanity check directories
for d in [shots_dir, shot_emb_dir, clip_dir, pacing_dir]:
    d.mkdir(parents=True, exist_ok=True)

# Define Model
device = torch.device("cpu")

# Load EfficientNet
backbone = models.efficientnet_b0(pretrained=True)
backbone.classifier = torch.nn.Identity()
backbone.eval()
for p in backbone.parameters():
    p.requires_grad = False
backbone = backbone.to(device)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

# Load CLIP model
clip_model, clip_preprocess = clip.load("ViT-B/32", device = device)
clip_model.eval()

# CLIP Prompts
PROMPTS = [
    "an explosion or fire", "a car chase or crash",
    "a fist fight or combat", "a gun or weapon",
    "a running person", "a crowd or large gathering of people",
    "a courtroom or legal setting", "a hospital or medical setting",
    "an outdoor nature landscape", "a city skyline or urban setting",
    "a spaceship or futuristic setting", "a historical or period costume setting",
    "a school or classroom", "a wedding or formal ceremony",
    "a dark forest or wilderness", "a prison or detention facility",
    "a dark and shadowy scene", "a bright and colorful scene",
    "a foggy or misty atmosphere", "a night time scene",
    "a sunny outdoor scene", "two people kissing or embracing",
    "a person crying or in distress", "a person laughing or smiling",
    "a tense face to face confrontation", "a close up of a person's face",
    "a person alone in an empty space", "a group of people working together",
    "a monster or creature", "a magical or supernatural effect",
    "a musical performance on stage", "a sports competition or athletic event",
    "an animated or cartoon character", "a superhero or costume",
    "a courtroom drama", "a horror or frightening image",
    "an aerial or bird's eye view", "a wide epic landscape shot",
    "a close up of hands or objects", "a silhouette against a bright background",
]

# Tokenize and run CLIP Model (turning prompts into vectors)
text_tokens = clip.tokenize(PROMPTS).to(device)
with torch.no_grad():
    text_feats = clip_model.encode_text(text_tokens)
    text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)


# Embedding Functions
def get_frame_embeddings(frames_dir):
    """
    Helper function to load images, resize/normalize, and pass through model
    """
    paths = sorted(glob.glob(str(frames_dir / "*.jpg")))
    if not paths:
        return None
    embeddings = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        t = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            embeddings.append(backbone(t).squeeze(0).cpu().numpy())
    return np.stack(embeddings)  # Should return (n_frames, 1280)


def get_shot_embeddings(shots, frame_embeddings):
    """
    Helper function to extract average of begin, middle, and end frame of each shot to capture termporal structure
    """
    shot_embs = []
    n = len(frame_embeddings)
    for start, end in shots:
        b = min(int(start), n-1)
        m = min(int((start+end)/2), n-1)
        e = min(int(end), n-1)
        shot_embs.append(np.mean([frame_embeddings[b], frame_embeddings[m], frame_embeddings[e]], axis=0))
    return np.stack(shot_embs)  # Should return (n_shots, 1280)


def get_clip_fingerprint(frames_dir):
    """
    Helper function to encode images with CLIP to compare with prompts 
    """
    paths = sorted(glob.glob(str(frames_dir / "*.jpg")))
    if not paths:
        return None
    scores = []
    for p in paths:
        img = clip_preprocess(Image.open(p).convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            feat = clip_model.encode_image(img)
            feat = feat / feat.norm(dim=-1, keepdim=True)
        scores.append((feat @ text_feats.T).squeeze(0).cpu().numpy())
    return np.mean(scores, axis=0)  # Should return feature vector (40,)


def compute_pacing_curve(shots, n_bins=10):
    """
    Helper function to divide the temporal spacing of the shots into bins
    """
    total = shots[-1][1]
    counts = np.zeros(n_bins)
    for s, e in shots:
        mid = (s+e)/2
        idx = min(int(mid/total*n_bins), n_bins-1)
        counts[idx] += 1

    if counts.sum() == 0:
        return np.zeros(n_bins)
    
    return counts / counts.sum() # Should output (10,)


def compute_pacing_scalars(shots):
    """
    Compute duration and pacing statistics/scalars
    """
    durs = np.array([e - s for s, e in shots], dtype=float)
    n = len(durs)

    if n == 0:
        return np.array([0., 0., 0., 0., 0., 0.])

    # Make sure early/late segments always have at least 1 shot when possible
    segment_size = max(1, n // 3)

    early = durs[:segment_size]
    late = durs[-segment_size:]

    return np.array([
        float(np.mean(durs)),
        float(np.std(durs)),
        float(np.min(durs)),
        float(np.mean(early)),
        float(np.mean(late)),
        float(n)
    ]) # Should output (6,)


# Main
# Sort movies numerically rather than lexigraphically
movies = sorted(
    [d.name for d in frames_root.iterdir() if d.is_dir()],
    key=lambda x: int(x.split("_")[1])
)

print(f"{len(movies)} - movies to process")

for movie in movies:
    frames_dir = frames_root / movie

    # Skip the movie if already processed (helps if need to restart)
    if (shot_emb_dir / f"{movie}.npy").exists() and \
       (clip_dir / f"{movie}.npy").exists() and \
       (pacing_dir / f"{movie}_curve.npy").exists():
        print(f"Skipping {movie} because girl it's already done")
        continue

    print(f"Processing {movie}...")

    # 1. Shot detection
    shots_path = shots_dir / f"{movie}.json"
    if shots_path.exists():
        with open(shots_path) as f:
            shots = json.load(f)
    else:
        try:
            video = open_video(str(base / "videos" / f"{movie}.mp4"))
            sm = SceneManager()
            sm.add_detector(ContentDetector(threshold=27.0))
            sm.detect_scenes(video)
            shots = [(s[0].get_seconds(), s[1].get_seconds())
                     for s in sm.get_scene_list()]
            with open(shots_path, "w") as f:
                json.dump(shots, f)
        except Exception as ex:
            print(f"Shot detection failed for {movie}: {ex}")
            continue

    if not shots:
        print(f"No shots detected, skipping {movie}")
        continue

    # 2. EfficientNet frame embeddings
    frame_embs = get_frame_embeddings(frames_dir)
    if frame_embs is None:
        print(f"No frames found, skipping {movie}")
        continue

    # 3. Shot embeddings (3 frames per shot)
    shot_embs = get_shot_embeddings(shots, frame_embs)
    np.save(shot_emb_dir / f"{movie}.npy", shot_embs)

    # 4. CLIP fingerprint
    clip_fp = get_clip_fingerprint(frames_dir)
    np.save(clip_dir / f"{movie}.npy", clip_fp)

    # 5. Pacing features
    curve = compute_pacing_curve(shots)
    scalars = compute_pacing_scalars(shots)
    np.save(pacing_dir / f"{movie}_curve.npy",   curve)
    np.save(pacing_dir / f"{movie}_scalars.npy", scalars)

    # Free up some memory
    del frame_embs, shot_embs, clip_fp
    print(f"Done --> {movie} has {len(shots)} shots")

print("Finished you go girl!")