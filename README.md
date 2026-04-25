# CineNet

### *Trailer Trash or Box Office Smash? A CineNet Multimodal Approach to Movie Success*

## Overview

CineNet is a multimodal deep learning model that predicts a movie's opening-weekend domestic box office class from its official trailer and metadata. The project asks how much of a trailer's content alone can predict the cinematic success of a movie.

The architecture has three parallel branches — visual, audio, and metadata — fused through a cross-modal attention mechanism, a 3-stage hierarchical fusion stage, and a multi-task learning head. The visual branch combines a frozen EfficientNet-B0 backbone with a ShotTransformer over PySceneDetect-detected shots, a PacingCNN over shot-density statistics, and CLIP ViT-B/32 as a semantic fingerprinting tool. The audio branch fuses Librosa affect features, PANNs semantic audio events, and Whisper-transcribed dialogue passed through BERT. The metadata branch is an MLP over structured features (release year, IMDb rating, two genres, franchise indicator).

The model is trained on approximately 2,150 official trailers of US theatrical releases between 2010 and 2025, predicting opening-weekend domestic box office as a four-class label (low / medium / high / blockbuster), split at the 25%, 50%, and 75% percentile thresholds. Below is an image of the unique architecture for this model

![CineNet Architecture](img/Final_Architecture_Trans.png)

## Repository structure

`data/` - folder contains all generated datasets, final combined dataset containing movie metadata, and preprocessed materials from the model. Includes the following folders:
- `misc-metadata-outputs/`, `2013-2015/`, `2021/` — intermediate metadata CSVs
- `preprocessed/` — cached features: extracted `frames/`, CLIP embeddings (`clip/`), and affect curves/summaries (`affect/`)

`img/` - folder contains the model architecture workflow image files.

`src/` - folder contains all data collection scipts that used API to collect the movie metadata. Also contains code for our model architecture. Folder contains the following sub-folders and files:
- `model/` :
  - `architecture_test.ipynb` — model definition and training loop testing on 2 example movies (Wicked & Wicked: For good) 
  - `final_audio_branch.ipynb` - model definition and embedding extractin test for the audio branch portion of our model
  - `image_branch.py` - local .py file that was run to parallel process the image branch that output resulting embeddings to be used in Cinenet.ipynb
  - `CineNet.ipynb` - final model definition that runs all portions of the architecture on the 2,139 official trailer datasets
- `data-collection/` :
  - `collect_metadata_v2.py` — pulls movie metadata from TMDB & OMDB and scrapes opening-weekend gross from Box Office Mojo
  - `backfill_ratings_franchise.py` — fills in missing IMDb ratings and franchise flags from TMDB/OMDB
  - `trailers_api_test.ipynb` — pulls movie metadata from TMDB & OMDB
  - `box_office_class.ipynb` — turns box office revenue into quartile classification labels
  - `videos/` — raw trailer MP4s
  - `retired_scripts/` — earlier versions of data-collection pipeline, kept for reference

## Data sources

TMDB, OMDB, Box Office Mojo, YouTube (trailers)

## Authors

Built for DSAN 6600 by Trey Roark, Jen Guo, and Alison Manna